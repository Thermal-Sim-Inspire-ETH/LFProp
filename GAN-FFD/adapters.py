"""Method-local adapters; physical solvers and serialization stay in LFProp/PropGen."""

import pickle
import subprocess
import tomllib
import warnings
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import evaluate_blade_dataset as sdsc
from LFProp.Optimize.common import problem as problem_module
from LFProp.Optimize.common.launcher import _build_configured_problem


def save_pickle(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        pickle.dump(value, stream, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(path)


def build_problem(path):
    path = Path(path).resolve()
    with path.open("rb") as stream:
        config = tomllib.load(stream)
    # One source of FFD settings for the shared evaluator and local searches.
    config["problem"]["parametrization_kwargs"] = deepcopy(config["ffd"])
    if config["ffd"].get("displacement_mode") == "parent":
        # The shared builder derives the reachable bounds from n_gen in parent
        # mode. Here the lineage length is the local evaluation limit.
        config.setdefault("optimization", {})["n_gen"] = config["search"][
            "ffd_max_evaluations"
        ]
    # The shared constructor requires >=2 hemisphere points. Supply the requested
    # one-point quadrature before reference calibration, without changing LFProp.
    with patch.object(
        problem_module,
        "axisymmetric_downward_hemisphere",
        side_effect=lambda radius, n_points: (
            np.array([[-radius, 0.0, 0.0]]),
            np.ones(1),
        ),
    ):
        problem = _build_configured_problem(config, path.parent)
    problem.n_downward_hemisphere_observers = 1
    return problem


class PhysicalEvaluator:
    """Record SDSC physics once; replay cached values through LFProp's policy.

    Replay performs no BEMT/acoustic/stress solves. It preserves the exact shared
    objective normalization, thrust rejection, constraints, and failure penalty.
    This adapter is sequential: SDSC itself patches module-level constructors.
    """

    def __init__(self, problem, output, config, on_candidate=None):
        self.problem, self.output, self.config = problem, Path(output), config
        self.counts = dict(
            total_evaluations=0,
            gan_evaluations=0,
            ffd_evaluations=0,
            projection_evaluations=0,
        )
        self.records = []
        self.on_candidate = on_candidate

    def __call__(self, make_geometry, metadata):
        p = self.problem
        search = self.config.get("search", {})
        generation = metadata.get(
            "stage_generation", metadata.get("alternating_cycle", "?")
        )
        blade_index = metadata.get("blade_index", "?")
        stage = metadata["optimization_stage"]
        prefix = (
            f"Generation {generation}/{search.get('generations', '?')} | "
            f"blade {blade_index}/{search.get('population', '?')}"
        )
        if stage == "ffd" and metadata.get("ffd_baseline_identifier") is not None:
            prefix += f" | FFD deformation {metadata['stage_evaluation']}/{search.get('ffd_max_evaluations', '?')}"
        elif stage == "gan_projection":
            prefix += " | GAN projection"
        else:
            prefix += f" | {stage.upper()} baseline (deformation 0)"
        print(f"[{prefix}] Evaluating", flush=True)
        geometry = None
        generation_error = None
        try:
            geometry = make_geometry()
        except (ValueError, RuntimeError, FloatingPointError) as error:
            generation_error = error
        selected, points = [], []
        select, point = p._select_rpm_for_thrust, p._evaluate_operating_point

        def capture_select(*args, **kwargs):
            try:
                result = select(*args, **kwargs)
            except Exception as error:
                selected.append(error)
                raise
            selected.append(result)
            return result

        def capture_point(*args, **kwargs):
            try:
                result = point(*args, **kwargs)
            except Exception as error:
                points.append(error)
                raise
            points.append(result)
            return result

        if geometry is not None:
            with (
                patch.object(p, "_select_rpm_for_thrust", capture_select),
                patch.object(p, "_evaluate_operating_point", capture_point),
            ):
                try:
                    record = sdsc.evaluate_blade(p, geometry)
                except Exception as error:
                    record = dict(
                        format_version=2,
                        geometry=geometry,
                        bemt=[],
                        acoustics=[],
                        stress=[],
                        condition_metrics=[],
                        errors=[str(error)],
                        status="error",
                    )
            self.counts["total_evaluations"] += bool(selected)
            key = (
                "projection_evaluations"
                if metadata["optimization_stage"] == "gan_projection"
                else metadata["optimization_stage"] + "_evaluations"
            )
            self.counts[key] += bool(selected)
        else:
            record = dict(
                format_version=2,
                geometry=None,
                bemt=[],
                acoustics=[],
                stress=[],
                condition_metrics=[],
                errors=[str(generation_error)],
                status="error",
            )

        def replay(value):
            if isinstance(value, Exception):
                raise value
            return value

        def blade(*args, **kwargs):
            if generation_error is not None:
                raise generation_error
            return deepcopy(geometry)

        # Keep physical stress diagnostics even if the shared policy subsequently
        # short-circuits on insufficient thrust and returns its standard penalty.
        stress_values = [
            value[3] for value in points if not isinstance(value, Exception)
        ]
        stress_evaluated = len(stress_values) == len(p.min_thrust) and bool(
            np.all(np.isfinite(stress_values))
        )
        stress_margin = (
            p._stress_constraint(stress_values)[0] if stress_evaluated else None
        )
        measured_points = list(points)
        policy_messages = []
        events = []
        original_notify = p._notify_candidate

        def capture_event(event):
            events.append(event)
            original_notify(event)

        # Feed one dummy design through the original scalar evaluation policy.
        # Geometry and physical results come from the above capture, not the dummy.
        with (
            patch.object(
                p,
                "decode_design_variables",
                return_value=(
                    np.zeros((1, 1)),
                    [7000.0],
                    [float(geometry["tip_radius"]) if geometry else 0.127],
                ),
            ),
            patch.object(p, "_generate_blade_dict", blade),
            patch.object(
                p,
                "_select_rpm_for_thrust",
                side_effect=lambda *_: (
                    replay(selected[0])
                    if selected
                    else replay(RuntimeError("Geometry construction failed"))
                ),
            ),
            patch.object(
                p,
                "_evaluate_operating_point",
                side_effect=lambda *a, **kw: (
                    replay(points.pop(0))
                    if points
                    else replay(RuntimeError("Physical evaluation failed"))
                ),
            ),
            patch.object(p, "_register_stress_conditions"),
            patch.object(p, "_clear_stress_conditions"),
            patch.object(p, "_notify_candidate", capture_event),
            patch.object(
                problem_module,
                "print",
                create=True,
                side_effect=lambda *args, **kwargs: policy_messages.append(
                    " ".join(map(str, args))
                ),
            ),
        ):
            values = (
                p(torch.zeros((1, 1), dtype=torch.float64)).detach().cpu().numpy()[0]
            )
        diagnostics = dict(
            stress_evaluated=stress_evaluated,
            measured_stress_margin=stress_margin,
            stress_constraint_applied=(
                stress_evaluated and not policy_messages and record["status"] == "ok"
            ),
        )
        record["optimization_diagnostics"] = diagnostics
        stress_text = "stress not evaluated"
        if stress_evaluated:
            stress_text = (
                f"stress {'violated' if stress_margin > 0 else 'satisfied'} "
                f"(max {max(stress_values):.3f} MPa, normalized margin {stress_margin:+.4f})"
            )
        thrusts = (
            np.array([float(performance.thrust) for performance in selected[0][2]])
            if selected and not isinstance(selected[0], Exception)
            else None
        )
        thrust_failed = thrusts is not None and bool(np.any(thrusts < p.min_thrust))
        policy_failure = bool(policy_messages) and not thrust_failed
        if (
            record["status"] == "error"
            or generation_error is not None
            or policy_failure
        ):
            errors = record.get("errors", []) or policy_messages
            detail = (
                str(errors[-1]).strip().splitlines()[-1]
                if errors
                else "physical evaluation failed"
            )
            if detail.startswith("Error processing blade 0: "):
                detail = detail.removeprefix("Error processing blade 0: ")
            print(f"[{prefix}] ERROR: {detail}; {stress_text}", flush=True)
        elif np.any(values[2:] > 0):
            detail = "constraint violation"
            if selected and not isinstance(selected[0], Exception):
                if thrust_failed:
                    detail = (
                        f"thrust {thrusts.min():.4f} N below required "
                        f"{p.min_thrust.min():.4f} N"
                    )
                elif stress_margin is not None and stress_margin > 0:
                    detail = "stress limit exceeded"
            print(f"[{prefix}] OPTIMIZER WARNING: {detail}; {stress_text}", flush=True)
        else:
            print(f"[{prefix}] OK: constraints satisfied; {stress_text}", flush=True)
        identifier = len(self.records)
        record.update(
            index=identifier,
            config=self.config,
            environment=sdsc.snapshot(p.environment),
            simulation=sdsc.snapshot(p.simulation),
            observers=sdsc.snapshot(p.r_observers),
            alternating=metadata,
            F=-values[:2],
            G=values[2:],
            global_evaluation=self.counts["total_evaluations"],
        )
        save_pickle(self.output / f"blade_{identifier:06d}.pkl", record)
        candidate = dict(
            id=identifier,
            geometry=geometry,
            F=-values[:2],
            G=values[2:],
            metadata=metadata,
        )
        self.records.append(candidate)
        if self.on_candidate is not None and events:
            event = replace(
                events[-1],
                run_index=1,
                generation=metadata.get("stage_generation"),
                evaluation_number=identifier + 1,
                batch_index=1,
                batch_size=1,
            )
            # Plot physical measurements for thrust-infeasible blades, rather
            # than drawing their finite optimization penalty as physical noise.
            if record["status"] == "ok" and not policy_failure and stress_evaluated:
                efficiencies = np.array([point[0] for point in measured_points])
                intensities = np.array([point[1] for point in measured_points])
                if p.objectives_are_relative:
                    efficiencies /= p.reference_aerodynamic_efficiency
                    intensities /= p.reference_acoustic_intensity
                event = replace(
                    event,
                    error=None,
                    figure_of_merit=float(
                        np.dot(p.advance_ratio_weights, efficiencies)
                    ),
                    acoustic_intensity=float(
                        np.dot(p.advance_ratio_weights, intensities)
                    ),
                    violates_thrust=thrust_failed,
                    violates_stress=stress_margin > 0,
                    feasible=not thrust_failed and stress_margin <= 0,
                    thrust=float(thrusts.min()),
                    max_stress=max(stress_values),
                    von_mises_stress=measured_points[int(np.argmax(stress_values))][4],
                )
            try:
                self.on_candidate(event, metadata)
            except Exception as error:
                warnings.warn(f"Live plot update failed: {error}", RuntimeWarning)
        return candidate


class BladeGAN:
    def __init__(self, checkpoint, reference, device="cpu"):
        from PropGen.GAN.PropellerCamberThicknessGANV9B import (
            PropellerCamberThicknessGANV9B,
        )

        self.model, self.step = PropellerCamberThicknessGANV9B.load_checkpoint(
            checkpoint, device=device
        )
        self.reference = reference
        self.propgen = Path(checkpoint).resolve().parents[2]
        self.converter = None
        for name in ("encoder", "decoder", "decoder_ema", "geometry", "critic"):
            getattr(self.model, name).eval().requires_grad_(False)
        if getattr(self.model, "_legacy_mirrored_coordinates", False):
            raise ValueError("Use the corrected-coordinate V9B checkpoint.")

    def fields(self, blade):
        from PropGen.GAN.PropellerCamberThicknessData import (
            blade_dict_to_camber_thickness,
        )

        codec = self.model.codec
        return blade_dict_to_camber_thickness(
            blade,
            n_sections=codec.n_sections,
            n_points=len(codec.chordwise_grid),
            normalized_radial_grid=codec.radial_grid,
        )

    @torch.inference_mode()
    def encode(self, blade):
        field = self.fields(blade)
        values = self.model.codec.encode(field.camber[None], field.half_thickness[None])
        return (
            self.model.encoder(torch.as_tensor(values, device=self.model.device))
            .cpu()
            .numpy()[0]
        )

    @torch.inference_mode()
    def decode(self, latent):
        controls = self.model.decoder_ema(
            torch.as_tensor(latent[None], dtype=torch.float32, device=self.model.device)
        )
        decoded = self.model.codec.decode_controls(controls.cpu().numpy())
        return self.decoded_blade(decoded)

    def decoded_blade(self, decoded):
        from PropGen.GAN.PropellerCamberThicknessData import structured_offset_mesh

        # V9B removes root translation and rotation during codec fitting. Restore
        # the reference mounting frame before interpreting it as a physical blade.
        reference = self.fields(self.reference)
        root_section = reference.camber[0] * self.reference["tip_radius"]
        chord = root_section[-1] - root_section[0]
        angle = np.arctan2(chord[2], chord[0])
        cosine, sine = np.cos(angle), np.sin(angle)
        anchor = np.array(
            [
                np.interp(0.5, reference.chordwise_grid, root_section[:, axis])
                for axis in range(3)
            ]
        )
        root, tip = self.reference["hub_radius"], self.reference["tip_radius"]
        anchor[1] = root
        camber = decoded["camber"][0].copy() * (tip - root)
        x, z = camber[..., 0].copy(), camber[..., 2].copy()
        camber[..., 0] = cosine * x - sine * z
        camber[..., 2] = sine * x + cosine * z
        camber += anchor
        thickness = decoded["half_thickness"][0] * (tip - root)
        vertices, faces = structured_offset_mesh(camber, thickness)
        vertices = np.column_stack((-vertices[:, 2], vertices[:, 1], vertices[:, 0]))
        blade = self.convert(
            vertices,
            faces,
            dict(
                sections=30,
                airfoil_points=101,
                radial_axis="y",
                n_blades=2,
                hub_radius_m=root,
                hub_geometry_key=self.reference["hub_geometry_key"],
            ),
        )
        # The mesh converter samples endpoints in float32-derived coordinates.
        # Snap to the physical planes so radial FFD's fixed root is exactly hub.
        blade["r"][0], blade["r"][-1] = root, tip
        blade["tip_radius"] = tip
        return blade

    def projection_error(self, physical, projected):
        a, b = self.fields(physical), self.fields(projected)
        # Radius-normalized corresponding upper/lower surface RMS, in metres.
        scale_a, scale_b = physical["tip_radius"], projected["tip_radius"]
        return float(
            np.sqrt(
                np.mean(
                    np.concatenate(
                        (
                            (a.upper * scale_a - b.upper * scale_b).ravel(),
                            (a.lower * scale_a - b.lower * scale_b).ravel(),
                        )
                    )
                    ** 2
                )
            )
        )

    def convert(self, vertices, faces, options):
        try:
            from PropGen.GeometryConverter import mesh_to_blade_dict
        except ModuleNotFoundError as error:
            # Reuse the sibling environment if CAD dependencies are absent here.
            interpreter = self.propgen / ".venv/bin/python"
            if not interpreter.exists():
                raise RuntimeError(
                    "Install PropGen CAD dependencies or provide its .venv."
                ) from error
            if self.converter is None:
                self.converter = subprocess.Popen(
                    [
                        str(interpreter),
                        str(Path(__file__).with_name("conversion_worker.py")),
                        str(self.propgen),
                    ],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                )
            pickle.dump(
                (vertices, faces, options),
                self.converter.stdin,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
            self.converter.stdin.flush()
            try:
                result = pickle.load(self.converter.stdout)
            except EOFError as error:
                raise RuntimeError(
                    "PropGen conversion worker exited; check its dependency errors."
                ) from error
            if isinstance(result, Exception):
                raise result
            return result
        import trimesh

        return mesh_to_blade_dict(
            trimesh.Trimesh(vertices=vertices, faces=faces, process=False), **options
        )

    def close(self):
        if self.converter is not None:
            self.converter.stdin.close()
            self.converter.wait(timeout=30)
            self.converter.stdout.close()
            self.converter = None
