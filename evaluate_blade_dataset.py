"""Evaluate stored blades with the configured optimization problem.

Run: python evaluate_blade_dataset.py --config optimization_config.toml
Results are written locally then transferred to --transfer-dir with SHA-256
verification. Rerunning resumes completed blades and pending local transfers.
Only load trusted input/result pickle files. Stress arrays use Pa;
condition_metrics.max_stress_mpa uses MPa. No stress samples are downsampled.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
import json
import pickle
import shutil
import time
import tomllib
import traceback
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from LFProp.Optimize.common import problem as problem_module
from LFProp.Optimize.common.launcher import build_problem_from_config


def snapshot(value, active=None):
    """Copy solver state to CPU, including private arrays and dataclass fields."""
    if active is None:
        active = set()
    if value is None or isinstance(value, (str, int, float, bool, Path)):
        return value
    if isinstance(value, (torch.device, torch.dtype)):
        return str(value)
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy().copy()
    if isinstance(value, (np.ndarray, np.generic, pd.DataFrame, pd.Series, pd.Index)):
        return value.copy()
    if id(value) in active:
        return {"reference_type": type(value).__qualname__}
    active = active | {id(value)}
    if isinstance(value, dict):
        return {k: snapshot(v, active) for k, v in value.items()}
    if isinstance(value, tuple) and hasattr(value, "_asdict"):
        return snapshot(value._asdict(), active)
    if isinstance(value, (list, tuple)):
        return [snapshot(v, active) for v in value]
    if dataclasses.is_dataclass(value):
        state = {f.name: getattr(value, f.name) for f in dataclasses.fields(value)}
    elif hasattr(value, "__dict__"):
        state = vars(value)
    else:
        raise TypeError(f"Cannot archive solver value of type {type(value)!r}")
    return {
        "type": type(value).__qualname__,
        "state": {
            k: snapshot(v, active)
            for k, v in state.items()
            if not callable(v)
            and k
            not in {
                "propeller",
                "bemt",
                "_section_cache",
                "_airfoils",
                "generalized_displacement",
            }
        },
    }


# Persist acoustic outputs and their coordinates, not solver working buffers.
ACOUSTIC_OUTPUT_FIELDS = {
    "rpm",
    "v_inf",
    "observers",
    "observer_times",
    "source_times",
    "observer_duration",
    "sample_spacing",
    "frequencies",
    "p_tot",
    "spl",
    "spl_a",
    "ospl",
    "oaspl",
    "component_spl",
}


def acoustic_snapshot(solver):
    return {
        "type": type(solver).__qualname__,
        "state": {
            name: snapshot(value)
            for name, value in vars(solver).items()
            if name in ACOUSTIC_OUTPUT_FIELDS
        },
    }


def build_problem(config_path):
    """Use the same configuration builder as optimization runs."""
    with config_path.open("rb") as handle:
        config = tomllib.load(handle)
    problem = build_problem_from_config(config_path)
    return problem, config


def evaluate_blade(problem, blade):
    """Evaluate physical quantities using the configured RPM selection and solvers."""
    record = {
        "geometry": copy.deepcopy(blade),
        "bemt": [],
        "acoustics": [],
        "stress": [],
        "format_version": 2,
        "errors": [],
    }
    bemts = []
    original_stress = problem._compute_stress_batch
    original_point = problem._evaluate_operating_point
    record["condition_metrics"] = []

    def capture_point(propeller, bemt, performance, *, advance_ratio):
        result = original_point(
            propeller, bemt, performance, advance_ratio=advance_ratio
        )
        record["condition_metrics"].append(
            {
                "advance_ratio": advance_ratio,
                "rpm": float(np.asarray(bemt.rpm).item()),
                "v_inf": float(np.asarray(bemt.v_inf).item()),
                "performance": snapshot(performance),
                "aerodynamic_efficiency": result[0],
                "acoustic_intensity": result[1],
                "acoustic_area": result[2],
                "max_stress_mpa": result[3],
            }
        )
        return result

    def capture_constructor(cls, target):
        def construct(*args, **kwargs):
            solver = cls(*args, **kwargs)
            target.append(solver)
            return solver

        return construct

    acoustic_solvers = []

    def capture_stress(calculator, cases):
        results = original_stress(calculator, cases)
        record["stress"].extend(
            {
                "rpm": snapshot(case.rpm),
                "v_inf": snapshot(case.v_inf),
                "result": snapshot(result),
            }
            for case, result in zip(cases, results, strict=True)
        )
        return results

    started = time.monotonic()
    with ExitStack() as stack:
        stack.enter_context(
            patch.object(problem, "_evaluate_operating_point", capture_point)
        )
        for name, target in [
            ("BEMT", bemts),
            ("F1A", acoustic_solvers),
            ("BPM", acoustic_solvers),
            ("Amiet", acoustic_solvers),
        ]:
            stack.enter_context(
                patch.object(
                    problem_module,
                    name,
                    capture_constructor(getattr(problem_module, name), target),
                )
            )
        stack.enter_context(
            patch.object(problem, "_compute_stress_batch", capture_stress)
        )
        propeller = problem_module.Propeller(
            geometry=copy.deepcopy(blade),
            environment=problem.environment,
            simulation=problem.simulation,
        )
        try:
            rpm, cases, _ = problem._select_rpm_for_thrust(propeller)
            # An infeasible upper search endpoint may be one batched BEMT
            # without boundary-layer data; downstream solvers need scalar cases.
            if any(not case.calculate_boundary_layer for case in cases):
                source = cases[-1]
                cases = [
                    problem_module.BEMT(
                        propeller=propeller,
                        rpm=float(point_rpm),
                        v_inf=float(v_inf),
                        polar_workers=problem.bemt_polar_workers,
                    )
                    for point_rpm, v_inf in source.operating_points
                ]
            record["operating_rpm"] = float(rpm)
            problem._register_stress_conditions(propeller, cases)
            try:
                ratios = (
                    np.zeros(len(cases))
                    if problem.advance_ratios is None
                    else problem.advance_ratios
                )
                for case, ratio in zip(cases, ratios, strict=True):
                    capture_point(
                        propeller,
                        case,
                        case.performance_for(),
                        advance_ratio=float(ratio),
                    )
            finally:
                problem._clear_stress_conditions(propeller)
        except Exception:
            record["errors"].append(traceback.format_exc())
        finally:
            record["bemt"] = [snapshot(case) for case in bemts]
            record["acoustics"] = [
                acoustic_snapshot(solver) for solver in acoustic_solvers
            ]
    record["elapsed_seconds"] = time.monotonic() - started
    record["status"] = "error" if record["errors"] else "ok"
    return record


DEFAULT_TRANSFER_DIR = Path(
    "/media/inspire-data/Teams/Groups/ThermalSim/Projects/Public/"
    "BAZL Propeller/SDSC/evaluations"
)


def file_digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").digest()


def transfer_result(source, directory):
    """Publish a verified copy before removing the local result.

    Transfer failures leave the local file available for the next run.
    Existing remote files must have identical contents before local deletion.
    """
    target = directory / source.name
    if source.resolve() == target.resolve():
        return target
    if target.exists():
        if file_digest(source) != file_digest(target):
            raise FileExistsError(f"Different result already exists: {target}")
    else:
        temporary = target.with_suffix(target.suffix + ".transfer.tmp")
        try:
            shutil.copyfile(source, temporary)
            if file_digest(source) != file_digest(temporary):
                raise OSError(f"Transfer verification failed: {source}")
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
    source.unlink()
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("Datasets/SDSC/blades.pkl"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("Datasets/SDSC/evaluations_staging"),
        help="Local staging directory; results are removed after verified transfer.",
    )
    parser.add_argument(
        "--transfer-dir",
        type=Path,
        default=DEFAULT_TRANSFER_DIR,
        help="Final result directory on the mounted share.",
    )
    parser.add_argument("--config", type=Path, default=Path("optimization_config.toml"))
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.start < 0 or (args.limit is not None and args.limit < 1):
        parser.error("--start must be nonnegative and --limit must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    identity = {
        "input": str(args.input.resolve()),
        "input_size": args.input.stat().st_size,
        "input_mtime_ns": args.input.stat().st_mtime_ns,
        "config": args.config.read_text(),
    }
    # Require the share to be mounted instead of silently filling a local /media.
    if (
        args.transfer_dir == DEFAULT_TRANSFER_DIR
        and not Path("/media/inspire-data").is_mount()
    ):
        parser.error("The share /media/inspire-data is not mounted")
    args.transfer_dir.mkdir(parents=True, exist_ok=True)
    for directory in {args.output, args.transfer_dir}:
        manifest = directory / "manifest.json"
        if manifest.exists() and json.loads(manifest.read_text()) != identity:
            parser.error(f"Directory belongs to a different input/config: {directory}")
        if not manifest.exists():
            manifest.write_text(json.dumps(identity, indent=2))
    with args.input.open("rb") as handle:
        blades = pickle.load(handle)
    stop = (
        len(blades) if args.limit is None else min(len(blades), args.start + args.limit)
    )
    indices = range(args.start, stop)
    # Finish interrupted transfers before allocating solvers or evaluating blades.
    for index in indices:
        staged = args.output / f"blade_{index:06d}.pkl"
        if staged.exists():
            transfer_result(staged, args.transfer_dir)
    completed = sum(
        (args.transfer_dir / f"blade_{index:06d}.pkl").exists() for index in indices
    )
    problem = config = None
    with tqdm(
        total=len(indices),
        initial=completed,
        desc="Blades",
        unit="blade",
        dynamic_ncols=True,
    ) as progress:
        for index in indices:
            destination = args.output / f"blade_{index:06d}.pkl"
            if (args.transfer_dir / destination.name).exists():
                continue
            progress.set_postfix(blade=index, refresh=False)
            if problem is None:
                problem, config = build_problem(args.config.resolve())
            record = evaluate_blade(problem, blades[index])
            record.update(
                index=index,
                config=config,
                environment=snapshot(problem.environment),
                simulation=snapshot(problem.simulation),
                observers=snapshot(problem.r_observers),
            )
            temporary = destination.with_suffix(".pkl.tmp")
            with temporary.open("wb") as handle:
                pickle.dump(record, handle, protocol=pickle.HIGHEST_PROTOCOL)
            temporary.replace(destination)
            transfer_result(destination, args.transfer_dir)
            progress.update(1)
            progress.set_postfix(blade=index, status=record["status"], refresh=False)


if __name__ == "__main__":
    main()
