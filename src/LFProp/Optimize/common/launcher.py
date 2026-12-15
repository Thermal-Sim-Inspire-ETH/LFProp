from __future__ import annotations

import copy
import pickle
import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.moo.sms import SMSEMOA
from pymoo.constraints.eps import AdaptiveEpsilonConstraintHandling
from pymoo.core.problem import Problem
from pymoo.indicators.hv import HV
from pymoo.operators.sampling.lhs import LHS
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.optimize import minimize
from pymoo.termination import get_termination
from threadpoolctl import threadpool_limits

from ...Analyze._neuralfoil_torch import resolve_inference_device
from ...Analyze.environment import Environment
from ...Analyze.simulation import Simulation
from ..generative.airfoil_generator import AirfoilGenerator
from .problem import ProblemOutputs


class PymooProblemAdapter(Problem):
    """Adapt LFProp's torch-based evaluator to Pymoo's array interface."""

    def __init__(self, problem: ProblemOutputs) -> None:
        self.problem = problem
        self.run_index: int | None = None
        self.evaluation_count = 0
        bounds = problem.bounds.detach().cpu().numpy()

        super().__init__(
            n_var=problem.dim,
            n_obj=2,
            n_constr=2,
            xl=np.asarray(bounds[0], dtype=float),
            xu=np.asarray(bounds[1], dtype=float),
            requires_kwargs=True,
        )

    def _evaluate(
        self,
        X: np.ndarray,
        out: dict[str, Any],
        *args: Any,
        **kwargs: Any,
    ) -> None:
        algorithm = kwargs.get("algorithm")
        generation_value = getattr(algorithm, "n_gen", None)
        generation = None if generation_value is None else int(generation_value)
        evaluation_start = self.evaluation_count + 1

        x_torch = torch.as_tensor(X, dtype=torch.float64)
        with torch.no_grad():
            y = self.problem(
                x_torch,
                run_index=self.run_index,
                generation=generation,
                evaluation_start=evaluation_start,
            )
        design_rpms = self.problem.last_design_rpms
        if design_rpms is None or np.asarray(design_rpms).shape != (len(X),):
            raise RuntimeError(
                "Problem evaluation did not return one design RPM per candidate."
            )
        condition_rpms = self.problem.last_condition_rpms
        expected_shape = (len(X), len(self.problem.min_thrust))
        if condition_rpms is None or np.asarray(condition_rpms).shape != expected_shape:
            raise RuntimeError("Problem evaluation is missing per-condition RPMs.")
        out["condition_rpms"] = np.asarray(condition_rpms, dtype=float)
        self.evaluation_count += len(X)
        out["F"] = -y[:, :2].detach().cpu().numpy()
        out["G"] = y[:, 2:].detach().cpu().numpy()
        out["design_rpm"] = np.asarray(design_rpms, dtype=float)

    def begin_run(self, run_index: int) -> None:
        """Set run context and restart cumulative evaluation numbering."""
        self.run_index = int(run_index)
        self.evaluation_count = 0


def build_problem_from_config(
    config_path: str | Path,
    *,
    checkpoint_path: str | Path | None = None,
    gan_overrides: Mapping[str, Any] | None = None,
) -> ProblemOutputs:
    """Build a reconstruction-compatible problem from an optimization TOML."""
    config_path = Path(config_path).resolve()
    config = _load_config(config_path)
    return _build_configured_problem(
        config,
        config_path.parent,
        checkpoint_path=checkpoint_path,
        gan_overrides=gan_overrides,
    )


def _build_configured_problem(
    config: Mapping[str, Any],
    config_dir: Path,
    *,
    checkpoint_path: str | Path | None = None,
    gan_overrides: Mapping[str, Any] | None = None,
) -> ProblemOutputs:
    """Construct the shared evaluator for runs and geometry reconstruction."""
    simulation_config = _section(config, "simulation")
    device = _configured_device(simulation_config.get("device", "auto"))
    torch_threads = simulation_config.get("torch_threads", 8)
    if (
        isinstance(torch_threads, bool)
        or not isinstance(torch_threads, int)
        or torch_threads <= 0
    ):
        raise ValueError("[simulation].torch_threads must be a positive integer.")
    blas_threads = simulation_config.get("blas_threads", 1)
    if (
        isinstance(blas_threads, bool)
        or not isinstance(blas_threads, int)
        or blas_threads <= 0
    ):
        raise ValueError("[simulation].blas_threads must be a positive integer.")
    neuralfoil_device = resolve_inference_device(
        simulation_config.get("neuralfoil_device", "auto")
    )
    # BLAS pools are process-wide. Configure them once, before calibration and
    # candidate/polar workers, instead of racing per-worker context managers.
    # BEMT uses CPU BLAS even when acoustics and the GAN run on CUDA.
    threadpool_limits(limits=blas_threads, user_api="blas")
    if torch.device(device).type == "cpu":
        torch.set_num_threads(torch_threads)
    gan_config = dict(_optional_section(config, "gan"))
    if checkpoint_path is not None:
        gan_config["checkpoint"] = str(Path(checkpoint_path).resolve())
    if gan_overrides is not None:
        gan_config.update(gan_overrides)
    parametrization = str(
        _section(config, "problem").get("parametrization", "parametric")
    )
    gan = None
    if parametrization.strip().lower() != "ffd":
        gan = _build_airfoil_generator(gan_config, config_dir)
    environment = Environment(**dict(_section(config, "environment")))
    simulation = _build_simulation(simulation_config, device)
    problem_config = dict(_section(config, "problem"))
    parametrization_kwargs = dict(problem_config.get("parametrization_kwargs", {}))
    if (
        parametrization.strip().lower() == "ffd"
        and parametrization_kwargs.get("displacement_mode") == "parent"
    ):
        # Finite operator bounds cover the maximum reachable lineage extent.
        parametrization_kwargs["displacement_steps"] = int(
            _required(_section(config, "optimization"), "n_gen")
        )
        problem_config["parametrization_kwargs"] = parametrization_kwargs
    return _build_problem(
        problem_config,
        airfoil_config=_optional_section(config, "airfoils"),
        geometry_config=_section(config, "geometry"),
        turbulence_config=_optional_section(config, "turbulence"),
        observer_batch_size=simulation_config.get("observer_batch_size"),
        bemt_workers=simulation_config.get("bemt_workers", 1),
        bemt_polar_workers=simulation_config.get("bemt_polar_workers", 1),
        acoustic_batch_size=simulation_config.get("acoustic_batch_size", 1),
        neuralfoil_device=neuralfoil_device,
        environment=environment,
        simulation=simulation,
        gan=gan,
        config_dir=config_dir,
    )


class RuntimeCallback:
    """Collect per-generation points and hypervolume during optimization."""

    def __init__(
        self,
        ref_point: Sequence[float],
        eta_schedule: Sequence[float] | None = None,
        *,
        checkpoint_path: Path | None = None,
        design_space: Mapping[str, Any] | None = None,
    ) -> None:
        self.ref_point = np.asarray(ref_point, dtype=float)
        if self.ref_point.shape != (2,) or not np.all(np.isfinite(self.ref_point)):
            raise ValueError(
                "ref_point must contain two finite values in Pymoo's "
                "minimization objective space."
            )
        self.hv_history: list[float] = []
        self.points_history: list[dict[str, Any]] = []
        self.eta_schedule = None if eta_schedule is None else tuple(eta_schedule)
        self.checkpoint_path = checkpoint_path
        self.design_space = dict(design_space or {})
        self.last_algorithm: Any | None = None

    def __call__(self, algorithm: Any) -> None:
        self.last_algorithm = algorithm
        if self.eta_schedule is not None:
            self._update_mutation_eta(algorithm)

        epsilon_value = self._current_epsilon(algorithm)
        eta_value = self._current_eta(algorithm)
        n_gen = int(getattr(algorithm, "n_gen", -1))

        F = _to_numpy(algorithm.pop.get("F"))
        if F is None:
            return

        G = _to_numpy(algorithm.pop.get("G"))
        design_rpm = _population_design_rpms(algorithm.pop, len(F))
        if G is not None and G.shape[1] > 0:
            feasible = np.all(G <= 0, axis=1)
            F_feasible = F[feasible]
        else:
            F_feasible = F

        if F_feasible.size == 0:
            hv_value = 0.0
        else:
            # ``F`` is already in Pymoo's minimization convention:
            # [-aerodynamic efficiency, +acoustic intensity].  The reference
            # point is configured in that same space, so it must not be
            # negated a second time here.
            hv = HV(ref_point=self.ref_point)
            hv_value = float(hv(F_feasible))
        self.hv_history.append(hv_value)
        self.points_history.append(
            {
                "F": F,
                "G": G,
                "design_rpm": design_rpm,
                "condition_rpms": _population_condition_rpms(algorithm.pop, len(F)),
            }
        )

        print(
            f"Generation {n_gen}: hypervolume = {hv_value:.6g} | "
            f"epsilon = {epsilon_value:.3f} | eta = {eta_value:.3f}"
        )
        self.write_checkpoint(status="running")

    def write_checkpoint(self, *, status: str) -> None:
        """Atomically save the latest completed optimizer generation."""
        if self.checkpoint_path is None or self.last_algorithm is None:
            return
        population = getattr(self.last_algorithm, "pop", None)
        if population is None:
            return
        X = _to_numpy(population.get("X"))
        result = {
            "X": X,
            "F": _to_numpy(population.get("F")),
            "G": _to_numpy(population.get("G")),
            "design_rpm": _population_design_rpms(population, len(X)),
            "condition_rpms": _population_condition_rpms(population, len(X)),
            "hv_history": self.hv_history,
            "points_history": self.points_history,
            "design_space": self.design_space,
            "status": status,
            "generation": int(getattr(self.last_algorithm, "n_gen", -1)),
        }
        _write_pickle_atomic(self.checkpoint_path, result)

    def _current_eta(self, algorithm: Any) -> float:
        mutation = getattr(getattr(algorithm, "mating", None), "mutation", None)
        if mutation is None or not hasattr(mutation, "eta"):
            return 0.0

        eta = getattr(mutation, "eta")
        if hasattr(eta, "value"):
            eta = eta.value

        try:
            return float(eta)
        except (TypeError, ValueError):
            return 0.0

    def _current_epsilon(self, algorithm: Any) -> float:
        config = getattr(algorithm, "adapted_config", None)
        if isinstance(config, dict) and "cv_eps" in config:
            try:
                return float(config["cv_eps"])
            except (TypeError, ValueError):
                pass
        return 0.0

    def _update_mutation_eta(self, algorithm: Any) -> None:
        if self.eta_schedule is None:
            return

        mutation = getattr(getattr(algorithm, "mating", None), "mutation", None)
        if mutation is None or not hasattr(mutation, "eta"):
            return

        eta_start, eta_end, n_gen_max = self.eta_schedule
        start_progress = min(
            max(float(getattr(algorithm, "perc_eps_until", 0.0)), 0.0),
            1.0,
        )
        termination = getattr(algorithm, "termination", None)
        current_progress = (
            getattr(termination, "perc", None) if termination is not None else None
        )

        if current_progress is None:
            n_gen_max = int(n_gen_max)
            if n_gen_max <= 1:
                current_progress = 0.0
            else:
                current_progress = (int(getattr(algorithm, "n_gen", 1)) - 1) / (
                    n_gen_max - 1
                )

        current_progress = min(max(float(current_progress), 0.0), 1.0)
        if start_progress >= 1.0 or current_progress <= start_progress:
            schedule_progress = 0.0
        else:
            schedule_progress = (current_progress - start_progress) / (
                1.0 - start_progress
            )

        mutation.eta = float(eta_start) + schedule_progress * (
            float(eta_end) - float(eta_start)
        )


def run_optimization_from_config(config_path: str | Path) -> list[dict[str, Any]]:
    """Read an optimization TOML file and run the configured optimization."""

    config_path = Path(config_path).resolve()
    config = _load_config(config_path)
    config_dir = config_path.parent

    simulation_config = _section(config, "simulation")
    device = _configured_device(simulation_config.get("device", "auto"))
    print(f"PyTorch device: {device}")
    print(f"Optimization config: {config_path}")

    problem = _build_configured_problem(config, config_dir)
    wrapped_problem = PymooProblemAdapter(problem)

    algorithm = _build_algorithm(_section(config, "algorithm"))
    if problem.parametrization == "ffd":
        from ..deformative.sampling import ReferenceSeededSampling

        reference = np.zeros(problem.dim)
        if problem.r_tip_index is not None:
            reference[problem.r_tip_index] = problem.ffd.geometry["tip_radius"]
        if np.any(reference < wrapped_problem.xl) or np.any(
            reference > wrapped_problem.xu
        ):
            raise ValueError("FFD bounds must include the undeformed reference blade.")
        algorithm.initialization.sampling = ReferenceSeededSampling(
            algorithm.initialization.sampling,
            reference,
            shape_dim=len(problem.ffd.bounds),
            max_displacement=(
                problem.ffd.max_displacement
                if problem.ffd.displacement_mode == "parent"
                else None
            ),
        )
        if problem.ffd.displacement_mode == "parent":
            from ..deformative.mating import ParentRelativeMating

            mating = algorithm.mating
            algorithm.mating = ParentRelativeMating(
                mating.selection,
                mating.crossover,
                mating.mutation,
                shape_dim=len(problem.ffd.bounds),
                max_displacement=problem.ffd.max_displacement,
                repair=mating.repair,
                eliminate_duplicates=mating.eliminate_duplicates,
                n_max_iterations=mating.n_max_iterations,
            )

    options = _section(config, "optimization")
    n_gen = int(_required(options, "n_gen"))
    n_runs = int(_required(options, "n_runs"))
    if n_runs <= 0:
        raise ValueError("n_runs must be a positive integer.")

    verbose = bool(options.get("verbose", True))
    ref_point = _required(options, "ref_point")
    eta_schedule = options.get("eta_schedule") or None
    seeds = _seeds_for_runs(options.get("seeds"), n_runs)
    termination = get_termination("n_gen", n_gen)

    output_dir = _resolve_path(_required(options, "output_dir"), config_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    filename_prefix = str(options.get("filename_prefix", "run"))
    print(f"Optimization output: {output_dir}")
    print(f"Problem dimensionality: {problem.dim}", flush=True)
    print(
        "Population compute: "
        f"{problem.bemt_workers} BEMT worker(s), "
        f"{problem.bemt_polar_workers} section-polar worker(s) per BEMT, "
        f"{problem.acoustic_batch_size} acoustic candidate(s) per tensor batch, "
        f"{torch.get_num_threads()} PyTorch CPU thread(s), "
        f"{_section(config, 'simulation').get('blas_threads', 1)} BLAS thread(s) per worker, "
        f"{getattr(problem, 'neuralfoil_device', 'cpu')} NeuralFoil device"
    )
    if problem.rpm_bounds is not None:
        print(
            f"Inner RPM search ({problem.rpm_search_mode}): "
            f"{problem.rpm_bounds[0]:.0f} to {problem.rpm_bounds[1]:.0f} RPM, "
            f"tolerance {problem.rpm_search_tolerance:g} RPM"
        )
    if problem.reference_blade_path is not None:
        print(
            "Reference calibration: "
            f"{problem.reference_blade_path} at {problem.reference_rpm:.0f} RPM"
        )
    if problem.advance_ratios is not None:
        conditions = ", ".join(
            f"J={ratio:g}: {thrust:.4f} N"
            for ratio, thrust in zip(
                problem.advance_ratios,
                problem.min_thrust,
                strict=True,
            )
        )
        print(f"Advance-ratio thrust baselines: {conditions}")
        if problem.objectives_are_relative:
            print("Objectives: weighted ratios relative to APC 10x7E")
    print(f"Stress formulation: {problem.stress_model}")
    print(f"Material density: {problem.material_density:.1f} kg/m^3")
    if problem.reference_max_stress is not None:
        stress_ratios = (
            np.zeros(1, dtype=float)
            if problem.advance_ratios is None
            else problem.advance_ratios
        )
        references = ", ".join(
            f"J={ratio:g}: {stress:.3f} MPa"
            for ratio, stress in zip(
                stress_ratios,
                problem.reference_max_stress,
                strict=True,
            )
        )
        print(f"Stress constraint: worst relative APC margin ({references})")
    else:
        print(f"Allowable stress: {problem.material_strength:.1f} MPa")
    if problem.reference_planform_area is not None:
        print(
            "Nominal-span reference planform area: "
            f"{problem.reference_planform_area:.10f} m^2 per blade"
        )
        print(
            "Reference twist envelope: "
            f"{problem.reference_twist_bounds[0]:.4f} to "
            f"{problem.reference_twist_bounds[1]:.4f} deg"
        )
    elif problem.parametrization in {"apc_bezier", "apc_continuous"}:
        print(
            "Planform area: unconstrained; tip radius and dimensional chord "
            "shape are independent optimization variables"
        )
        if problem.r_hub > 0.0:
            print(
                "APC aerodynamic grid starts at the physical hub "
                f"(r={problem.r_hub:.5f} m); the geometric extension reaches r=0"
            )
        else:
            print("APC radial grid starts at r=0 (zero-radius hub closure)")
        if problem.fixed_root_chord is not None:
            print(f"Fixed root chord: {problem.fixed_root_chord:.8f} m")

    live_plotter = _build_live_plotter(
        _optional_section(config, "plotting"),
        output_dir,
        ref_point=ref_point,
    )
    results: list[dict[str, Any]] = []
    design_space = _design_space_metadata(problem)
    try:
        for idx, seed in enumerate(seeds, start=1):
            algo = copy.deepcopy(algorithm)
            file_path = output_dir / f"{filename_prefix}_{idx:03d}.pkl"
            callback = RuntimeCallback(
                ref_point,
                eta_schedule=eta_schedule,
                checkpoint_path=file_path,
                design_space=design_space,
            )
            wrapped_problem.begin_run(idx)
            if live_plotter is not None:
                live_plotter.reset(run_index=idx)
                problem.candidate_callback = live_plotter.update

            try:
                res = minimize(
                    wrapped_problem,
                    algo,
                    termination=termination,
                    verbose=verbose,
                    seed=seed,
                    callback=callback,
                )
            except KeyboardInterrupt:
                callback.write_checkpoint(status="interrupted")
                raise

            design_vectors = _to_numpy(getattr(res, "X", None))
            design_rpm = _result_design_rpms(res, problem, design_vectors)
            run_result = {
                "X": design_vectors,
                "F": _to_numpy(getattr(res, "F", None)),
                "G": _to_numpy(getattr(res, "G", None)),
                "design_rpm": design_rpm,
                "condition_rpms": _result_condition_rpms(res, problem, design_vectors),
                "hv_history": callback.hv_history,
                "points_history": callback.points_history,
                "design_space": design_space,
                "status": "complete",
                "generation": len(callback.points_history),
            }
            results.append(run_result)
            _write_pickle_atomic(file_path, run_result)
    finally:
        if live_plotter is not None:
            live_plotter.finish()

    return results


def _design_space_metadata(problem: ProblemOutputs) -> dict[str, Any]:
    """Return configuration metadata stored with complete and partial runs."""
    return {
        "parametrization": problem.parametrization,
        "parametrization_kwargs": dict(problem.parametrization_kwargs),
        "shape_dim": problem.shape_dim,
        "dim": problem.dim,
        "rpm_index": problem.rpm_index,
        "r_tip_index": problem.r_tip_index,
        "radius_mode": (
            "deformed"
            if problem.parametrization == "ffd" and problem.ffd.allow_radial_movement
            else "optimized"
            if problem.r_tip_bounds is not None
            else "fixed"
        ),
        "rpm_bounds": problem.rpm_bounds,
        "rpm_search_mode": problem.rpm_search_mode,
        "rpm_search_tolerance": problem.rpm_search_tolerance,
        "rpm_search_max_iterations": problem.rpm_search_max_iterations,
        "advance_ratios": problem.advance_ratios,
        "advance_ratio_weights": problem.advance_ratio_weights,
        "reference_blade_path": problem.reference_blade_path,
        "reference_rpm": problem.reference_rpm,
        "min_thrust": problem.min_thrust,
        "reference_aerodynamic_efficiency": (problem.reference_aerodynamic_efficiency),
        "reference_acoustic_intensity": problem.reference_acoustic_intensity,
        "r_tip_bounds": problem.r_tip_bounds,
        "hub_radius_mode": "fixed",
        "hub_radius": problem.r_hub,
        "fixed_root_chord": problem.fixed_root_chord,
        "stress_model": problem.stress_model,
        "youngs_modulus": problem.youngs_modulus,
        "poisson_ratio": problem.poisson_ratio,
        "material_density": problem.material_density,
        "material_strength": problem.material_strength,
        "reference_max_stress": problem.reference_max_stress,
        "n_downward_hemisphere_observers": (problem.n_downward_hemisphere_observers),
        "sphere_radius": problem.sphere_radius,
        "n_observers_per_side": problem.n_observers_per_side,
        "acoustic_area_size": problem.size,
        "contour_level": problem.contour_level,
        "downwards_surface_weight": problem.downwards_surface_weight,
        "calculate_contour_area": problem.calculate_contour_area,
        "reference_planform_area": problem.reference_planform_area,
        "reference_twist_bounds": problem.reference_twist_bounds,
    }


def _write_pickle_atomic(path: Path, value: Any) -> None:
    """Replace a pickle only after its new contents have been written fully."""
    temporary_path = path.with_name(f".{path.name}.tmp")
    with temporary_path.open("wb") as handle:
        pickle.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)
        handle.flush()
    temporary_path.replace(path)


def _resolve_design_rpms(
    problem: ProblemOutputs,
    design_vectors: np.ndarray | None,
) -> np.ndarray | None:
    """Resolve operating RPMs in the same order as saved design vectors."""
    if design_vectors is None:
        return None
    blade_dicts = problem.generate_blade_dicts(design_vectors)
    return np.asarray(
        [blade["design_rpm"] for blade in blade_dicts],
        dtype=float,
    )


def _population_design_rpms(population: Any, expected_count: int) -> np.ndarray:
    """Return RPM data carried by Pymoo individuals in population order."""
    try:
        values = population.get("design_rpm")
    except (AttributeError, KeyError):
        values = None
    if values is None:
        raise RuntimeError("Pymoo population is missing per-candidate design RPMs.")
    rpms = np.asarray(values, dtype=float).reshape(-1)
    if rpms.shape != (expected_count,):
        raise RuntimeError(
            "Pymoo population design RPM count does not match its candidate count: "
            f"expected {expected_count}, got {rpms.size}."
        )
    return rpms


def _population_condition_rpms(
    population: Any, expected_count: int
) -> np.ndarray | None:
    """Read schedules without flattening their condition dimension."""
    try:
        values = population.get("condition_rpms")
    except (AttributeError, KeyError):
        return None
    if values is None or all(value is None for value in values):
        return None
    rpms = np.asarray(values, dtype=float)
    if rpms.ndim != 2 or rpms.shape[0] != expected_count:
        raise RuntimeError("Population condition RPMs do not match its candidates.")
    return rpms


def _result_condition_rpms(
    result: Any,
    problem: ProblemOutputs,
    design_vectors: np.ndarray | None,
) -> np.ndarray | None:
    if design_vectors is None:
        return None
    optimum = getattr(result, "opt", None)
    if optimum is not None:
        values = _population_condition_rpms(optimum, len(design_vectors))
        if values is not None:
            return values
    return np.asarray(
        [
            blade["condition_rpms"]
            for blade in problem.generate_blade_dicts(design_vectors)
        ],
        dtype=float,
    )


def _result_design_rpms(
    result: Any,
    problem: ProblemOutputs,
    design_vectors: np.ndarray | None,
) -> np.ndarray | None:
    """Read final RPMs from evaluated individuals, with legacy fallback."""
    if design_vectors is None:
        return None
    optimum = getattr(result, "opt", None)
    if optimum is not None:
        try:
            return _population_design_rpms(optimum, len(design_vectors))
        except RuntimeError:
            pass
    return _resolve_design_rpms(problem, design_vectors)


def _load_config(config_path: Path) -> dict[str, Any]:
    if not config_path.exists():
        raise FileNotFoundError(f"Optimization config not found: {config_path}")
    with config_path.open("rb") as handle:
        return tomllib.load(handle)


def _build_airfoil_generator(
    config: Mapping[str, Any],
    config_dir: Path,
) -> AirfoilGenerator:
    gan_config = dict(config)
    checkpoint = _required(gan_config, "checkpoint")
    checkpoint_path = _resolve_path(checkpoint, config_dir)
    gan_config.pop("checkpoint")

    return AirfoilGenerator.from_checkpoint(checkpoint_path, **gan_config)


def _build_simulation(config: Mapping[str, Any], device: str) -> Simulation:
    simulation_config = dict(config)
    simulation_config["device"] = device
    simulation_config.pop("observer_batch_size", None)
    simulation_config.pop("bemt_workers", None)
    simulation_config.pop("bemt_polar_workers", None)
    simulation_config.pop("acoustic_batch_size", None)
    simulation_config.pop("torch_threads", None)
    simulation_config.pop("blas_threads", None)
    simulation_config.pop("neuralfoil_device", None)
    return Simulation(**simulation_config)


def _build_problem(
    config: Mapping[str, Any],
    *,
    airfoil_config: Mapping[str, Any],
    geometry_config: Mapping[str, Any],
    turbulence_config: Mapping[str, Any],
    observer_batch_size: Any,
    bemt_workers: Any,
    bemt_polar_workers: Any,
    acoustic_batch_size: Any,
    neuralfoil_device: Any,
    environment: Environment,
    simulation: Simulation,
    gan: AirfoilGenerator,
    config_dir: Path,
) -> ProblemOutputs:
    problem_config = dict(config)
    problem_config.update(geometry_config)
    problem_config.update(turbulence_config)
    airfoil_settings = dict(airfoil_config)
    problem_config["n_airfoils"] = airfoil_settings.get("n_airfoils", 2)
    problem_config["airfoil_interpolation"] = airfoil_settings.get(
        "interpolation", "coordinates"
    )
    unknown_airfoil_options = set(airfoil_settings) - {"n_airfoils", "interpolation"}
    if unknown_airfoil_options:
        unknown = ", ".join(sorted(unknown_airfoil_options))
        raise ValueError(f"Unknown [airfoils] config option(s): {unknown}")
    if observer_batch_size is not None:
        problem_config["observer_batch_size"] = observer_batch_size
    problem_config["bemt_workers"] = bemt_workers
    problem_config["bemt_polar_workers"] = bemt_polar_workers
    problem_config["acoustic_batch_size"] = acoustic_batch_size
    problem_config["neuralfoil_device"] = neuralfoil_device

    parametrization_kwargs = dict(problem_config.get("parametrization_kwargs", {}))
    reference_blade_path = parametrization_kwargs.get("reference_blade_path")
    if reference_blade_path:
        parametrization_kwargs["reference_blade_path"] = _resolve_path(
            reference_blade_path,
            config_dir,
        )
    problem_config["parametrization_kwargs"] = parametrization_kwargs

    pca_path = problem_config.get("pca_path")
    if pca_path:
        problem_config["pca_path"] = _resolve_path(pca_path, config_dir)

    reference_blade_path = problem_config.get("reference_blade_path")
    if reference_blade_path:
        problem_config["reference_blade_path"] = _resolve_path(
            reference_blade_path,
            config_dir,
        )

    return ProblemOutputs(
        environment=environment,
        simulation=simulation,
        gan=gan,
        **problem_config,
    )


def _build_algorithm(config: Mapping[str, Any]) -> Any:
    algorithm_config = dict(config)
    name = str(algorithm_config.pop("name", "nsga2")).lower().replace("-", "_")
    adaptive_epsilon = bool(algorithm_config.pop("adaptive_epsilon", False))
    perc_eps_until = float(algorithm_config.pop("perc_eps_until", 0.5))
    sampling_name = str(algorithm_config.pop("sampling", "random")).lower()

    options = dict(algorithm_config.pop("options", {}))
    if "pop_size" in algorithm_config:
        options["pop_size"] = algorithm_config.pop("pop_size")
    if algorithm_config:
        unknown = ", ".join(sorted(algorithm_config))
        raise ValueError(f"Unknown algorithm config option(s): {unknown}")

    if sampling_name in {"random", "uniform"}:
        options["sampling"] = FloatRandomSampling()
    elif sampling_name in {"lhs", "latin_hypercube", "latin-hypercube"}:
        options["sampling"] = LHS()
    else:
        raise ValueError(
            f"Unknown algorithm sampling: {sampling_name!r}. Use 'random' or 'lhs'."
        )

    if name == "nsga2":
        algorithm = NSGA2(**options)
    elif name in {"sms_emoa", "smsemoa"}:
        algorithm = SMSEMOA(**options)
    else:
        raise ValueError(f"Unknown algorithm name: {name}. Use 'nsga2' or 'sms_emoa'.")

    if adaptive_epsilon:
        algorithm = AdaptiveEpsilonConstraintHandling(
            algorithm,
            perc_eps_until=perc_eps_until,
        )

    return algorithm


def _build_live_plotter(
    config: Mapping[str, Any],
    output_dir: Path,
    *,
    ref_point: Sequence[float],
) -> Any | None:
    settings = dict(config)
    enabled = settings.pop("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError("[plotting].enabled must be true or false.")

    airfoil_points = int(settings.pop("airfoil_points", 100))
    filename = str(settings.pop("filename", "optimization_progress.png"))
    if settings:
        unknown = ", ".join(sorted(settings))
        raise ValueError(f"Unknown plotting config option(s): {unknown}")
    if not enabled:
        return None
    if airfoil_points < 8:
        raise ValueError("[plotting].airfoil_points must be at least 8.")
    if not filename or Path(filename).name != filename:
        raise ValueError("[plotting].filename must be a plain filename.")

    try:
        from .plotting import LiveOptimizationPlotter

        plotter = LiveOptimizationPlotter(
            output_path=output_dir / filename,
            airfoil_points=airfoil_points,
            ref_point=ref_point,
        )
    except Exception as exc:
        print(f"Live plotting could not be initialized: {exc}")
        return None
    print(f"Optimization progress image: {plotter.output_path}")
    return plotter


def _seeds_for_runs(value: Any, n_runs: int) -> list[Any]:
    if value is None:
        return [None] * n_runs

    seeds = list(value)
    if not seeds:
        return [None] * n_runs
    if len(seeds) != n_runs:
        raise ValueError("seeds must be empty or the same length as n_runs.")
    return seeds


def _to_numpy(value: Any) -> np.ndarray | None:
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        return value.copy()
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy().copy()
    return np.asarray(value).copy()


def _configured_device(value: Any) -> str:
    device = str(value).lower()
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return str(value)


def _resolve_path(value: Any, base_dir: Path) -> Path:
    path = Path(str(value)).expanduser()
    if path.is_absolute():
        return path
    return (base_dir / path).resolve()


def _section(config: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    value = config.get(name)
    if not isinstance(value, Mapping):
        raise ValueError(f"Missing [{name}] section in optimization config.")
    return value


def _optional_section(config: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    value = config.get(name, {})
    if not isinstance(value, Mapping):
        raise ValueError(f"[{name}] must be a table in optimization config.")
    return value


def _required(config: Mapping[str, Any], name: str) -> Any:
    if name not in config:
        raise ValueError(f"Missing required config option: {name}")
    return config[name]
