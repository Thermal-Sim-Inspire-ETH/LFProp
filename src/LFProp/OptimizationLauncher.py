from __future__ import annotations

import copy
import pickle
from pathlib import Path
from typing import Any, Mapping, Sequence
import tomllib

import numpy as np
import torch
from botorch.utils.multi_objective.hypervolume import Hypervolume
from FastBEMT import Environment, Simulation
from PropGen.GAN.GAN import GAN
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.moo.sms import SMSEMOA
from pymoo.constraints.eps import AdaptiveEpsilonConstraintHandling
from pymoo.core.problem import Problem
from pymoo.optimize import minimize
from pymoo.termination import get_termination

from .ProblemOutputs import ProblemOutputs


class PymooProblemAdapter(Problem):
    """Adapt LFProp's torch-based evaluator to Pymoo's array interface."""

    def __init__(self, problem: ProblemOutputs) -> None:
        self.problem = problem
        bounds = problem.bounds.detach().cpu().numpy()

        super().__init__(
            n_var=problem.dim,
            n_obj=2,
            n_constr=2,
            xl=np.asarray(bounds[0], dtype=float),
            xu=np.asarray(bounds[1], dtype=float),
        )

    def _evaluate(
        self,
        X: np.ndarray,
        out: dict[str, Any],
        *args: Any,
        **kwargs: Any,
    ) -> None:
        x_torch = torch.as_tensor(X, dtype=torch.float64)
        with torch.no_grad():
            y = self.problem(x_torch)
        out["F"] = -y[:, :2].detach().cpu().numpy()
        out["G"] = y[:, 2:].detach().cpu().numpy()


class RuntimeCallback:
    """Collect per-generation points and hypervolume during optimization."""

    def __init__(
        self,
        ref_point: Sequence[float],
        eta_schedule: Sequence[float] | None = None,
    ) -> None:
        self.ref_point = torch.tensor(ref_point, dtype=torch.float32)
        self.hv_history: list[float] = []
        self.points_history: list[dict[str, Any]] = []
        self.eta_schedule = None if eta_schedule is None else tuple(eta_schedule)

    def __call__(self, algorithm: Any) -> None:
        if self.eta_schedule is not None:
            self._update_mutation_eta(algorithm)

        epsilon_value = self._current_epsilon(algorithm)
        eta_value = self._current_eta(algorithm)
        n_gen = int(getattr(algorithm, "n_gen", -1))

        F = _to_numpy(algorithm.pop.get("F"))
        if F is None:
            return

        G = _to_numpy(algorithm.pop.get("G"))
        if G is not None and G.shape[1] > 0:
            feasible = np.all(G <= 0, axis=1)
            F_feasible = F[feasible]
        else:
            F_feasible = F

        if F_feasible.size == 0:
            hv_value = 0.0
        else:
            hv = Hypervolume(ref_point=self.ref_point)
            hv_value = float(hv.compute(-torch.tensor(F_feasible, dtype=torch.float32)))
        self.hv_history.append(hv_value)
        self.points_history.append({"F": F, "G": G})

        print(
            f"Generation {n_gen}: "
            f"epsilon = {epsilon_value:.3f}, eta = {eta_value:.3f}"
        )
        print(f"Hypervolume = {hv_value}")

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
                current_progress = (
                    int(getattr(algorithm, "n_gen", 1)) - 1
                ) / (n_gen_max - 1)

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

    gan = _build_gan(_section(config, "gan"), config_dir)
    environment = Environment(**dict(_section(config, "environment")))
    simulation = _build_simulation(simulation_config, device)
    problem = _build_problem(
        _section(config, "problem"),
        turbulence_config=_optional_section(config, "turbulence"),
        observer_batch_size=simulation_config.get("observer_batch_size"),
        environment=environment,
        simulation=simulation,
        gan=gan,
        config_dir=config_dir,
    )
    wrapped_problem = PymooProblemAdapter(problem)

    algorithm = _build_algorithm(_section(config, "algorithm"))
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

    results: list[dict[str, Any]] = []
    for idx, seed in enumerate(seeds, start=1):
        algo = copy.deepcopy(algorithm)
        callback = RuntimeCallback(ref_point, eta_schedule=eta_schedule)

        res = minimize(
            wrapped_problem,
            algo,
            termination=termination,
            verbose=verbose,
            seed=seed,
            callback=callback,
        )

        run_result = {
            "X": _to_numpy(getattr(res, "X", None)),
            "F": _to_numpy(getattr(res, "F", None)),
            "G": _to_numpy(getattr(res, "G", None)),
            "hv_history": callback.hv_history,
            "points_history": callback.points_history,
        }
        results.append(run_result)

        file_path = output_dir / f"{filename_prefix}_{idx:03d}.pkl"
        with file_path.open("wb") as handle:
            pickle.dump(run_result, handle, protocol=pickle.HIGHEST_PROTOCOL)

    return results


def _load_config(config_path: Path) -> dict[str, Any]:
    if not config_path.exists():
        raise FileNotFoundError(f"Optimization config not found: {config_path}")
    with config_path.open("rb") as handle:
        return tomllib.load(handle)


def _build_gan(config: Mapping[str, Any], config_dir: Path) -> GAN:
    gan_config = dict(config)
    checkpoint = _required(gan_config, "checkpoint")
    checkpoint_path = _resolve_path(checkpoint, config_dir)
    gan_config.pop("checkpoint")

    gan = GAN(**gan_config)
    gan.load_checkpoint(str(checkpoint_path))
    return gan


def _build_simulation(config: Mapping[str, Any], device: str) -> Simulation:
    simulation_config = dict(config)
    simulation_config["device"] = device
    simulation_config.pop("observer_batch_size", None)
    return Simulation(**simulation_config)


def _build_problem(
    config: Mapping[str, Any],
    *,
    turbulence_config: Mapping[str, Any],
    observer_batch_size: Any,
    environment: Environment,
    simulation: Simulation,
    gan: GAN,
    config_dir: Path,
) -> ProblemOutputs:
    problem_config = dict(config)
    problem_config.update(turbulence_config)
    if observer_batch_size is not None:
        problem_config["observer_batch_size"] = observer_batch_size

    parametrization_kwargs = dict(problem_config.get("parametrization_kwargs", {}))
    problem_config["parametrization_kwargs"] = parametrization_kwargs

    pca_path = problem_config.get("pca_path")
    if pca_path:
        problem_config["pca_path"] = _resolve_path(pca_path, config_dir)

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

    options = dict(algorithm_config.pop("options", {}))
    if "pop_size" in algorithm_config:
        options["pop_size"] = algorithm_config.pop("pop_size")
    if algorithm_config:
        unknown = ", ".join(sorted(algorithm_config))
        raise ValueError(f"Unknown algorithm config option(s): {unknown}")

    if name == "nsga2":
        algorithm = NSGA2(**options)
    elif name in {"sms_emoa", "smsemoa"}:
        algorithm = SMSEMOA(**options)
    else:
        raise ValueError(
            f"Unknown algorithm name: {name}. Use 'nsga2' or 'sms_emoa'."
        )

    if adaptive_epsilon:
        algorithm = AdaptiveEpsilonConstraintHandling(
            algorithm,
            perc_eps_until=perc_eps_until,
        )

    return algorithm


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
