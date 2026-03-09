from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence
import copy
import pickle

import numpy as np
import torch
from botorch.utils.multi_objective.hypervolume import Hypervolume
from pymoo.optimize import minimize


class RuntimeCallback:
    """Collect per-generation points and hypervolume during optimization.

    Stores objective values (F), constraint values (G), and hypervolume history.
    """

    def __init__(
        self,
        ref_point: Sequence[float],
        eta_schedule: Optional[Sequence[float]] = None,
    ) -> None:
        self.ref_point = torch.tensor(ref_point, dtype=torch.float32)
        self.hv_history: List[float] = []
        self.points_history: List[Dict[str, Any]] = []
        self.eta_schedule = None if eta_schedule is None else tuple(eta_schedule)

    def __call__(self, algorithm: Any) -> None:
        if self.eta_schedule is not None:
            self._update_mutation_eta(algorithm)

        epsilon_value = self._current_epsilon(algorithm)
        eta_value = self._current_eta(algorithm)
        n_gen = int(getattr(algorithm, 'n_gen', -1))

        F = _to_numpy(algorithm.pop.get('F'))
        if F is None:
            return

        G = algorithm.pop.get('G')
        G = None if G is None else _to_numpy(G)

        if G is not None and G.shape[1] > 0:
            # Feasibility is based on non-positive constraint violations.
            feasible = np.all(G <= 0, axis=1)
            F_feasible = F[feasible]
        else:
            F_feasible = F

        if F_feasible.size == 0:
            hv_value = 0.0
        else:
            # Pymoo uses minimization; we negate for hypervolume in objective space.
            hv = Hypervolume(ref_point=self.ref_point)
            hv_value = float(hv.compute(-torch.tensor(F_feasible, dtype=torch.float32)))
        self.hv_history.append(hv_value)

        self.points_history.append(
            {
                'F': F,
                'G': G,
            }
        )
        print(f'Generation {n_gen}: epsilon = {epsilon_value:.3f}, eta = {eta_value:.3f}')
        print(f'Hypervolume = {hv_value}')

    def _current_eta(self, algorithm: Any) -> Optional[float]:
        """Return current mutation eta if available."""
        mutation = getattr(getattr(algorithm, 'mating', None), 'mutation', None)
        if mutation is None or not hasattr(mutation, 'eta'):
            return 0

        eta = getattr(mutation, 'eta')
        if hasattr(eta, 'value'):
            eta = eta.value

        try:
            return float(eta)
        except (TypeError, ValueError):
            return 0

    def _current_epsilon(self, algorithm: Any) -> Optional[float]:
        """Return current epsilon used for constraint handling if available."""
        config = getattr(algorithm, 'adapted_config', None)
        if isinstance(config, dict) and 'cv_eps' in config:
            try:
                return float(config['cv_eps'])
            except (TypeError, ValueError):
                pass

        return 0

    def _update_mutation_eta(self, algorithm: Any) -> None:
        """Update polynomial-mutation eta from a linear generation schedule."""
        if self.eta_schedule is None:
            return

        mutation = getattr(getattr(algorithm, 'mating', None), 'mutation', None)
        if mutation is None or not hasattr(mutation, 'eta'):
            return

        eta_start, eta_end, n_gen_max = self.eta_schedule
        eta_start = float(eta_start)
        eta_end = float(eta_end)
        n_gen_max_int = int(n_gen_max)

        # If AdaptiveEpsilonConstraintHandling is active, keep eta fixed until eps handling ends.
        start_progress = float(getattr(algorithm, 'perc_eps_until', 0.0))
        start_progress = min(max(start_progress, 0.0), 1.0)

        termination = getattr(algorithm, 'termination', None)
        current_progress = getattr(termination, 'perc', None) if termination is not None else None

        if current_progress is not None:
            current_progress = min(max(float(current_progress), 0.0), 1.0)
            if start_progress >= 1.0:
                schedule_progress = 0.0
            elif current_progress <= start_progress:
                schedule_progress = 0.0
            else:
                schedule_progress = (current_progress - start_progress) / (1.0 - start_progress)
        elif n_gen_max_int <= 1:
            schedule_progress = 0.0
        else:
            gen = int(getattr(algorithm, 'n_gen', 1))
            current_progress = min(max((gen - 1) / (n_gen_max_int - 1), 0.0), 1.0)
            if start_progress >= 1.0:
                schedule_progress = 0.0
            elif current_progress <= start_progress:
                schedule_progress = 0.0
            else:
                schedule_progress = (current_progress - start_progress) / (1.0 - start_progress)

        schedule_progress = min(max(schedule_progress, 0.0), 1.0)
        eta_value = eta_start + schedule_progress * (eta_end - eta_start)

        mutation.eta = eta_value


@dataclass
class RunResult:
    """Serialized outputs for a single run."""

    X: Optional[np.ndarray]
    F: Optional[np.ndarray]
    G: Optional[np.ndarray]
    hv_history: List[float]
    points_history: List[Dict[str, Any]]


class AlgorithmRunner:
    """Run a Pymoo algorithm multiple times and persist results.

    Args:
        algorithm: A configured Pymoo algorithm instance.
        output_dir: Folder where run artifacts will be stored.
        ref_point: Reference point used for hypervolume.
        filename_prefix: Prefix for each run pickle file.
    """

    def __init__(
        self,
        algorithm: Any,
        output_dir: str | Path,
        ref_point: Sequence[float],
        eta_schedule: Optional[Sequence[float]] = None,
        filename_prefix: str = 'run',
    ) -> None:
        self.algorithm = algorithm
        self.output_dir = Path(output_dir)
        self.ref_point = ref_point
        self.eta_schedule = eta_schedule
        self.filename_prefix = filename_prefix
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def run(
        self,
        problem: Any,
        n_runs: int,
        termination: Any,
        seeds: Optional[Iterable[int]] = None,
        verbose: bool = True,
    ) -> List[RunResult]:
        """Execute multiple runs and save results to disk.

        Args:
            problem: Pymoo problem instance.
            n_runs: Number of runs to perform.
            termination: Pymoo termination object or specification.
            seeds: Optional iterable of seeds, one per run.
            verbose: Whether to log progress from Pymoo.

        Returns:
            A list of RunResult objects (also saved to disk).
        """
        if n_runs <= 0:
            raise ValueError('n_runs must be a positive integer.')

        seeds_list = list(seeds) if seeds is not None else [None] * n_runs
        if len(seeds_list) != n_runs:
            raise ValueError('seeds must be the same length as n_runs.')

        results: List[RunResult] = []
        for idx, seed in enumerate(seeds_list, start=1):
            algo = copy.deepcopy(self.algorithm)
            callback = RuntimeCallback(self.ref_point, eta_schedule=self.eta_schedule)

            res = minimize(
                problem,
                algo,
                termination=termination,
                verbose=verbose,
                seed=seed,
                callback=callback,
            )

            run_result = RunResult(
                X=_to_numpy(getattr(res, "X", None)),
                F=_to_numpy(getattr(res, "F", None)),
                G=_to_numpy(getattr(res, "G", None)),
                hv_history=callback.hv_history,
                points_history=callback.points_history,
            )
            results.append(run_result)

            file_path = self.output_dir / f"{self.filename_prefix}_{idx:03d}.pkl"
            with file_path.open('wb') as handle:
                pickle.dump(run_result, handle, protocol=pickle.HIGHEST_PROTOCOL)

        return results

    def run_two_phase(
        self,
        problem_phase1: Any,
        problem_phase2: Any,
        n_runs: int,
        termination_phase1: Any,
        termination_phase2: Any,
        seeds: Optional[Iterable[int]] = None,
        verbose: bool = True,
    ) -> List[RunResult]:
        """Execute two-phase optimization runs and save results to disk.

        Phase 1 runs with problem_phase1, then phase 2 continues from phase 1's
        final population with problem_phase2. Histories are combined.

        Args:
            problem_phase1: Pymoo problem instance for phase 1.
            problem_phase2: Pymoo problem instance for phase 2.
            n_runs: Number of runs to perform.
            termination_phase1: Termination for phase 1.
            termination_phase2: Termination for phase 2.
            seeds: Optional iterable of seeds, one per run.
            verbose: Whether to log progress from Pymoo.

        Returns:
            A list of RunResult objects (also saved to disk).
        """
        if n_runs <= 0:
            raise ValueError('n_runs must be a positive integer.')

        seeds_list = list(seeds) if seeds is not None else [None] * n_runs
        if len(seeds_list) != n_runs:
            raise ValueError('seeds must be the same length as n_runs.')

        results: List[RunResult] = []
        for idx, seed in enumerate(seeds_list, start=1):
            # Phase 1
            algo_phase1 = copy.deepcopy(self.algorithm)
            callback_phase1 = RuntimeCallback(self.ref_point, eta_schedule=self.eta_schedule)

            print(f"\n{'='*60}")
            print(f"Run {idx}/{n_runs} - Phase 1")
            print(f"{'='*60}")

            res_phase1 = minimize(
                problem_phase1,
                algo_phase1,
                termination=termination_phase1,
                verbose=verbose,
                seed=seed,
                callback=callback_phase1,
            )

            # Phase 2
            algo_phase2 = copy.deepcopy(self.algorithm)
            # Override the sampling with the final population from phase 1
            algo_phase2.sampling = res_phase1.pop
            callback_phase2 = RuntimeCallback(self.ref_point, eta_schedule=self.eta_schedule)

            print(f"\n{'='*60}")
            print(f"Run {idx}/{n_runs} - Phase 2")
            print(f"{'='*60}")

            res_phase2 = minimize(
                problem_phase2,
                algo_phase2,
                termination=termination_phase2,
                verbose=verbose,
                seed=seed,
                callback=callback_phase2,
            )

            # Combine histories
            run_result = RunResult(
                X=_to_numpy(getattr(res_phase2, "X", None)),
                F=_to_numpy(getattr(res_phase2, "F", None)),
                G=_to_numpy(getattr(res_phase2, "G", None)),
                hv_history=callback_phase1.hv_history + callback_phase2.hv_history,
                points_history=callback_phase1.points_history + callback_phase2.points_history,
            )
            results.append(run_result)

            file_path = self.output_dir / f"{self.filename_prefix}_{idx:03d}.pkl"
            with file_path.open('wb') as handle:
                pickle.dump(run_result, handle, protocol=pickle.HIGHEST_PROTOCOL)

        return results


def _to_numpy(value: Any) -> Optional[np.ndarray]:
    """Convert Torch tensors or array-like values to NumPy arrays."""
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        return value.copy()
    if hasattr(value, 'detach'):
        return value.detach().cpu().numpy().copy()
    return np.asarray(value).copy()
