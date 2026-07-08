from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
from botorch.utils.multi_objective.hypervolume import Hypervolume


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


def _to_numpy(value: Any) -> Optional[np.ndarray]:
    """Convert Torch tensors or array-like values to NumPy arrays."""
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        return value.copy()
    if hasattr(value, 'detach'):
        return value.detach().cpu().numpy().copy()
    return np.asarray(value).copy()
