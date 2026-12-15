"""Shared helpers for aeroacoustic solvers."""

from __future__ import annotations

from collections.abc import Sequence
from os import PathLike

import numpy as np
import torch

from ..acoustic_metrics import a_weighting_db, spl_spectrum_to_overall_level
from ..kinematics import Kinematics

ArrayLike = np.ndarray | torch.Tensor | Sequence[float] | Sequence[Sequence[float]]
PathInput = str | PathLike[str]


def observer_tensor(
    observers: ArrayLike,
    *,
    dtype: torch.dtype,
    device: torch.device | str,
) -> torch.Tensor:
    """Return observer coordinates as a contiguous ``(O, 3)`` tensor."""
    values = torch.as_tensor(observers, dtype=dtype, device=device)
    if values.ndim == 1:
        values = values.unsqueeze(0)
    if values.ndim != 2 or values.shape[1] != 3:
        raise ValueError("observers must have shape (O, 3).")
    return values.contiguous()


def normalize_observer_batch_size(
    observer_batch_size: int | None,
    *,
    observer_count: int,
) -> int | None:
    """Return a useful observer batch size, or ``None`` for one full batch."""
    if observer_batch_size is None:
        return None
    batch_size = int(observer_batch_size)
    if batch_size <= 0:
        raise ValueError("observer_batch_size must be greater than zero.")
    if batch_size >= observer_count:
        return None
    return batch_size


def set_weighted_levels(solver) -> None:
    """Derive A-weighted and overall levels from ``solver.spl`` (observer, f)."""
    solver.spl_a = solver.spl + a_weighting_db(solver.frequencies)[None, :]
    solver.ospl = spl_spectrum_to_overall_level(
        solver.spl,
        solver.frequencies,
        frequency_dim=1,
    )
    solver.oaspl = spl_spectrum_to_overall_level(
        solver.spl,
        solver.frequencies,
        weighted=True,
        frequency_dim=1,
    )


def merge_batch_attributes(solver, batch_results, names, *, dim: int) -> None:
    """Concatenate per-observer-batch tensors onto the solver along ``dim``."""
    for name in names:
        values = torch.cat([result[name] for result in batch_results], dim=dim)
        setattr(solver, name, values)


def resolve_kinematics(solver, kinematics, mismatch_message: str) -> None:
    """Adopt supplied or cached kinematics matching the solver, or build them.

    The selection is also cached on the propeller for later solvers.
    """
    if kinematics is not None:
        if not solver._kinematics_matches(kinematics):
            raise ValueError(mismatch_message)
        solver.kinematics = kinematics
    elif solver._kinematics_matches(solver.propeller.kinematics):
        solver.kinematics = solver.propeller.kinematics
    else:
        solver.kinematics = Kinematics(solver.propeller, rpm=solver.rpm)
    solver.propeller.kinematics = solver.kinematics


def run_in_observer_batches(
    solver,
    observers: torch.Tensor,
    batch_size: int,
    *,
    retain_source_terms: bool,
    **options,
) -> None:
    """Run observer batches in order and merge their results onto the solver."""
    batch_results = []
    for start in range(0, int(observers.shape[0]), batch_size):
        solver._run_observer_batch(
            observers[start : start + batch_size],
            retain_source_terms=retain_source_terms,
            **options,
        )
        batch_results.append(
            solver._snapshot_batch_results(retain_source_terms=retain_source_terms)
        )
    solver._merge_batch_results(
        observers,
        batch_results,
        retain_source_terms=retain_source_terms,
    )
