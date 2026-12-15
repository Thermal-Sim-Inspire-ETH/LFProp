"""Shared radial section distributions for propeller geometry."""

from __future__ import annotations

import numpy as np


def exponential_radial_spacing(
    n_points: int,
    *,
    concentration: float = 2.5,
    dtype: np.dtype = np.float64,
) -> np.ndarray:
    """Return a normalized exponential grid with more stations near the tip."""
    if n_points < 2:
        raise ValueError("n_points must be at least 2.")
    if concentration < 0.0 or not np.isfinite(concentration):
        raise ValueError("concentration must be finite and non-negative.")
    parameter = np.linspace(0.0, 1.0, n_points, dtype=np.float64)
    if concentration == 0.0:
        return parameter.astype(dtype)
    denominator = np.expm1(concentration)
    radial = 1.0 - np.expm1(concentration * (1.0 - parameter)) / denominator
    radial[[0, -1]] = (0.0, 1.0)
    return radial.astype(dtype)
