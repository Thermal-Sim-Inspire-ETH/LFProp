"""Shared spline utilities for propeller GAN representations."""

from __future__ import annotations

import numpy as np
from scipy.interpolate import BSpline


def bspline_basis(
    parameters: np.ndarray, n_controls: int, degree: int = 3
) -> np.ndarray:
    """Return a clamped, uniform B-spline design matrix."""
    values = np.asarray(parameters, dtype=np.float64)
    if n_controls < 1:
        raise ValueError("n_controls must be positive.")
    degree = min(int(degree), int(n_controls) - 1)
    interior_count = n_controls - degree - 1
    interior = np.linspace(0.0, 1.0, interior_count + 2)[1:-1]
    knots = np.concatenate((np.zeros(degree + 1), interior, np.ones(degree + 1)))
    return BSpline.design_matrix(values, knots, degree).toarray().astype(np.float32)
