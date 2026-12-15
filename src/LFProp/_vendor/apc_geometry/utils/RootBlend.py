"""Shared cubic Hermite blend between a root section and the first airfoil."""

from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicHermiteSpline


def hermite_root_blend(
    r: np.ndarray,
    end_r: float,
    root_value: np.ndarray | float,
    end_value: np.ndarray | float,
    end_slope: np.ndarray | float,
) -> np.ndarray:
    """Evaluate the root transition on ``r`` between radius zero and ``end_r``.

    The slope is zero at the root and equals ``end_slope`` at ``end_r``.
    """
    root_value = np.asarray(root_value, dtype=float)
    return CubicHermiteSpline(
        [0.0, end_r],
        np.stack((root_value, end_value)),
        np.stack((np.zeros_like(root_value), end_slope)),
        axis=0,
    )(r)
