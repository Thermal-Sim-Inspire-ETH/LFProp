"""Data-calibrated spanwise leading/trailing-edge oscillation metrics."""

from __future__ import annotations

import numpy as np

from LFProp._vendor.propgen.GAN.PropellerCamberThicknessGANV5 import (
    _linear_resampling_matrix,
)
from LFProp._vendor.propgen.GAN.splines import bspline_basis

EDGE_START_FRACTION = 0.65
EDGE_END_FRACTION = 0.97
EDGE_EVALUATION_POINTS = 64
EDGE_TREND_CONTROLS = 8
EDGE_THRESHOLD_QUANTILE = 0.99


def edge_oscillation_operators(
    radial_grid: np.ndarray,
    *,
    start_fraction: float = EDGE_START_FRACTION,
    end_fraction: float = EDGE_END_FRACTION,
    evaluation_points: int = EDGE_EVALUATION_POINTS,
    trend_controls: int = EDGE_TREND_CONTROLS,
) -> tuple[np.ndarray, np.ndarray]:
    """Return radial-resampling and smooth-trend residual operators.

    Edge curves are evaluated on a uniform physical-span grid, then compared
    with their least-squares cubic B-spline trend.  The interval deliberately
    stops before the singular closing-tip station, whose rapid taper is not an
    oscillation.
    """
    radial = np.asarray(radial_grid, dtype=np.float64).reshape(-1)
    if len(radial) < 4 or np.any(~np.isfinite(radial)) or np.any(np.diff(radial) <= 0):
        raise ValueError("radial_grid must be finite and strictly increasing")
    if not 0.0 <= start_fraction < end_fraction <= 1.0:
        raise ValueError("edge span fractions must satisfy 0 <= start < end <= 1")
    if evaluation_points < 4 or not 4 <= trend_controls < evaluation_points:
        raise ValueError(
            "edge evaluation needs at least four points and 4 <= controls < points"
        )

    normalized = (radial - radial[0]) / (radial[-1] - radial[0])
    target = np.linspace(
        start_fraction, end_fraction, evaluation_points, dtype=np.float64
    )
    resampling = _linear_resampling_matrix(normalized, target).astype(np.float32)
    parameter = np.linspace(0.0, 1.0, evaluation_points, dtype=np.float64)
    basis = np.asarray(bspline_basis(parameter, trend_controls), dtype=np.float64)
    smooth_projection = basis @ np.linalg.pinv(basis)
    highpass = np.eye(evaluation_points) - smooth_projection
    return resampling, highpass.astype(np.float32)


def _common_normalized_radial_grid(radial_grid: np.ndarray) -> np.ndarray:
    radial = np.asarray(radial_grid, dtype=np.float64)
    if radial.ndim == 1:
        return radial
    if radial.ndim != 2:
        raise ValueError(
            "radial_grid must have shape (sections,) or (samples, sections)"
        )
    normalized = (radial - radial[:, :1]) / (radial[:, -1:] - radial[:, :1])
    if not np.allclose(normalized, normalized[:1], rtol=1.0e-6, atol=1.0e-7):
        raise ValueError("all samples must share one normalized radial grid")
    return normalized[0]


def edge_oscillation_energies(
    leading_edge: np.ndarray,
    trailing_edge: np.ndarray,
    radial_grid: np.ndarray,
    **operator_kwargs,
) -> tuple[np.ndarray, np.ndarray]:
    """Return centerline and chord-vector high-frequency energies per blade."""
    leading = np.asarray(leading_edge, dtype=np.float32)
    trailing = np.asarray(trailing_edge, dtype=np.float32)
    squeeze = leading.ndim == 2
    if squeeze:
        leading = leading[None]
        trailing = trailing[None]
    if leading.shape != trailing.shape or leading.ndim != 3 or leading.shape[-1] != 3:
        raise ValueError("edges must have shape (samples, sections, 3)")

    radial = _common_normalized_radial_grid(radial_grid)
    if leading.shape[1] != len(radial):
        raise ValueError("edge and radial station counts do not match")
    resampling, highpass = edge_oscillation_operators(radial, **operator_kwargs)
    center = 0.5 * (leading[..., (0, 2)] + trailing[..., (0, 2)])
    chord_vector = trailing[..., (0, 2)] - leading[..., (0, 2)]

    def energy(values: np.ndarray) -> np.ndarray:
        uniform = np.einsum("us,nsc->nuc", resampling, values, optimize=True)
        residual = np.einsum("vu,nuc->nvc", highpass, uniform, optimize=True)
        return np.mean(np.sum(np.square(residual), axis=-1), axis=-1)

    center_energy = energy(center)
    chord_energy = energy(chord_vector)
    if squeeze:
        return center_energy[0], chord_energy[0]
    return center_energy, chord_energy


def fit_edge_oscillation_reference(
    leading_edge: np.ndarray,
    trailing_edge: np.ndarray,
    radial_grid: np.ndarray,
    *,
    threshold_quantile: float = EDGE_THRESHOLD_QUANTILE,
    **operator_kwargs,
) -> dict[str, np.ndarray | float]:
    """Fit energy scales and an upper-quantile acceptance threshold."""
    if not 0.0 < threshold_quantile < 1.0:
        raise ValueError("threshold_quantile must lie strictly between zero and one")
    center, chord = edge_oscillation_energies(
        leading_edge, trailing_edge, radial_grid, **operator_kwargs
    )
    center_scale = max(float(np.mean(center)), 1.0e-12)
    chord_scale = max(float(np.mean(chord)), 1.0e-12)
    scores = np.sqrt(np.maximum(center / center_scale, chord / chord_scale))
    threshold = float(np.quantile(scores, threshold_quantile))
    return {
        "center_scale": center_scale,
        "chord_scale": chord_scale,
        "threshold": threshold,
        "threshold_quantile": float(threshold_quantile),
        "scores": scores.astype(np.float32),
    }


def edge_oscillation_metrics(
    leading_edge: np.ndarray,
    trailing_edge: np.ndarray,
    radial_grid: np.ndarray,
    *,
    center_scale: float,
    chord_scale: float,
    threshold: float,
    **operator_kwargs,
) -> dict[str, np.ndarray]:
    """Score edge curves and return their data-calibrated acceptance mask."""
    if center_scale <= 0.0 or chord_scale <= 0.0 or threshold <= 0.0:
        raise ValueError("edge scales and threshold must be positive")
    center, chord = edge_oscillation_energies(
        leading_edge, trailing_edge, radial_grid, **operator_kwargs
    )
    center_normalized = center / float(center_scale)
    chord_normalized = chord / float(chord_scale)
    scores = np.sqrt(np.maximum(center_normalized, chord_normalized))
    return {
        "center_energy": np.asarray(center),
        "chord_energy": np.asarray(chord),
        "center_normalized": np.asarray(center_normalized),
        "chord_normalized": np.asarray(chord_normalized),
        "score": np.asarray(scores),
        "accepted": np.asarray(scores <= threshold),
    }
