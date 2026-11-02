from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def uniform_observer_grid(size: float, nx: int, ny: int) -> np.ndarray:
    """Return an ``(nx * ny, 3)`` observer grid in the x-y plane."""
    x_range = np.linspace(-size, size, nx)
    y_range = np.linspace(0.0, size, ny)
    x, y = np.meshgrid(x_range, y_range)
    return np.stack([x.ravel(), y.ravel(), np.zeros_like(x).ravel()], axis=1)


def semicircular_observer_array(radius: float, n_points: int) -> np.ndarray:
    """Return a semicircular observer array in the x-y plane."""
    angles = np.linspace(-np.pi / 2.0, np.pi / 2.0, n_points, endpoint=True)
    return np.stack(
        [
            radius * np.sin(angles),
            radius * np.cos(angles),
            np.zeros_like(angles),
        ],
        axis=1,
    )


def fibonacci_downward_hemisphere(
    radius: float,
    n_points: int,
) -> NDArray[np.float64]:
    """Return equal-weight points on the downstream ``x < 0`` hemisphere.

    The points are deterministic and centered at the origin.  Used with equal
    weights, they approximate a surface integral with weight
    ``2 * pi * radius**2 / n_points`` per observer.
    """

    radius = float(radius)
    n_points = int(n_points)
    if not np.isfinite(radius) or radius <= 0.0:
        raise ValueError("sphere radius must be finite and positive.")
    if n_points < 2:
        raise ValueError("n_points must be at least 2.")

    indices = np.arange(n_points, dtype=float)
    downward_coordinate = -(indices + 0.5) / n_points
    radial = np.sqrt(np.maximum(0.0, 1.0 - downward_coordinate**2))
    golden_angle = np.pi * (3.0 - np.sqrt(5.0))
    azimuth = golden_angle * indices
    return radius * np.column_stack(
        (
            downward_coordinate,
            radial * np.cos(azimuth),
            radial * np.sin(azimuth),
        )
    )


def axisymmetric_downward_hemisphere(
    radius: float,
    n_points: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return meridian observers and normalized hemisphere quadrature weights.

    Assumes rotation-averaged noise is symmetric about the x axis (axial
    inflow). Gauss-Legendre quadrature in mu = x/r covers -1 < mu < 0.
    The full azimuth is integrated analytically (2*pi radians). The downstream
    hemisphere x < 0 follows the assumed negative-x wake direction.
    Weights sum to one, matching a hemisphere area of 2*pi*radius**2.
    """
    radius = float(radius)
    n_points = int(n_points)
    if not np.isfinite(radius) or radius <= 0.0:
        raise ValueError("sphere radius must be finite and positive.")
    if n_points < 2:
        raise ValueError("n_points must be at least 2.")
    nodes, weights = np.polynomial.legendre.leggauss(n_points)
    mu = (nodes - 1.0) / 2.0
    observers = radius * np.column_stack((mu, -np.sqrt(1.0 - mu**2), np.zeros_like(mu)))
    return observers, weights / 2.0
