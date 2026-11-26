"""Basic utility functions for airfoil geometry operations."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.interpolate import make_interp_spline


def compute_centroid(x_coords: np.ndarray, y_coords: np.ndarray) -> np.ndarray:
    """Compute centroid of a closed 2D polygon using the shoelace formula."""
    x = np.asarray(x_coords, dtype=float)
    y = np.asarray(y_coords, dtype=float)
    if x[0] != x[-1] or y[0] != y[-1]:
        x = np.append(x, x[0])
        y = np.append(y, y[0])

    cross = x[:-1] * y[1:] - x[1:] * y[:-1]
    area = 0.5 * np.sum(cross)
    if area == 0:
        raise ValueError("Polygon area is zero; centroid is undefined.")

    centroid_x = np.sum((x[:-1] + x[1:]) * cross) / (6.0 * area)
    centroid_y = np.sum((y[:-1] + y[1:]) * cross) / (6.0 * area)
    return np.array([centroid_x, centroid_y])


def rotate_airfoil(
    x: np.ndarray,
    z: np.ndarray,
    twist_deg: float,
    com_shift: Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate airfoil coordinates around centroid and apply center-of-mass shift."""
    com = compute_centroid(x, z)
    x_centered = x - com[0]
    z_centered = z - com[1]

    theta = np.radians(-twist_deg)
    cos_t, sin_t = np.cos(theta), np.sin(theta)

    x_rotated = cos_t * x_centered - sin_t * z_centered - com_shift[0]
    z_rotated = sin_t * x_centered + cos_t * z_centered + com_shift[1]

    return x_rotated, z_rotated


def signed_area_2d(points_xz: np.ndarray) -> float:
    """Return signed area of a closed 2D polygon embedded in the XZ plane."""
    x = points_xz[:, 0]
    z = points_xz[:, 1]
    return 0.5 * np.sum(x * np.roll(z, -1) - np.roll(x, -1) * z)


def resample_airfoil_cubic(section_xy: np.ndarray, n_points: int) -> np.ndarray:
    """Close and resample an airfoil with periodic cubic B-spline interpolation."""
    section_xy = np.array(section_xy, dtype=float, copy=True)
    if section_xy.shape[0] < 4:
        raise ValueError(
            "Airfoil section must contain at least 4 points for cubic B-spline interpolation."
        )

    # Airfoils are ordered from the upper trailing edge, around the leading
    # edge, to the lower trailing edge. Merge a finite trailing-edge gap before
    # fitting the periodic spline; appending the upper endpoint instead leaves
    # the lower endpoint in the fit and creates a diagonal closing segment when
    # the resampled section is lofted.
    trailing_edge = 0.5 * (section_xy[0] + section_xy[-1])
    section_xy[0] = trailing_edge
    section_xy[-1] = trailing_edge

    deltas = np.linalg.norm(np.diff(section_xy, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(deltas)])

    keep = np.concatenate([[True], np.diff(cumulative) > 1e-12])
    section_xy = section_xy[keep]
    cumulative = cumulative[keep]

    if section_xy.shape[0] < 4:
        raise ValueError("Airfoil section collapsed after removing duplicate points.")

    spline_x = make_interp_spline(cumulative, section_xy[:, 0], k=3, bc_type="periodic")
    spline_y = make_interp_spline(cumulative, section_xy[:, 1], k=3, bc_type="periodic")

    samples = np.linspace(0.0, cumulative[-1], n_points, endpoint=False)
    return np.column_stack([spline_x(samples), spline_y(samples)])


def resample_airfoil_cosine(
    section_xy: np.ndarray,
    n_chordwise_points: int,
) -> np.ndarray:
    """Resample both airfoil sides at shared cosine-distributed chord stations.

    The returned closed contour follows the APC ordering TE -> LE -> TE.  The
    leading and trailing edge points are shared by both sides, so ``n``
    chordwise stations produce ``2 * n - 1`` contour rows including the
    repeated trailing-edge closure.
    """
    section_xy = np.asarray(section_xy, dtype=float)
    if section_xy.ndim != 2 or section_xy.shape[1] != 2:
        raise ValueError("Airfoil section must have shape (n_points, 2).")
    if section_xy.shape[0] < 4:
        raise ValueError("Airfoil section must contain at least 4 points.")
    if n_chordwise_points < 4:
        raise ValueError("n_chordwise_points must be at least 4.")

    points = np.array(section_xy, dtype=float, copy=True)
    trailing_edge = 0.5 * (points[0] + points[-1])
    points[0] = trailing_edge
    points[-1] = trailing_edge
    leading_index = int(np.argmin(points[:, 0]))
    if leading_index in (0, len(points) - 1):
        raise ValueError("Could not locate an interior airfoil leading edge.")

    # Parameterize both sides LE -> TE as single-valued y(x) graphs.  Averaging
    # duplicate x coordinates makes the interpolation stable at rounded noses.
    first = points[: leading_index + 1][::-1]
    second = points[leading_index:]

    def unique_graph(side: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        order = np.argsort(side[:, 0], kind="stable")
        x = side[order, 0]
        y = side[order, 1]
        rounded_x = np.round(x, decimals=14)
        unique_x, inverse = np.unique(rounded_x, return_inverse=True)
        unique_y = np.zeros_like(unique_x)
        counts = np.zeros_like(unique_x)
        np.add.at(unique_y, inverse, y)
        np.add.at(counts, inverse, 1.0)
        return unique_x, unique_y / counts

    first_x, first_y = unique_graph(first)
    second_x, second_y = unique_graph(second)
    leading_x = max(float(first_x[0]), float(second_x[0]))
    trailing_x = min(float(first_x[-1]), float(second_x[-1]))
    if trailing_x <= leading_x:
        raise ValueError("Airfoil has no positive chordwise interpolation range.")

    angle = np.linspace(0.0, np.pi, n_chordwise_points)
    fraction = 0.5 * (1.0 - np.cos(angle))
    target_x = leading_x + fraction * (trailing_x - leading_x)
    first_sampled = np.column_stack((target_x, np.interp(target_x, first_x, first_y)))
    second_sampled = np.column_stack(
        (target_x, np.interp(target_x, second_x, second_y))
    )

    leading_edge = 0.5 * (first_sampled[0] + second_sampled[0])
    trailing_edge = 0.5 * (first_sampled[-1] + second_sampled[-1])
    first_sampled[0] = second_sampled[0] = leading_edge
    first_sampled[-1] = second_sampled[-1] = trailing_edge
    return np.vstack((first_sampled[::-1], second_sampled[1:]))
