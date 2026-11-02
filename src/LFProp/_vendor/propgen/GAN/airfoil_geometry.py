from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CamberThicknessConversion:
    x: np.ndarray
    camber: np.ndarray
    half_thickness: np.ndarray
    raw_half_thickness: np.ndarray
    source_endpoint_gap: float
    raw_min_half_thickness: float
    crossing_count: int
    projection_l2: float


def cosine_spacing(n_points: int, *, dtype=np.float64) -> np.ndarray:
    """Return cosine-spaced chord positions including exact 0 and 1."""
    if n_points < 2:
        raise ValueError("n_points must be at least 2.")
    theta = np.linspace(0.0, np.pi, n_points, dtype=dtype)
    x = 0.5 * (1.0 - np.cos(theta))
    x[0] = 0.0
    x[-1] = 1.0
    return x


def _unique_surface(
    surface: np.ndarray,
    *,
    zero_endpoints: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Prepare one noisy surface as a single-valued graph y(x)."""
    x = np.clip(surface[:, 0], 0.0, 1.0)
    y = surface[:, 1]

    # Add exact endpoints. For closed training sections the requested zero
    # ordinates are restored below. Source-faithful round trips instead extend
    # the nearest measured ordinate to the exact endpoint, preserving finite
    # leading- or trailing-edge gaps.
    endpoint_y = (
        np.array([0.0, 0.0])
        if zero_endpoints
        else np.array([y[np.argmin(x)], y[np.argmax(x)]])
    )
    x = np.concatenate(([0.0], x, [1.0]))
    y = np.concatenate(([endpoint_y[0]], y, [endpoint_y[1]]))
    order = np.argsort(x, kind="stable")
    x = x[order]
    y = y[order]

    rounded_x = np.round(x, decimals=12)
    unique_x, inverse = np.unique(rounded_x, return_inverse=True)
    unique_y = np.zeros_like(unique_x)
    counts = np.zeros_like(unique_x)
    np.add.at(unique_y, inverse, y)
    np.add.at(counts, inverse, 1.0)
    unique_y /= counts

    if zero_endpoints:
        unique_y[unique_x == 0.0] = 0.0
        unique_y[unique_x == 1.0] = 0.0
    return unique_x, unique_y


def _airfoil_frame(
    points: np.ndarray,
) -> tuple[np.ndarray, int, float, np.ndarray, np.ndarray, float]:
    """Align an airfoil and insert a sub-sample estimate of its leading edge."""
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"Expected airfoil shape (n_points, 2), got {points.shape}.")
    if len(points) < 4:
        raise ValueError("An airfoil must contain at least four points.")
    if not np.isfinite(points).all():
        raise ValueError("Airfoil coordinates must be finite.")

    trailing_edge = 0.5 * (points[0] + points[-1])
    distances = np.linalg.norm(points - trailing_edge, axis=1)
    nearest_leading_edge_index = int(np.argmax(distances))
    if nearest_leading_edge_index in (0, len(points) - 1):
        raise ValueError("Could not locate an interior leading edge.")

    # A discretized rounded nose rarely has a vertex at the true leading edge.
    # Choosing the nearest vertex makes the selected side alternate between
    # span stations. Fit the three nose vertices in local arc length and insert
    # the minimum chordwise projection between them instead.
    nose = points[nearest_leading_edge_index - 1 : nearest_leading_edge_index + 2]
    local_s = np.array(
        (
            -np.linalg.norm(nose[1] - nose[0]),
            0.0,
            np.linalg.norm(nose[2] - nose[1]),
        )
    )
    rough_chord_axis = trailing_edge - points[nearest_leading_edge_index]
    rough_chord_axis /= np.linalg.norm(rough_chord_axis)
    projected = (nose - trailing_edge) @ rough_chord_axis
    projection_fit = np.polyfit(local_s, projected, 2)
    if projection_fit[0] > np.finfo(float).eps:
        leading_s = float(-projection_fit[1] / (2.0 * projection_fit[0]))
        leading_s = float(np.clip(leading_s, local_s[0], local_s[-1]))
    else:
        leading_s = 0.0
    leading_edge = np.array(
        [
            np.polyval(np.polyfit(local_s, nose[:, coordinate], 2), leading_s)
            for coordinate in range(2)
        ]
    )

    chord_vector = trailing_edge - leading_edge
    chord = float(np.linalg.norm(chord_vector))
    if chord <= np.finfo(float).eps:
        raise ValueError("Airfoil has a zero-length chord.")

    chord_axis = chord_vector / chord
    normal_axis = np.array([-chord_axis[1], chord_axis[0]])
    relative = points - leading_edge
    aligned = np.column_stack(
        (
            relative @ chord_axis / chord,
            relative @ normal_axis / chord,
        )
    )
    leading_edge_index = (
        nearest_leading_edge_index + 1
        if leading_s >= 0.0
        else nearest_leading_edge_index
    )
    aligned = np.insert(aligned, leading_edge_index, (0.0, 0.0), axis=0)
    endpoint_gap = float(np.linalg.norm(points[0] - points[-1]) / chord)
    return (
        aligned,
        leading_edge_index,
        endpoint_gap,
        leading_edge,
        chord_axis,
        chord,
    )


def _align_airfoil(points: np.ndarray) -> tuple[np.ndarray, int, float]:
    """Align an ordered airfoil to a unit chord from LE=(0,0) to TE=(1,0)."""
    aligned, leading_edge_index, endpoint_gap, *_ = _airfoil_frame(points)
    return aligned, leading_edge_index, endpoint_gap


def airfoil_to_camber_thickness(
    points: np.ndarray,
    *,
    n_points: int = 96,
    minimum_half_thickness: float = 1e-6,
    zero_endpoints: bool = True,
) -> CamberThicknessConversion:
    """Convert an ordered airfoil boundary to cosine-sampled camber/thickness.

    The source is expected to run from one trailing-edge side, around the
    leading edge, and back to the other trailing-edge side. Small source
    crossings are repaired by the pointwise least-squares projection
    ``half_thickness = max(raw_half_thickness, floor)`` while camber is
    preserved.
    """
    if minimum_half_thickness < 0:
        raise ValueError("minimum_half_thickness must be nonnegative.")

    aligned, leading_edge_index, endpoint_gap = _align_airfoil(points)
    first_branch = aligned[: leading_edge_index + 1]
    second_branch = aligned[leading_edge_index:]
    if np.mean(first_branch[:, 1]) >= np.mean(second_branch[:, 1]):
        upper, lower = first_branch, second_branch
    else:
        upper, lower = second_branch, first_branch

    upper_x, upper_y = _unique_surface(upper, zero_endpoints=zero_endpoints)
    lower_x, lower_y = _unique_surface(lower, zero_endpoints=zero_endpoints)
    x = cosine_spacing(n_points)
    upper_sampled = np.interp(x, upper_x, upper_y)
    lower_sampled = np.interp(x, lower_x, lower_y)
    if zero_endpoints:
        upper_sampled[[0, -1]] = 0.0
        lower_sampled[[0, -1]] = 0.0

    camber = 0.5 * (upper_sampled + lower_sampled)
    raw_half_thickness = 0.5 * (upper_sampled - lower_sampled)

    floor = minimum_half_thickness * 4.0 * x * (1.0 - x)
    half_thickness = np.maximum(raw_half_thickness, floor)
    if zero_endpoints:
        camber[[0, -1]] = 0.0
        half_thickness[[0, -1]] = 0.0

    correction = half_thickness - raw_half_thickness
    return CamberThicknessConversion(
        x=x,
        camber=camber,
        half_thickness=half_thickness,
        raw_half_thickness=raw_half_thickness,
        source_endpoint_gap=endpoint_gap,
        raw_min_half_thickness=float(np.min(raw_half_thickness[1:-1])),
        crossing_count=int(np.count_nonzero(raw_half_thickness[1:-1] <= 0.0)),
        projection_l2=float(np.sqrt(np.mean(correction**2))),
    )


def ordered_airfoil_to_camber_thickness(
    points: np.ndarray,
    *,
    n_points: int = 96,
    minimum_half_thickness: float = 1e-6,
    zero_endpoints: bool = True,
) -> CamberThicknessConversion:
    """Convert an APC-ordered contour without inferring its surface labels.

    APC dictionary sections are an explicit TE -> upper -> LE -> lower -> TE
    contour.  The leading-edge sample is the minimum chordwise coordinate, so
    the two branches are known from their array positions.  This deliberately
    avoids assigning sides from a fitted normal or a perimeter traversal.
    """
    if minimum_half_thickness < 0:
        raise ValueError("minimum_half_thickness must be nonnegative.")
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 4:
        raise ValueError("Expected an airfoil contour with shape (points, 2).")
    if not np.isfinite(points).all():
        raise ValueError("Airfoil coordinates must be finite.")

    # Preserve the authoritative APC branch ordering, but do not use the
    # minimum-x source vertex as the nose.  A rounded LE is generally located
    # between samples; treating the nearest vertex as x=0 collapses upper and
    # lower onto one another over the first chord stations.  _airfoil_frame
    # inserts a quadratic, sub-sample LE estimate and aligns the true chord.
    aligned, leading_edge_index, endpoint_gap, *_ = _airfoil_frame(points)
    # Reverse only the upper branch so both are parameterized LE -> TE.
    upper = aligned[: leading_edge_index + 1][::-1]
    lower = aligned[leading_edge_index:]
    if zero_endpoints:
        # APC profiles may retain a finite TE gap.  Removing it only at x=1
        # creates a bulbous last interval.  Taper each branch's endpoint
        # ordinate linearly over the chord, preserving the LE while producing
        # a clean sharp closure at the TE.
        upper = upper.copy()
        lower = lower.copy()
        upper[:, 1] -= upper[:, 0] * upper[-1, 1]
        lower[:, 1] -= lower[:, 0] * lower[-1, 1]
    upper_x, upper_y = _unique_surface(upper, zero_endpoints=zero_endpoints)
    lower_x, lower_y = _unique_surface(lower, zero_endpoints=zero_endpoints)
    x = cosine_spacing(n_points)
    upper_sampled = np.interp(x, upper_x, upper_y)
    lower_sampled = np.interp(x, lower_x, lower_y)
    if zero_endpoints:
        upper_sampled[[0, -1]] = 0.0
        lower_sampled[[0, -1]] = 0.0

    camber = 0.5 * (upper_sampled + lower_sampled)
    raw_half_thickness = 0.5 * (upper_sampled - lower_sampled)
    floor = minimum_half_thickness * 4.0 * x * (1.0 - x)
    half_thickness = np.maximum(raw_half_thickness, floor)
    if zero_endpoints:
        camber[[0, -1]] = 0.0
        half_thickness[[0, -1]] = 0.0
    correction = half_thickness - raw_half_thickness
    return CamberThicknessConversion(
        x=x,
        camber=camber,
        half_thickness=half_thickness,
        raw_half_thickness=raw_half_thickness,
        source_endpoint_gap=endpoint_gap,
        raw_min_half_thickness=float(np.min(raw_half_thickness[1:-1])),
        crossing_count=int(np.count_nonzero(raw_half_thickness[1:-1] <= 0.0)),
        projection_l2=float(np.sqrt(np.mean(correction**2))),
    )
