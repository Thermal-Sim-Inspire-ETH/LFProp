"""Backend-independent blade geometry for STL and STEP generation."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.interpolate import CubicHermiteSpline

from .utils.AirfoilUtils import (
    compute_centroid,
    resample_airfoil_cosine,
    resample_airfoil_cubic,
    signed_area_2d,
)
from .utils.HubGeometry import HUB_GEOMETRY_TYPES

M_PER_INCH = 0.0254
MM_PER_METER = 1000.0
FINAL_EXPORT_ROTATION_X_DEG = -90.0


def _repair_legacy_root_winding(airfoils: np.ndarray) -> np.ndarray:
    """Recover a legacy linear root blend whose endpoints had opposite winding.

    Only the identifiable rank-one transition is changed. Arbitrary malformed
    input contours are not repaired by discarding lobes or taking a convex hull.
    The source dictionary is never modified.
    """
    root = airfoils[0]
    direction = airfoils[1] - root
    norm_squared = float(np.sum(direction**2))
    if norm_squared < 1e-24:
        return airfoils
    coefficients = np.einsum("ijk,jk->i", airfoils - root, direction) / norm_squared
    residual = np.max(
        np.abs(airfoils - root - coefficients[:, None, None] * direction),
        axis=(1, 2),
    )
    stop = next(
        (i for i in range(2, len(airfoils)) if residual[i] > 1e-9), len(airfoils)
    )
    anchor = int(np.argmax(coefficients[:stop]))
    if anchor < 2 or signed_area_2d(root) * signed_area_2d(airfoils[anchor]) >= 0:
        return airfoils
    corrected_root = (
        root[::-1]
        if np.linalg.norm(root[0] - root[-1]) < 1e-12
        else np.vstack((root[:1], root[:0:-1]))
    )
    result = airfoils.copy()
    fractions = coefficients[:stop] / coefficients[anchor]
    result[:stop] = (1.0 - fractions[:, None, None]) * corrected_root + fractions[
        :, None, None
    ] * airfoils[anchor]
    return result


def _close_section(points_xyz: np.ndarray) -> np.ndarray:
    """Append the first point to close a section if needed."""
    if np.linalg.norm(points_xyz[0] - points_xyz[-1]) > 1e-9:
        return np.vstack([points_xyz, points_xyz[0]])
    return points_xyz


def _prepare_blade_output_dir(
    output_dir: str,
    propeller_name: str,
    stale_patterns: Sequence[str],
) -> str:
    """Create a blade-output folder and remove stale generated files."""
    blade_output_dir = Path(output_dir) / propeller_name
    blade_output_dir.mkdir(parents=True, exist_ok=True)

    for pattern in stale_patterns:
        for stale_path in blade_output_dir.glob(pattern):
            if stale_path.is_file():
                stale_path.unlink()

    return str(blade_output_dir)


def blade_rotation_angles(n_blades: int) -> tuple[float, ...]:
    """Return the equally spaced Z-axis rotations for all blades."""
    if int(n_blades) < 1:
        raise ValueError("n_blades must be >= 1.")
    return tuple(
        360.0 * blade_index / float(n_blades) for blade_index in range(int(n_blades))
    )


def _resolve_hub_geometry(
    blade_dict: dict[str, Any],
) -> tuple[float, float, str]:
    """Resolve hub radius and family thickness from blade-dictionary metadata."""
    try:
        outer_radius_m = float(blade_dict["hub_radius"])
    except KeyError as exc:
        raise KeyError('blade_dict is missing required key: "hub_radius"') from exc

    try:
        hub_geometry_key = blade_dict["hub_geometry_key"]
    except KeyError as exc:
        raise KeyError(
            'blade_dict is missing required key: "hub_geometry_key"'
        ) from exc
    if not isinstance(hub_geometry_key, str):
        raise TypeError('blade_dict["hub_geometry_key"] must be a string.')
    if hub_geometry_key not in HUB_GEOMETRY_TYPES:
        valid_keys = ", ".join(sorted(HUB_GEOMETRY_TYPES))
        raise ValueError(
            f'Unknown blade_dict["hub_geometry_key"] {hub_geometry_key!r}. '
            f"Expected one of: {valid_keys}."
        )

    _, _, thickness = HUB_GEOMETRY_TYPES[hub_geometry_key]
    outer_radius_in = outer_radius_m / M_PER_INCH
    return float(outer_radius_in), float(thickness), str(hub_geometry_key)


def _as_1d_array(blade_dict: dict[str, Any], key: str) -> np.ndarray:
    values = np.asarray(blade_dict[key], dtype=float)
    if values.ndim != 1:
        raise ValueError(f'blade_dict["{key}"] must be a 1D array.')
    return values


def _validate_and_extract_blade_dict(
    blade_dict: dict[str, Any],
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    int,
]:
    """Read and validate the blade-dictionary contract."""
    required_keys = {
        "r",
        "chord",
        "twist",
        "sweep",
        "rake",
        "airfoils",
        "n_blades",
        "hub_radius",
        "tip_radius",
        "hub_geometry_key",
    }
    missing_keys = sorted(required_keys.difference(blade_dict))
    if missing_keys:
        raise KeyError(f"blade_dict is missing required keys: {missing_keys}")

    _resolve_hub_geometry(blade_dict)

    r_list = _as_1d_array(blade_dict, "r")
    chord_list = _as_1d_array(blade_dict, "chord")
    twist_list = _as_1d_array(blade_dict, "twist")
    sweep_list = _as_1d_array(blade_dict, "sweep")
    rake_list = _as_1d_array(blade_dict, "rake")
    airfoil_sections = np.asarray(blade_dict["airfoils"], dtype=float)
    n_blades = int(blade_dict["n_blades"])
    hub_radius = float(blade_dict["hub_radius"])
    tip_radius = float(blade_dict["tip_radius"])

    if len(r_list) < 2:
        raise ValueError('blade_dict["r"] must contain at least 2 radial sections.')
    if np.any(np.diff(r_list) <= 0.0):
        raise ValueError('blade_dict["r"] must be strictly increasing.')
    if n_blades < 1:
        raise ValueError('blade_dict["n_blades"] must be >= 1.')
    if not 0.0 <= hub_radius < tip_radius:
        raise ValueError(
            "blade_dict radii must satisfy "
            '0 <= blade_dict["hub_radius"] < blade_dict["tip_radius"].'
        )
    if airfoil_sections.ndim != 3 or airfoil_sections.shape[2] != 2:
        raise ValueError(
            'blade_dict["airfoils"] must have shape (n_sections, n_points, 2).'
        )

    expected_length = len(r_list)
    for key, values in (
        ("chord", chord_list),
        ("twist", twist_list),
        ("sweep", sweep_list),
        ("rake", rake_list),
    ):
        if len(values) != expected_length:
            raise ValueError(
                f'blade_dict["{key}"] must have the same length as blade_dict["r"].'
            )

    if airfoil_sections.shape[0] != expected_length:
        raise ValueError(
            'blade_dict["airfoils"] must have the same section count as '
            'blade_dict["r"].'
        )

    return (
        r_list,
        chord_list,
        twist_list,
        sweep_list,
        rake_list,
        airfoil_sections,
        n_blades,
    )


def _prepare_section_points(
    section_xy: np.ndarray,
    n_profile_points: int,
    use_resample: bool,
) -> np.ndarray:
    """Return normalized section points, optionally resampled."""
    section_xy = np.asarray(section_xy, dtype=float)
    if section_xy.shape[0] < 4:
        raise ValueError("Each airfoil section must have at least 4 points.")

    if use_resample:
        return resample_airfoil_cubic(section_xy, n_profile_points)

    if np.linalg.norm(section_xy[0] - section_xy[-1]) <= 1e-12:
        return section_xy[:-1]
    return section_xy


def _ellipse_airfoil(
    aspect_ratio: float,
    n_points: int,
    reference_airfoil: np.ndarray,
) -> np.ndarray:
    """Build an arc-length-sampled ellipse matching the airfoil orientation."""
    theta = np.linspace(0.0, 2.0 * np.pi, max(n_points * 4, 16))
    dense_points = np.column_stack(
        (
            0.5 * (1.0 + np.cos(theta)),
            0.5 * float(aspect_ratio) * np.sin(theta),
        )
    )

    segment_lengths = np.linalg.norm(np.diff(dense_points, axis=0), axis=1)
    distance = np.concatenate(([0.0], np.cumsum(segment_lengths)))
    target_distance = np.linspace(0.0, distance[-1], n_points)
    ellipse = np.column_stack(
        (
            np.interp(target_distance, distance, dense_points[:, 0]),
            np.interp(target_distance, distance, dense_points[:, 1]),
        )
    )

    if signed_area_2d(ellipse) * signed_area_2d(reference_airfoil) < 0.0:
        ellipse = ellipse[::-1]
    return ellipse


def _extend_sections_through_hub(
    r_list: np.ndarray,
    chord_list: np.ndarray,
    twist_list: np.ndarray,
    sweep_list: np.ndarray,
    rake_list: np.ndarray,
    airfoil_sections: np.ndarray,
    hub_radius_m: float,
    hub_geometry_key: str,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Add a spline root transition for solid construction when needed."""
    _, _, hub_thickness_in = HUB_GEOMETRY_TYPES[hub_geometry_key]
    hub_outer_radius = float(hub_radius_m)
    hub_thickness = float(hub_thickness_in) * M_PER_INCH

    if r_list[0] < hub_outer_radius:
        return (
            r_list,
            chord_list,
            twist_list,
            sweep_list,
            rake_list,
            airfoil_sections,
        )

    first_r = float(r_list[0])
    nominal_spacing = float(np.min(np.diff(r_list)))
    transition_intervals = max(
        2,
        int(np.ceil(first_r / nominal_spacing)),
    )
    transition_r = np.linspace(
        0.0,
        first_r,
        transition_intervals + 1,
    )[:-1]

    root_chord = 2.0 * hub_outer_radius
    root_ellipse = _ellipse_airfoil(
        aspect_ratio=hub_thickness / root_chord,
        n_points=airfoil_sections.shape[1],
        reference_airfoil=airfoil_sections[0],
    )
    root_centroid = compute_centroid(
        root_ellipse[:, 0] * root_chord,
        root_ellipse[:, 1] * root_chord,
    )
    root_sweep = float(root_centroid[0])
    root_rake = -float(root_centroid[1])

    first_interval = float(r_list[1] - r_list[0])
    transition_chords = CubicHermiteSpline(
        [0.0, first_r],
        [root_chord, float(chord_list[0])],
        [0.0, (float(chord_list[1]) - float(chord_list[0])) / first_interval],
    )(transition_r)
    if np.any(transition_chords <= 0.0):
        # A very small first measured chord followed by a much larger second
        # chord can give the endpoint Hermite derivative enough magnitude to
        # overshoot below zero inside the hidden hub transition. Preserve the
        # positive endpoints with a linear fallback in that exceptional case.
        transition_chords = np.interp(
            transition_r,
            [0.0, first_r],
            [root_chord, float(chord_list[0])],
        )
    transition_twists = CubicHermiteSpline(
        [0.0, first_r],
        [0.0, float(twist_list[0])],
        [0.0, (float(twist_list[1]) - float(twist_list[0])) / first_interval],
    )(transition_r)
    transition_sweeps = CubicHermiteSpline(
        [0.0, first_r],
        [root_sweep, float(sweep_list[0])],
        [0.0, (float(sweep_list[1]) - float(sweep_list[0])) / first_interval],
    )(transition_r)
    transition_rakes = CubicHermiteSpline(
        [0.0, first_r],
        [root_rake, float(rake_list[0])],
        [0.0, (float(rake_list[1]) - float(rake_list[0])) / first_interval],
    )(transition_r)
    transition_airfoils = CubicHermiteSpline(
        [0.0, first_r],
        np.stack((root_ellipse, airfoil_sections[0])),
        np.stack(
            (
                np.zeros_like(root_ellipse),
                (airfoil_sections[1] - airfoil_sections[0]) / first_interval,
            )
        ),
        axis=0,
    )(transition_r)

    transition_values = (
        transition_chords,
        transition_twists,
        transition_sweeps,
        transition_rakes,
        transition_airfoils,
    )
    if not all(np.all(np.isfinite(values)) for values in transition_values):
        raise ValueError(
            "The spline-generated blade root transition contains non-finite values."
        )
    if np.any(transition_chords <= 0.0):
        raise ValueError("The blade root transition contains non-positive chord.")

    return (
        np.concatenate((transition_r, r_list)),
        np.concatenate((transition_chords, chord_list)),
        np.concatenate((transition_twists, twist_list)),
        np.concatenate((transition_sweeps, sweep_list)),
        np.concatenate((transition_rakes, rake_list)),
        np.concatenate((transition_airfoils, airfoil_sections), axis=0),
    )


def _place_sections(
    r_list: np.ndarray,
    chord_list: np.ndarray,
    twist_list: np.ndarray,
    sweep_list: np.ndarray,
    rake_list: np.ndarray,
    airfoil_sections: np.ndarray,
    airfoil_points: int | None,
    chordwise_points: int | None,
    verbose: bool,
) -> list[np.ndarray]:
    """Scale, rotate, and place all blade-dictionary sections."""
    source_points = int(airfoil_sections.shape[1])
    closed_sections = (
        np.linalg.norm(airfoil_sections[:, 0, :] - airfoil_sections[:, -1, :], axis=1)
        <= 1e-12
    )
    effective_counts = np.where(closed_sections, source_points - 1, source_points)
    if chordwise_points is not None:
        if airfoil_points is not None:
            raise ValueError(
                "airfoil_points and chordwise_points are mutually exclusive."
            )
        if chordwise_points < 4:
            raise ValueError("chordwise_points must be >= 4.")
        n_profile_points = 2 * int(chordwise_points) - 2
    elif airfoil_points is None:
        n_profile_points = int(np.min(effective_counts))
    else:
        n_profile_points = int(airfoil_points)
    if n_profile_points < 8:
        raise ValueError("airfoil_points must be >= 8 for stable section geometry.")

    use_resample = n_profile_points != source_points or np.any(
        effective_counts != n_profile_points
    )
    sections_xyz: list[np.ndarray] = []
    reference_area: float | None = None

    for index, (
        r,
        chord,
        twist,
        sweep,
        rake,
        section,
    ) in enumerate(
        zip(
            r_list,
            chord_list,
            twist_list,
            sweep_list,
            rake_list,
            airfoil_sections,
        ),
        start=1,
    ):
        if chordwise_points is not None:
            section_interp = resample_airfoil_cosine(
                np.asarray(section, dtype=float), int(chordwise_points)
            )
        else:
            section_interp = _prepare_section_points(
                section_xy=np.asarray(section, dtype=float),
                n_profile_points=n_profile_points,
                use_resample=use_resample,
            )

        # Scale by chord, rotate by twist, then place the LE datum with APC
        # sweep/rake in the blade section plane.
        theta = np.radians(float(twist))
        cos_t = np.cos(theta)
        sin_t = np.sin(theta)

        x_local = section_interp[:, 0] * float(chord)
        z_local = section_interp[:, 1] * float(chord)

        x_body = cos_t * x_local + sin_t * z_local
        z_body = -sin_t * x_local + cos_t * z_local

        x = -float(sweep) + x_body
        z = float(rake) + z_body

        section_xyz = np.column_stack([x, np.full_like(x, float(r)), z])

        section_area = signed_area_2d(section_xyz[:, [0, 2]])
        if reference_area is None and abs(section_area) > 1e-18:
            reference_area = section_area
        elif reference_area is not None and reference_area * section_area < 0:
            section_xyz = np.vstack((section_xyz[:1], section_xyz[:0:-1]))

        if verbose:
            section_com = compute_centroid(section_xyz[:, 0], section_xyz[:, 2])
            print(
                f"[BladeGeometry] Section {index}/{len(r_list)}: "
                f"r={float(r):.6f} m, chord={float(chord):.6f} m, "
                f"twist={float(twist):.2f} deg, "
                f"sweep/rake=({float(sweep):.6f}, {float(rake):.6f}) m, "
                f"COM=({section_com[0]:.6f}, {section_com[1]:.6f}) m."
            )

        sections_xyz.append(section_xyz)

    return sections_xyz


def _interpolate_sections(
    sections_xyz: list[np.ndarray],
    span_interpolation_factor: int,
    span_sections: int | None = None,
) -> list[np.ndarray]:
    """Optionally interpolate placed sections along the span."""
    if span_interpolation_factor < 1:
        raise ValueError("span_interpolation_factor must be >= 1.")
    if span_sections is not None and span_sections < 2:
        raise ValueError("span_sections must be >= 2.")
    if span_sections is None and span_interpolation_factor == 1:
        return sections_xyz

    span_control = np.array(
        [section[:, 1].mean() for section in sections_xyz], dtype=float
    )
    if np.any(np.diff(span_control) <= 0):
        raise ValueError("Section span positions must be strictly increasing.")

    control_stack = np.stack(sections_xyz, axis=0)
    n_control = len(control_stack)
    n_interp = (
        int(span_sections)
        if span_sections is not None
        else (n_control - 1) * int(span_interpolation_factor) + 1
    )
    span_query = np.linspace(span_control[0], span_control[-1], n_interp)
    # Interpolate the placed loops without cubic overshoot. In particular,
    # cosine sampling puts very small panels at LE/TE; a natural cubic through
    # changing root profiles can invert their thickness between valid controls.
    lower = np.clip(
        np.searchsorted(span_control, span_query, side="right") - 1, 0, n_control - 2
    )
    fraction = (span_query - span_control[lower]) / (
        span_control[lower + 1] - span_control[lower]
    )
    interp_stack = (1.0 - fraction[:, None, None]) * control_stack[lower] + fraction[
        :, None, None
    ] * control_stack[lower + 1]

    return [interp_stack[index] for index in range(n_interp)]


def build_blade_section_mesh_numpy(
    blade_dict: dict[str, Any],
    airfoil_points: int | None = None,
    span_interpolation_factor: int = 1,
    verbose: bool = False,
    chordwise_points: int | None = None,
    span_sections: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build closed section grids, including a hidden root transition if needed."""
    (
        r_list,
        chord_list,
        twist_list,
        sweep_list,
        rake_list,
        airfoil_sections,
        _,
    ) = _validate_and_extract_blade_dict(blade_dict)

    airfoil_sections = _repair_legacy_root_winding(airfoil_sections)

    original_section_count = len(r_list)
    (
        r_list,
        chord_list,
        twist_list,
        sweep_list,
        rake_list,
        airfoil_sections,
    ) = _extend_sections_through_hub(
        r_list=r_list,
        chord_list=chord_list,
        twist_list=twist_list,
        sweep_list=sweep_list,
        rake_list=rake_list,
        airfoil_sections=airfoil_sections,
        hub_radius_m=float(blade_dict["hub_radius"]),
        hub_geometry_key=str(blade_dict["hub_geometry_key"]),
    )
    if verbose and len(r_list) > original_section_count:
        print(
            "[BladeGeometry] Added "
            f"{len(r_list) - original_section_count} spline root sections "
            "inside the hub."
        )

    sections_xyz = _place_sections(
        r_list=r_list,
        chord_list=chord_list,
        twist_list=twist_list,
        sweep_list=sweep_list,
        rake_list=rake_list,
        airfoil_sections=airfoil_sections,
        airfoil_points=airfoil_points,
        chordwise_points=chordwise_points,
        verbose=verbose,
    )
    sections_xyz = _interpolate_sections(
        sections_xyz=sections_xyz,
        span_interpolation_factor=span_interpolation_factor,
        span_sections=span_sections,
    )

    closed_sections = [_close_section(section) for section in sections_xyz]
    x_mesh = np.column_stack([section[:, 0] for section in closed_sections])
    y_mesh = np.column_stack([section[:, 1] for section in closed_sections])
    z_mesh = np.column_stack([section[:, 2] for section in closed_sections])

    return x_mesh, y_mesh, z_mesh


def _move_root_section_inside_hub(
    x_mesh: np.ndarray,
    y_mesh: np.ndarray,
    z_mesh: np.ndarray,
    hub_radius_m: float,
    hub_half_height_m: float,
    clearance_m: float = 5e-5,
    verbose: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keep the hidden root cap strictly inside the hub for stable booleans."""
    if x_mesh.shape[1] == 0:
        return x_mesh, y_mesh, z_mesh

    root_y = float(np.mean(y_mesh[:-1, 0]))
    target_radius = max(0.0, float(hub_radius_m) - float(clearance_m))
    if abs(root_y) >= target_radius:
        return x_mesh, y_mesh, z_mesh

    target_x_abs = np.sqrt(target_radius**2 - root_y**2)
    root_x = x_mesh[:-1, 0]
    current_x_min = float(np.min(root_x))
    current_x_max = float(np.max(root_x))
    current_x_center = 0.5 * (current_x_min + current_x_max)
    current_x_half_span = 0.5 * (current_x_max - current_x_min)

    x_scaled = x_mesh.copy()
    z_scaled = z_mesh.copy()

    if current_x_min < -target_x_abs or current_x_max > target_x_abs:
        if current_x_half_span > 0.0:
            x_scale = min(1.0, target_x_abs / current_x_half_span)
            x_scaled[:-1, 0] = (root_x - current_x_center) * x_scale
        else:
            x_scale = 1.0
            x_scaled[:-1, 0] = 0.0
        x_scaled[-1, 0] = x_scaled[0, 0]
        if verbose:
            print(
                "[BladeGeometry] Moved hidden root-section X into the hub "
                f"(scale={x_scale:.6f})."
            )

    root_z = z_mesh[:-1, 0]
    current_z_min = float(np.min(root_z))
    current_z_max = float(np.max(root_z))
    current_z_center = 0.5 * (current_z_min + current_z_max)
    current_z_half_span = 0.5 * (current_z_max - current_z_min)
    target_z_abs = max(0.0, float(hub_half_height_m) - float(clearance_m))
    if current_z_min < -target_z_abs or current_z_max > target_z_abs:
        if current_z_half_span > 0.0:
            z_scale = min(1.0, target_z_abs / current_z_half_span)
            z_scaled[:-1, 0] = (root_z - current_z_center) * z_scale
        else:
            z_scale = 1.0
            z_scaled[:-1, 0] = 0.0
        z_scaled[-1, 0] = z_scaled[0, 0]
        if verbose:
            print(
                "[BladeGeometry] Moved hidden root-section Z into the hub "
                f"(scale={z_scale:.6f})."
            )

    return x_scaled, y_mesh, z_scaled
