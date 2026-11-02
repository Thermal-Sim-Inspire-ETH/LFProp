"""PropGen mesh-to-blade conversion; CAD import/export is excluded."""

from __future__ import annotations

from typing import Any

import numpy as np
import trimesh

from .Utils.HubGeometry import DEFAULT_HUB_GEOMETRY_KEY


def _loop_at_coordinate(
    mesh: trimesh.Trimesh,
    axis_index: int,
    coordinate: float,
) -> np.ndarray:
    normal = np.zeros(3)
    normal[axis_index] = 1.0
    origin = np.zeros(3)
    origin[axis_index] = coordinate
    section = mesh.section(plane_origin=origin, plane_normal=normal)
    if section is None:
        raise ValueError(f"No closed blade contour at coordinate {coordinate:g} m.")
    loops = [np.asarray(loop) for loop in section.discrete if len(loop) >= 6]
    if not loops:
        raise ValueError(f"No usable blade contour at coordinate {coordinate:g} m.")

    def perimeter(loop: np.ndarray) -> float:
        return float(np.linalg.norm(np.diff(loop, axis=0), axis=1).sum())

    return max(loops, key=perimeter)


def _section_frame(
    contour: np.ndarray,
    previous: tuple[np.ndarray, np.ndarray, float, float] | None,
    airfoil_points: int,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    center = contour.mean(axis=0)
    _, vectors = np.linalg.eigh(np.cov((contour - center).T))
    principal = vectors[:, -1]

    candidates = []
    for axis in (principal, -principal):
        normal = np.array([-axis[1], axis[0]])
        chord_coordinate = contour @ axis
        low = float(chord_coordinate.min())
        chord = float(chord_coordinate.max() - low)
        normalized_x = (chord_coordinate - low) / chord
        leading = contour[normalized_x <= np.quantile(normalized_x, 0.04)].mean(axis=0)
        transverse = contour @ normal

        def thickness(location: float) -> float:
            mask = np.abs(normalized_x - location) <= 0.08
            return (
                float(np.ptp(transverse[mask])) if np.count_nonzero(mask) >= 2 else 0.0
            )

        twist = -float(np.degrees(np.arctan2(axis[1], axis[0])))
        while twist <= -90.0:
            twist += 180.0
        while twist > 90.0:
            twist -= 180.0
        candidates.append(
            (thickness(0.12) - thickness(0.88), axis, normal, leading, chord, twist)
        )

    if previous is None:
        _, axis, normal, leading, chord, twist = max(
            candidates, key=lambda item: item[0]
        )
    else:
        _, previous_leading, previous_chord, previous_twist = previous

        def continuity(item: tuple) -> float:
            _, _, _, leading, chord, twist = item
            angle = abs(((twist - previous_twist + 90.0) % 180.0) - 90.0)
            return (
                np.linalg.norm(leading - previous_leading) / max(previous_chord, 1e-12)
                + abs(chord - previous_chord) / max(previous_chord, 1e-12)
                + angle / 90.0
            )

        _, axis, normal, leading, chord, twist = min(candidates, key=continuity)

    relative = contour - leading
    normalized = np.column_stack((relative @ axis, relative @ normal)) / chord
    normalized[:, 0] -= normalized[:, 0].min()
    x_span = float(normalized[:, 0].max())
    normalized /= x_span
    chord *= x_span
    area = 0.5 * np.sum(
        normalized[:, 0] * np.roll(normalized[:, 1], -1)
        - np.roll(normalized[:, 0], -1) * normalized[:, 1]
    )
    if area < 0.0:
        normalized = normalized[::-1]
    trailing = int(np.argmax(normalized[:, 0]))
    profile = np.vstack((normalized[trailing:], normalized[: trailing + 1]))
    distance = np.concatenate(
        ([0.0], np.cumsum(np.linalg.norm(np.diff(profile, axis=0), axis=1)))
    )
    keep = np.concatenate(([True], np.diff(distance) > 1e-12))
    profile = profile[keep]
    distance = distance[keep]
    query = np.linspace(0.0, distance[-1], int(airfoil_points))
    airfoil = np.column_stack(
        [np.interp(query, distance, profile[:, dimension]) for dimension in range(2)]
    )
    airfoil[:, 0] = np.clip(airfoil[:, 0], 0.0, 1.0)
    airfoil[0, 0] = airfoil[-1, 0] = 1.0
    return airfoil, leading, chord, twist


def _choose_radial_axis(mesh: trimesh.Trimesh) -> tuple[int, int]:
    axis_index = int(np.argmax(np.ptp(mesh.bounds, axis=0)))
    low, high = mesh.bounds[:, axis_index]
    span = high - low
    probes = (low + 0.02 * span, high - 0.02 * span)
    perimeters = []
    for coordinate in probes:
        loop = _loop_at_coordinate(mesh, axis_index, float(coordinate))
        perimeters.append(float(np.linalg.norm(np.diff(loop, axis=0), axis=1).sum()))
    # Radius increases from the larger root section toward the smaller tip.
    sign = 1 if perimeters[0] >= perimeters[1] else -1
    return axis_index, sign


def mesh_to_blade_dict(
    mesh: trimesh.Trimesh,
    *,
    sections: int = 51,
    airfoil_points: int = 201,
    radial_axis: str = "auto",
    n_blades: int = 1,
    hub_radius_m: float | None = None,
    hub_geometry_key: str = DEFAULT_HUB_GEOMETRY_KEY,
) -> dict[str, Any]:
    """Recover the repository blade-dictionary representation from one blade."""
    if sections < 4:
        raise ValueError("sections must be at least 4.")
    if airfoil_points < 16:
        raise ValueError("airfoil_points must be at least 16.")
    axis_names = {
        "x": (0, 1),
        "-x": (0, -1),
        "y": (1, 1),
        "-y": (1, -1),
        "z": (2, 1),
        "-z": (2, -1),
    }
    if radial_axis == "auto":
        axis_index, sign = _choose_radial_axis(mesh)
    else:
        try:
            axis_index, sign = axis_names[radial_axis]
        except KeyError as exc:
            raise ValueError(
                "radial_axis must be auto, x, -x, y, -y, z, or -z."
            ) from exc

    coordinate_bounds = mesh.bounds[:, axis_index]
    radial_bounds = np.sort(sign * coordinate_bounds)
    if radial_bounds[0] < 0.0:
        radial_origin = float(radial_bounds[0])
        radial_bounds = radial_bounds - radial_origin
    else:
        radial_origin = 0.0
    span = float(radial_bounds[1] - radial_bounds[0])
    radii = np.linspace(radial_bounds[0], radial_bounds[1], sections)
    # Slice endpoint contours just inside the solid; keep interior stations uniform.
    radii[0] += 0.01 * span
    radii[-1] -= 0.01 * span

    plane_axes = [index for index in range(3) if index != axis_index]
    airfoils = []
    chords = []
    twists = []
    sweeps = []
    rakes = []
    previous = None
    for radius in radii:
        coordinate = sign * float(radius + radial_origin)
        loop = _loop_at_coordinate(mesh, axis_index, coordinate)
        contour = loop[:, plane_axes]
        airfoil, leading, chord, twist = _section_frame(
            contour,
            previous,
            airfoil_points,
        )
        previous = (airfoil, leading, chord, twist)
        airfoils.append(airfoil)
        chords.append(chord)
        twists.append(twist)
        sweeps.append(-float(leading[0]))
        rakes.append(float(leading[1]))

    # Endpoint contours are sampled just inside the solid; attach them to the
    # actual bounds so the reconstructed blade retains its full radial extent.
    radii[0], radii[-1] = radial_bounds
    twists_array = np.unwrap(np.radians(twists), period=np.pi) * 180.0 / np.pi
    if hub_radius_m is None:
        hub_radius_m = min(
            float(radial_bounds[1]) * 0.5,
            float(radial_bounds[0]) + max(1e-6 * span, 1e-9),
        )
    return {
        "r": radii,
        "chord": np.asarray(chords),
        "twist": twists_array,
        "sweep": np.asarray(sweeps),
        "rake": np.asarray(rakes),
        "n_blades": int(n_blades),
        "airfoils": np.asarray(airfoils),
        "hub_radius": float(hub_radius_m),
        "tip_radius": float(radial_bounds[1]),
        "hub_geometry_key": str(hub_geometry_key),
    }
