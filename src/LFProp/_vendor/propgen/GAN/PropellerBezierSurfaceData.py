from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np
import trimesh

from LFProp._vendor.propgen.GAN.coordinate_frames import (
    COORDINATE_FRAME,
    apc_to_lfprop,
    reflect_legacy_lfprop,
)
from LFProp._vendor.propgen.Utils.RadialSpacing import exponential_radial_spacing

# LFProp frame used by every 3-D GAN: X axial, Y radial, Z positive-rotation
# direction of motion.
FORMAT_VERSION = 3


def _vertex_adjacency(faces: np.ndarray, n_vertices: int) -> list[set[int]]:
    adjacency = [set() for _ in range(n_vertices)]
    for face in np.asarray(faces, dtype=np.int64):
        for first, second in (
            (face[0], face[1]),
            (face[1], face[2]),
            (face[2], face[0]),
        ):
            adjacency[int(first)].add(int(second))
            adjacency[int(second)].add(int(first))
    return adjacency


def _graph_distances(adjacency: list[set[int]], start: int) -> np.ndarray:
    distances = np.full(len(adjacency), -1, dtype=np.int64)
    distances[start] = 0
    queue: deque[int] = deque([start])
    while queue:
        vertex = queue.popleft()
        for neighbour in adjacency[vertex]:
            if distances[neighbour] < 0:
                distances[neighbour] = distances[vertex] + 1
                queue.append(neighbour)
    return distances


def _ordered_cycle(layer: np.ndarray, adjacency: list[set[int]]) -> np.ndarray:
    members = {int(value) for value in layer}
    neighbours = {
        vertex: sorted(adjacency[vertex].intersection(members)) for vertex in members
    }
    invalid = [vertex for vertex, values in neighbours.items() if len(values) != 2]
    if invalid:
        raise ValueError(
            f"Ring is not a simple cycle ({len(invalid)} invalid vertices)."
        )

    start = min(members)
    ordered = [start]
    previous = -1
    current = start
    while True:
        candidates = [value for value in neighbours[current] if value != previous]
        following = candidates[0]
        if following == start:
            break
        if following in ordered:
            raise ValueError("Ring cycle closes before visiting every vertex.")
        ordered.append(following)
        previous, current = current, following
    if len(ordered) != len(layer):
        raise ValueError("Ring cycle does not contain every layer vertex.")
    return np.asarray(ordered, dtype=np.int64)


def _resample_path(points: np.ndarray, n_points: int) -> np.ndarray:
    distance = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(distance)])
    if cumulative[-1] <= 1e-12:
        raise ValueError("Cannot resample a zero-length surface path.")
    target = np.linspace(0.0, cumulative[-1], n_points)
    return np.column_stack(
        [
            np.interp(target, cumulative, points[:, coordinate])
            for coordinate in range(3)
        ]
    )


def _split_ring(ring: np.ndarray, n_points: int) -> tuple[np.ndarray, np.ndarray]:
    before = np.roll(ring, 1, axis=0) - ring
    after = np.roll(ring, -1, axis=0) - ring
    denominator = np.linalg.norm(before, axis=1) * np.linalg.norm(after, axis=1)
    corner_cosine = np.sum(before * after, axis=1) / np.maximum(denominator, 1e-12)
    trailing = int(np.argmax(corner_cosine))
    leading = int(np.argmax(np.linalg.norm(ring - ring[trailing], axis=1)))

    def walk(direction: int) -> np.ndarray:
        indices = [leading]
        current = leading
        while current != trailing:
            current = (current + direction) % len(ring)
            indices.append(current)
            if len(indices) > len(ring):
                raise ValueError("Could not split the perimeter at its edges.")
        return ring[indices]

    first = walk(1)
    second = walk(-1)
    # Side labels are assigned by _consistent_split across the span.  Do not
    # infer them from fixed coordinate columns here: the common LFProp frame
    # places the section plane in XZ, while older datasets used XZ differently.
    return _resample_path(first, n_points), _resample_path(second, n_points)


def _consistent_split(
    first: np.ndarray,
    second: np.ndarray,
    previous: tuple[np.ndarray, np.ndarray] | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep upper/lower labels continuous between adjacent span rings.

    Ring traversal has no intrinsic upper/lower orientation. Around a root
    blend the local split can exchange the two paths; interpolating that
    mismatch creates an artificial trailing-edge spike.
    """
    if previous is None:
        return first, second
    previous_first, previous_second = previous
    direct = np.mean((first - previous_first) ** 2) + np.mean(
        (second - previous_second) ** 2
    )
    swapped = np.mean((second - previous_first) ** 2) + np.mean(
        (first - previous_second) ** 2
    )
    return (second, first) if swapped < direct else (first, second)


def _orient_split_lfprop(
    first: np.ndarray,
    second: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Assign deterministic upper/lower labels in the LFProp section frame.

    At zero azimuth, +Y is radial and a leading-to-trailing chord points -Z.
    ``cross(chord, radial)`` is therefore the positive thickness direction.
    Perimeter traversal is arbitrary, so this removes whole-blade label flips
    before the adjacent-ring continuity check is applied.
    """
    leading = 0.5 * (first[0] + second[0])
    trailing = 0.5 * (first[-1] + second[-1])
    chord = trailing - leading
    normal = np.cross(chord, np.array([0.0, 1.0, 0.0]))
    length = np.linalg.norm(normal)
    if length <= 1e-12:
        return first, second
    normal /= length
    first_side = np.mean((first - leading) @ normal)
    second_side = np.mean((second - leading) @ normal)
    return (first, second) if first_side >= second_side else (second, first)


def stl_blade_to_registered_surfaces(
    path: str | Path,
    *,
    n_sections: int = 32,
    n_points: int = 33,
) -> np.ndarray:
    """Convert one topologically structured blade STL to two normalized patches."""
    if n_sections < 4 or n_points < 4:
        raise ValueError("n_sections and n_points must both be at least four.")
    mesh = trimesh.load_mesh(path, process=True)
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError(f"{path} is not a triangle mesh.")
    if not mesh.is_watertight:
        raise ValueError(f"{path} is not watertight after vertex merging.")

    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    adjacency = _vertex_adjacency(mesh.faces, len(vertices))
    degrees = np.asarray([len(values) for values in adjacency])
    cap_centres = np.argsort(degrees)[-2:]
    if degrees[cap_centres[0]] < 16:
        raise ValueError(f"Could not identify cap centres in {path}.")
    root, tip = sorted(cap_centres, key=lambda index: np.linalg.norm(vertices[index]))
    distances = _graph_distances(adjacency, int(root))
    tip_distance = int(distances[tip])
    layers = [
        np.flatnonzero(distances == distance) for distance in range(1, tip_distance)
    ]
    if len(layers) < 4 or len({len(layer) for layer in layers}) != 1:
        raise ValueError(f"{path} does not contain a regular sequence of span rings.")

    radial = vertices[tip] - vertices[root]
    radius = float(np.linalg.norm(radial))
    if radius <= 1e-12:
        raise ValueError(f"{path} has coincident root and tip centres.")
    radial /= radius
    axial_seed = np.array([0.0, 1.0, 0.0])
    axial = axial_seed - np.dot(axial_seed, radial) * radial
    if np.linalg.norm(axial) <= 1e-8:
        axial_seed = np.array([1.0, 0.0, 0.0])
        axial = axial_seed - np.dot(axial_seed, radial) * radial
    axial /= np.linalg.norm(axial)
    motion = np.cross(axial, radial)
    motion /= np.linalg.norm(motion)
    transform = np.stack([axial, radial, motion], axis=1)
    canonical = ((vertices - vertices[root]) @ transform) / radius

    ring_surfaces = []
    span_locations = []
    previous_split: tuple[np.ndarray, np.ndarray] | None = None
    for layer in layers:
        ordered = _ordered_cycle(layer, adjacency)
        ring = canonical[ordered]
        upper, lower = _split_ring(ring, n_points)
        upper, lower = _orient_split_lfprop(upper, lower)
        upper, lower = _consistent_split(upper, lower, previous_split)
        previous_split = (upper, lower)
        ring_surfaces.append(np.stack([upper, lower]))
        span_locations.append(float(np.mean(ring[:, 1])))

    order = np.argsort(span_locations)
    span = np.asarray(span_locations)[order]
    surfaces = np.asarray(ring_surfaces)[order]  # span, side, chord, xyz
    _unique, indices = np.unique(np.round(span, 10), return_index=True)
    span = span[indices]
    surfaces = surfaces[indices]
    target_span = span[0] + exponential_radial_spacing(n_sections) * (
        span[-1] - span[0]
    )
    output = np.empty((2, n_sections, n_points, 3), dtype=np.float64)
    for side in range(2):
        for point in range(n_points):
            for coordinate in range(3):
                output[side, :, point, coordinate] = np.interp(
                    target_span, span, surfaces[:, side, point, coordinate]
                )
    output[..., 1] = exponential_radial_spacing(n_sections)[None, :, None]
    seam = 0.5 * (output[0, :, [0, -1]] + output[1, :, [0, -1]])
    output[0, :, [0, -1]] = seam
    output[1, :, [0, -1]] = seam
    return output.astype(np.float32)


def blade_dict_to_registered_surfaces(
    blade: dict,
    *,
    n_sections: int = 51,
    n_points: int = 100,
) -> np.ndarray:
    """Convert an APC dictionary to explicitly labelled LFProp surfaces.

    Dictionary contours carry the authoritative TE -> upper -> LE -> lower
    ordering.  Building from the shared camber/thickness conversion preserves
    those labels rather than attempting to rediscover sides from an arbitrary
    mesh perimeter traversal.
    """
    if n_sections < 4 or n_points < 4:
        raise ValueError("n_sections and n_points must both be at least four.")
    # Imported locally because CT cleanup tooling reads registered surfaces.
    from LFProp._vendor.propgen.GAN.PropellerCamberThicknessData import (
        blade_dict_to_camber_thickness,
    )

    record = blade_dict_to_camber_thickness(
        blade, n_sections=n_sections, n_points=n_points
    )
    return np.stack((record.upper, record.lower)).astype(np.float32)


def load_surface_dataset(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        result = {key: archive[key] for key in archive.files}
    surfaces = result.get("surfaces")
    if (
        surfaces is None
        or surfaces.ndim != 5
        or surfaces.shape[1] != 2
        or surfaces.shape[-1] != 3
    ):
        raise ValueError(
            "Surface dataset must have shape (samples, 2, sections, points, 3)."
        )
    if not np.isfinite(surfaces).all():
        raise ValueError("Surface dataset contains non-finite coordinates.")
    frame = str(result.get("coordinate_frame", ""))
    version = int(result.get("format_version", 1))
    if version == 2 and frame == COORDINATE_FRAME:
        surfaces = reflect_legacy_lfprop(surfaces)
        result["surfaces"] = surfaces
    elif frame != COORDINATE_FRAME:
        # Version 1 stored (motion, axial, -radial).
        if frame or version != 1:
            raise ValueError(f"Unsupported 3-D coordinate frame {frame!r}.")
        source_apc = surfaces[..., (0, 2, 1)].copy()
        source_apc[..., 1] *= -1.0
        surfaces = apc_to_lfprop(source_apc)
        result["surfaces"] = surfaces
    result["coordinate_frame"] = np.asarray(COORDINATE_FRAME)
    result["format_version"] = np.asarray(FORMAT_VERSION, dtype=np.int64)
    return result


def structured_surface_mesh(surfaces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    surfaces = np.asarray(surfaces, dtype=np.float64)
    if surfaces.ndim != 4 or surfaces.shape[0] != 2 or surfaces.shape[-1] != 3:
        raise ValueError("surfaces must have shape (2, sections, points, 3).")
    n_sections, n_points = surfaces.shape[1:3]
    vertices = surfaces.reshape(-1, 3)
    lower_offset = n_sections * n_points
    faces: list[tuple[int, int, int]] = []

    def index(side: int, section: int, point: int) -> int:
        return side * lower_offset + section * n_points + point

    for section in range(n_sections - 1):
        for point in range(n_points - 1):
            u00, u10 = index(0, section, point), index(0, section + 1, point)
            u01, u11 = index(0, section, point + 1), index(0, section + 1, point + 1)
            l00, l10 = index(1, section, point), index(1, section + 1, point)
            l01, l11 = index(1, section, point + 1), index(1, section + 1, point + 1)
            faces.extend(((u00, u01, u11), (u00, u11, u10)))
            faces.extend(((l00, l11, l01), (l00, l10, l11)))

    for section, reverse in ((0, False), (n_sections - 1, True)):
        for point in range(n_points - 1):
            u0, u1 = index(0, section, point), index(0, section, point + 1)
            l0, l1 = index(1, section, point), index(1, section, point + 1)
            if point == 0:
                pair = ((u0, l1, u1),)
            elif point == n_points - 2:
                pair = ((u0, l0, l1),)
            else:
                pair = ((u0, l1, u1), (u0, l0, l1))
            if reverse:
                faces.extend(tuple(reversed(face)) for face in pair)
            else:
                faces.extend(pair)
    return vertices, np.asarray(faces, dtype=np.int64)
