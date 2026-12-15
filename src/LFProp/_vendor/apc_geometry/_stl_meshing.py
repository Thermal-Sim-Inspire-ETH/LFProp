"""Triangulation and adaptive sampling of planar blade section loops.

Lengths are metres and areas square metres. Sampling removes points from the
input loops; it never moves measured sections or expands a thin tip.
"""

from __future__ import annotations

import numpy as np
from shapely import constrained_delaunay_triangles
from shapely.geometry import Polygon

DEFAULT_MIN_TRIANGLE_AREA_M2 = 1e-10  # 0.0001 mm²


def triangle_areas(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    triangles = points[faces]
    return 0.5 * np.linalg.norm(
        np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]),
        axis=1,
    )


def triangulate_loop(points: np.ndarray) -> np.ndarray:
    """Triangulate a simple planar polygon, preserving its boundary and winding."""
    normal = np.cross(points, np.roll(points, -1, axis=0)).sum(axis=0)
    coordinates = np.delete(points, int(np.argmax(np.abs(normal))), axis=1)
    polygon = Polygon(coordinates)
    if not polygon.is_valid or polygon.area == 0.0:
        raise ValueError("Blade section is self-intersecting or has zero area.")
    lookup = {tuple(point): index for index, point in enumerate(coordinates)}
    triangles = []
    for triangle in constrained_delaunay_triangles(polygon).geoms:
        indices = [lookup[tuple(p)] for p in np.asarray(triangle.exterior.coords)[:3]]
        a, b, c = points[indices]
        if np.dot(np.cross(b - a, c - a), normal) < 0:
            indices[1], indices[2] = indices[2], indices[1]
        triangles.append(indices)
    return np.asarray(triangles, dtype=np.int64)


def _strip_faces(
    first: np.ndarray,
    second: np.ndarray,
    first_ids: np.ndarray,
    second_ids: np.ndarray,
    first_parameter: np.ndarray,
    second_parameter: np.ndarray,
) -> list[tuple[int, int, int]]:
    """Zip unequal loops in their original perimeter order, choosing diagonals."""
    n, m = len(first), len(second)
    if n == 1:
        return [
            (int(first_ids[0]), int(second_ids[(j + 1) % m]), int(second_ids[j]))
            for j in range(m)
        ]
    if m == 1:
        return [
            (int(first_ids[i]), int(first_ids[(i + 1) % n]), int(second_ids[0]))
            for i in range(n)
        ]
    if n == m and np.array_equal(first_parameter, second_parameter):
        next_first = np.roll(first, -1, axis=0)
        next_second = np.roll(second, -1, axis=0)

        def double_area(a, b, c):
            return np.linalg.norm(np.cross(b - a, c - a), axis=1)

        use_first = np.minimum(
            double_area(first, next_first, next_second),
            double_area(first, next_second, second),
        ) >= np.minimum(
            double_area(first, next_first, second),
            double_area(next_first, next_second, second),
        )
        an, bn = np.roll(first_ids, -1), np.roll(second_ids, -1)
        triangles = np.empty((n, 2, 3), dtype=np.int64)
        triangles[:, 0] = np.column_stack(
            (first_ids, an, np.where(use_first, bn, second_ids))
        )
        triangles[:, 1] = np.column_stack(
            (np.where(use_first, first_ids, an), bn, second_ids)
        )
        return list(map(tuple, triangles.reshape(-1, 3)))
    if m == 2:
        # A zipper would fan almost an entire airfoil side into one endpoint
        # and can fold across a cambered nose. Triangulate each side in its
        # physical chord/span projection instead.
        leading = int(np.argmax(np.linalg.norm(first - first[0], axis=1)))
        chord = second[1] - second[0]
        chord = chord / np.linalg.norm(chord)
        faces = []
        for indices in (
            list(range(leading + 1)),
            list(range(leading, n)) + [0],
        ):
            top_order = [1, 0] if indices[0] == 0 else [0, 1]
            points = np.vstack((first[indices], second[top_order]))
            ids = np.concatenate((first_ids[indices], second_ids[top_order]))
            projection = np.column_stack((points @ chord, points[:, 1]))
            polygon = Polygon(projection)
            if not polygon.is_valid:
                raise ValueError("Cannot triangulate the thin tip without folding.")
            lookup = {tuple(p): int(i) for p, i in zip(projection, ids)}
            centered = projection - projection[0]
            following = np.roll(centered, -1, axis=0)
            winding = (
                centered[:, 0] * following[:, 1] - centered[:, 1] * following[:, 0]
            ).sum()
            for triangle in constrained_delaunay_triangles(polygon).geoms:
                coords = np.asarray(triangle.exterior.coords)[:3]
                tri_ids = [lookup[tuple(p)] for p in coords]
                first_edge, second_edge = coords[1] - coords[0], coords[2] - coords[0]
                turn = first_edge[0] * second_edge[1] - first_edge[1] * second_edge[0]
                if turn * winding < 0:
                    tri_ids[1], tri_ids[2] = tri_ids[2], tri_ids[1]
                faces.append(tuple(tri_ids))
        return faces
    faces = []
    i = j = 0
    while i < n or j < m:
        a, b = int(first_ids[i % n]), int(second_ids[j % m])
        u = first_parameter[(i + 1) % n] if i + 1 < n else 1.0
        v = second_parameter[(j + 1) % m] if j + 1 < m else 1.0
        if i < n and j < m and abs(u - v) < 1e-12:
            an, bn = int(first_ids[(i + 1) % n]), int(second_ids[(j + 1) % m])
            p, q, r, s = (
                first[i % n],
                first[(i + 1) % n],
                second[(j + 1) % m],
                second[j % m],
            )

            def area(x, y, z):
                return np.linalg.norm(np.cross(y - x, z - x))

            if min(area(p, q, r), area(p, r, s)) >= min(area(p, q, s), area(q, r, s)):
                faces.extend(((a, an, bn), (a, bn, b)))
            else:
                faces.extend(((a, an, b), (an, bn, b)))
            i += 1
            j += 1
        elif i < n and (j == m or u < v):
            faces.append((a, int(first_ids[(i + 1) % n]), b))
            i += 1
        else:
            faces.append((a, int(second_ids[(j + 1) % m]), b))
            j += 1
    return faces


def _distance_to_segment(
    points: np.ndarray, a: np.ndarray, b: np.ndarray
) -> np.ndarray:
    direction = b - a
    squared = np.dot(direction, direction)
    if squared == 0:
        return np.linalg.norm(points - a, axis=1)
    fraction = np.clip((points - a) @ direction / squared, 0.0, 1.0)
    return np.linalg.norm(points - a - fraction[:, None] * direction, axis=1)


def adaptive_loft(
    sections: list[np.ndarray],
    *,
    min_triangle_area_m2: float,
    max_deviation_m: float,
    cap_root: bool = True,
    cap_tip: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove local perimeter samples until every emitted triangle meets the floor.

    Every removed point stays within ``max_deviation_m`` of its replacement
    boundary segment. A terminal thin section can become an edge (or point)
    within the same tolerance. If the size and geometry constraints conflict,
    fail explicitly rather than export triangles below the requested floor.
    """
    if not np.isfinite(min_triangle_area_m2) or min_triangle_area_m2 < 0:
        raise ValueError("Minimum triangle area must be finite and non-negative.")
    if not np.isfinite(max_deviation_m) or max_deviation_m < 0:
        raise ValueError("Maximum section deviation must be finite and non-negative.")
    originals = [np.asarray(s, dtype=float) for s in sections]
    for index, section in enumerate(originals):
        polygon = Polygon(section[:, [0, 2]])
        if not polygon.is_valid or polygon.area == 0:
            raise ValueError(
                f"Blade section {index} at r={section[0, 1]:g} m is "
                "self-intersecting or has zero area."
            )
    retained = [list(range(len(s))) for s in originals]
    # Close a physically vanishing tip on its existing LE--TE segment. Unlike
    # a centroid fan, this needs no microscopic triangles across its thickness.
    tip = originals[-1]
    if min_triangle_area_m2 > 0 and cap_tip:
        cap = triangulate_loop(tip)
        if np.any(triangle_areas(tip, cap) < min_triangle_area_m2):
            leading = int(np.argmax(np.linalg.norm(tip - tip[0], axis=1)))
            if (
                np.max(_distance_to_segment(tip, tip[0], tip[leading]))
                <= max_deviation_m
            ):
                retained[-1] = [0, leading]
                if np.max(np.linalg.norm(tip - tip[0], axis=1)) <= max_deviation_m:
                    retained[-1] = [0]

    def assemble():
        loops = [s[idx] for s, idx in zip(originals, retained)]
        offsets = np.cumsum([0] + [len(s) for s in loops])
        ids = [np.arange(offsets[i], offsets[i + 1]) for i in range(len(loops))]
        parameters = [np.asarray(idx) / len(s) for s, idx in zip(originals, retained)]
        faces = []
        for i in range(len(loops) - 1):
            faces.extend(
                _strip_faces(
                    loops[i],
                    loops[i + 1],
                    ids[i],
                    ids[i + 1],
                    parameters[i],
                    parameters[i + 1],
                )
            )
        if cap_root:
            faces.extend(ids[0][triangulate_loop(loops[0])][:, ::-1])
        if cap_tip and len(loops[-1]) >= 3:
            faces.extend(ids[-1][triangulate_loop(loops[-1])])
        return np.vstack(loops), np.asarray(faces, dtype=np.int64), offsets

    # Each pass removes at least one sample or terminates. Work only on rings
    # incident to undersized triangles, leaving adequately sampled rings alone.
    while True:
        points, faces, offsets = assemble()
        bad = triangle_areas(points, faces) < min_triangle_area_m2
        if not np.any(bad):
            return points, faces
        implicated = np.unique(faces[bad])
        candidates = []
        for vertex in implicated:
            ring = int(np.searchsorted(offsets, vertex, side="right") - 1)
            index = int(vertex - offsets[ring])
            kept = retained[ring]
            if len(kept) <= 3 or index == 0:
                continue
            original = originals[ring]
            previous, following = kept[index - 1], kept[(index + 1) % len(kept)]
            source_indices = np.arange(
                previous,
                following + 1
                if following > previous
                else following + len(original) + 1,
            ) % len(original)
            error = float(
                np.max(
                    _distance_to_segment(
                        original[source_indices],
                        original[previous],
                        original[following],
                    )
                )
            )
            if error <= max_deviation_m:
                candidates.append((error, ring, index))
        if not candidates:
            smallest = float(triangle_areas(points, faces).min())
            raise ValueError(
                f"Cannot meet minimum triangle area {min_triangle_area_m2:g} m² "
                f"within section deviation {max_deviation_m:g} m "
                f"(smallest remaining triangle {smallest:g} m²). "
                "Reduce the area floor or increase max_section_deviation_m."
            )
        removed = False
        # Disjoint changes in a ring can be made together, avoiding quadratic
        # repeated reconstruction of the complete blade for a dense tip.
        blocked: dict[int, set[int]] = {}
        deletions: dict[int, list[int]] = {}
        for _, ring, index in sorted(candidates):
            count = len(retained[ring])
            blocked_ring = blocked.setdefault(ring, set())
            if index in blocked_ring or count - len(deletions.get(ring, [])) <= 3:
                continue
            proposed = retained[ring].copy()
            proposed.pop(index)
            if not Polygon(originals[ring][proposed][:, [0, 2]]).is_valid:
                continue
            deletions.setdefault(ring, []).append(index)
            blocked_ring.update(((index - 1) % count, index, (index + 1) % count))
            removed = True
        for ring, indices in deletions.items():
            for index in sorted(indices, reverse=True):
                retained[ring].pop(index)
        if not removed:
            raise ValueError(
                "Minimum triangle area requires an invalid section boundary."
            )


def remove_small_triangles(
    points: np.ndarray,
    faces: np.ndarray,
    *,
    min_triangle_area_m2: float,
    max_deviation_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Repair boolean slivers using local diagonal flips and short edge collapses.

    Flips are restricted to almost planar convex quadrilaterals. Collapses
    satisfy the manifold link condition, retain face orientations, and track a
    conservative accumulated displacement bound for every merged vertex.
    """
    points = np.asarray(points, dtype=float).copy()
    faces = np.asarray(faces, dtype=np.int64).copy()
    displacement = np.zeros(len(points))
    threshold = min_triangle_area_m2 * 1.001  # retain margin for binary STL rounding
    if threshold <= 0:
        return points, faces
    while True:
        areas = triangle_areas(points, faces)
        bad = np.flatnonzero(areas < threshold)
        if not len(bad):
            return points, faces
        changed = False
        for index in bad[np.argsort(areas[bad])]:
            triangle = faces[index]
            edges = [(int(triangle[i]), int(triangle[(i + 1) % 3])) for i in range(3)]
            # Prefer retriangulation: it preserves the vertices and can remove
            # long, skinny cut faces without moving a sharp hub boundary.
            for a, b in edges:
                incident = np.flatnonzero(
                    np.any(faces == a, axis=1) & np.any(faces == b, axis=1)
                )
                if len(incident) != 2:
                    continue
                other = int(incident[0] if incident[1] == index else incident[1])
                c = int(triangle[~np.isin(triangle, [a, b])][0])
                d = int(faces[other][~np.isin(faces[other], [a, b])][0])
                if c == d or np.any(
                    np.any(faces == c, axis=1) & np.any(faces == d, axis=1)
                ):
                    continue
                old = points[faces[[index, other]]]
                normals = np.cross(old[:, 1] - old[:, 0], old[:, 2] - old[:, 0])
                normals /= np.linalg.norm(normals, axis=1)[:, None]
                if np.dot(normals[0], normals[1]) < 0.9:
                    continue
                # Both triangulations are linear graphs over the same convex
                # quadrilateral. Their greatest separation is at the crossing
                # of the projected diagonals, not at a distant fourth vertex.
                projection_normal = normals.sum(axis=0)
                projection_normal /= np.linalg.norm(projection_normal)
                system = np.column_stack(
                    (points[b] - points[a], points[c] - points[d], projection_normal)
                )
                try:
                    t, u, separation = np.linalg.solve(system, points[c] - points[a])
                except np.linalg.LinAlgError:
                    continue
                if not (0 < t < 1 and 0 < u < 1) or abs(separation) > max_deviation_m:
                    continue
                proposed = np.array([[c, a, d], [c, d, b]])
                new = points[proposed]
                new_normals = np.cross(new[:, 1] - new[:, 0], new[:, 2] - new[:, 0])
                new_areas = np.linalg.norm(new_normals, axis=1) / 2
                old_areas = areas[[index, other]]
                old_deficit = np.maximum(threshold - old_areas, 0).sum()
                new_deficit = np.maximum(threshold - new_areas, 0).sum()
                if (
                    min(new_areas) <= min(old_areas) * (1 + 1e-8)
                    or new_deficit >= old_deficit * (1 - 1e-8)
                    or np.any(new_normals @ normals[0] <= 0)
                ):
                    continue
                faces[[index, other]] = proposed
                changed = True
                break
            if changed:
                break
            for a, b in sorted(
                edges,
                key=lambda edge: np.linalg.norm(points[edge[0]] - points[edge[1]]),
            ):
                length = float(np.linalg.norm(points[a] - points[b]))
                if length > 2 * max_deviation_m:
                    continue
                a_faces = np.flatnonzero(np.any(faces == a, axis=1))
                b_faces = np.flatnonzero(np.any(faces == b, axis=1))
                common = np.intersect1d(a_faces, b_faces)
                if len(common) != 2:
                    continue
                neighbors_a = set(faces[a_faces].ravel()) - {a, b}
                neighbors_b = set(faces[b_faces].ravel()) - {a, b}
                opposite = set(faces[common].ravel()) - {a, b}
                if neighbors_a & neighbors_b != opposite:
                    continue
                for keep, drop, affected, position in (
                    (a, b, b_faces, points[a]),
                    (b, a, a_faces, points[b]),
                    (a, b, np.union1d(a_faces, b_faces), (points[a] + points[b]) / 2),
                ):
                    bound = max(
                        displacement[keep]
                        + float(np.linalg.norm(position - points[keep])),
                        displacement[drop]
                        + float(np.linalg.norm(position - points[drop])),
                    )
                    if bound > max_deviation_m:
                        continue
                    surviving = np.setdiff1d(affected, common)
                    replacement = faces[surviving].copy()
                    replacement[replacement == drop] = keep
                    old_tri = points[faces[surviving]]
                    new_tri = points[replacement]
                    new_tri[replacement == keep] = position
                    old_normal = np.cross(
                        old_tri[:, 1] - old_tri[:, 0], old_tri[:, 2] - old_tri[:, 0]
                    )
                    new_normal = np.cross(
                        new_tri[:, 1] - new_tri[:, 0], new_tri[:, 2] - new_tri[:, 0]
                    )
                    new_area = np.linalg.norm(new_normal, axis=1) / 2
                    if np.any(np.einsum("ij,ij->i", old_normal, new_normal) <= 0):
                        continue
                    # Do not introduce new bad triangles or worsen an existing
                    # one. This ensures that repair makes monotone progress.
                    if np.any(new_area < np.minimum(areas[surviving], threshold)):
                        continue
                    faces[surviving] = replacement
                    faces = np.delete(faces, common, axis=0)
                    points[keep] = position
                    displacement[keep] = bound
                    changed = True
                    break
                if changed:
                    break
            if changed:
                break
        if not changed:
            for vertex in np.unique(faces[bad]):
                repair = _retriangulate_vertex_star(
                    points, faces, int(vertex), threshold, max_deviation_m
                )
                if repair is not None:
                    incident, proposed = repair
                    faces = np.vstack((np.delete(faces, incident, axis=0), proposed))
                    changed = True
                    break
        if not changed:
            raise ValueError(
                f"Boolean mesh still has {len(bad)} triangles below "
                f"{min_triangle_area_m2:g} m²; cannot remove them within "
                f"{max_deviation_m:g} m deviation. Increase max_section_deviation_m "
                "or reduce min_triangle_area_m2."
            )


def _retriangulate_vertex_star(
    points: np.ndarray,
    faces: np.ndarray,
    vertex: int,
    minimum: float,
    tolerance: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Remove a redundant vertex only when its complete local patch stays close."""
    from shapely.geometry import Point

    incident = np.flatnonzero(np.any(faces == vertex, axis=1))
    old_faces = faces[incident]
    successors = {}
    for face in old_faces:
        position = int(np.flatnonzero(face == vertex)[0])
        a, b = int(face[(position + 1) % 3]), int(face[(position + 2) % 3])
        if a in successors:
            return None
        successors[a] = b
    if len(successors) < 3:
        return None
    ring = [next(iter(successors))]
    while successors[ring[-1]] != ring[0]:
        following = successors[ring[-1]]
        if following in ring or following not in successors:
            return None
        ring.append(following)
    if len(ring) != len(successors):
        return None
    boundary = points[ring]
    normal = np.cross(boundary, np.roll(boundary, -1, axis=0)).sum(axis=0)
    dropped_axis = int(np.argmax(np.abs(normal)))
    planar = np.delete(points, dropped_axis, axis=1)
    polygon = Polygon(planar[ring])
    if not polygon.is_valid or not polygon.covers(Point(planar[vertex])):
        return None
    try:
        proposed = np.asarray(ring)[triangulate_loop(boundary)]
    except ValueError:
        return None
    if triangle_areas(points, proposed).min() < minimum:
        return None
    # New internal diagonals must not already exist outside the removed star.
    outside = np.ones(len(faces), dtype=bool)
    outside[incident] = False
    ring_edges = {
        tuple(sorted((ring[i], ring[(i + 1) % len(ring)]))) for i in range(len(ring))
    }
    for face in proposed:
        for a, b in zip(face, np.roll(face, -1)):
            if tuple(sorted((a, b))) not in ring_edges and np.any(
                outside & np.any(faces == a, axis=1) & np.any(faces == b, axis=1)
            ):
                return None
    # Both patches must be single-valued over the projection. Their height
    # difference is linear on every overlay polygon, so checking all overlay
    # corners bounds the entire patch, rather than just the removed vertex.
    old_polygons = [Polygon(planar[f]) for f in old_faces]
    new_polygons = [Polygon(planar[f]) for f in proposed]
    old_normals = np.cross(
        points[old_faces[:, 1]] - points[old_faces[:, 0]],
        points[old_faces[:, 2]] - points[old_faces[:, 0]],
    )
    new_normals = np.cross(
        points[proposed[:, 1]] - points[proposed[:, 0]],
        points[proposed[:, 2]] - points[proposed[:, 0]],
    )
    if np.any(old_normals[:, dropped_axis] * normal[dropped_axis] <= 0) or np.any(
        new_normals[:, dropped_axis] * normal[dropped_axis] <= 0
    ):
        return None
    try:
        old_height = [
            np.linalg.solve(
                np.column_stack((planar[f], np.ones(3))), points[f, dropped_axis]
            )
            for f in old_faces
        ]
        new_height = [
            np.linalg.solve(
                np.column_stack((planar[f], np.ones(3))), points[f, dropped_axis]
            )
            for f in proposed
        ]
    except np.linalg.LinAlgError:
        return None
    for i, old in enumerate(old_polygons):
        for j, new in enumerate(new_polygons):
            overlay = old.intersection(new)
            if overlay.area <= 0:
                continue
            corners = np.asarray(overlay.exterior.coords)
            values = np.column_stack((corners, np.ones(len(corners))))
            if np.max(np.abs(values @ (old_height[i] - new_height[j]))) > tolerance:
                return None
    return incident, proposed
