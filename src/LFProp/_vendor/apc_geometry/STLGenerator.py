"""Blade STL generation for APCParser dictionaries."""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from typing import Any, cast

import manifold3d
import numpy as np
import pymeshlab
import pyvista as pv
import trimesh
from scipy.spatial import Delaunay

from ._stl_meshing import (
    DEFAULT_MIN_TRIANGLE_AREA_M2,
    adaptive_loft,
    remove_small_triangles,
    triangle_areas,
    triangulate_loop,
)
from .bladeGeometry import (
    FINAL_EXPORT_ROTATION_X_DEG,
    M_PER_INCH,
    _move_root_section_inside_hub,
    _prepare_blade_output_dir,
    _resolve_hub_geometry,
    _validate_and_extract_blade_dict,
    blade_rotation_angles,
    build_blade_section_mesh_numpy,
)


def _fan_cap(section_points: np.ndarray, reverse: bool) -> pv.PolyData:
    """Create a constrained polygon cap, including for concave airfoils."""
    triangles = triangulate_loop(np.asarray(section_points, dtype=float))
    if reverse:
        triangles = triangles[:, ::-1]
    faces = np.column_stack((np.full(len(triangles), 3), triangles))
    return pv.PolyData(section_points, faces=faces.ravel())


def _build_cylindrical_hub(
    outer_radius_in: float,
    thickness_in: float,
    resolution: int = 192,
    target_edge_length_m: float | None = None,
) -> pv.PolyData:
    """Build a closed hub from near-uniform triangles centered at the origin."""
    radius = float(outer_radius_in) * M_PER_INCH
    height = float(thickness_in) * M_PER_INCH
    circumferential_segments = int(resolution)
    if circumferential_segments < 3:
        raise ValueError("Hub resolution must be at least 3.")

    if target_edge_length_m is not None:
        target_edge_length_m = float(target_edge_length_m)
        if not np.isfinite(target_edge_length_m) or target_edge_length_m <= 0.0:
            raise ValueError("Hub target edge length must be finite and positive.")
        circumferential_segments = max(
            circumferential_segments,
            int(math.ceil(2.0 * math.pi * radius / target_edge_length_m)),
        )

    # Use the actual polygon edge rather than its arc length when sizing the
    # axial and cap grids. This keeps all three hub surfaces on the same scale.
    theta_step = 2.0 * math.pi / circumferential_segments
    edge_length = 2.0 * radius * math.sin(0.5 * theta_step)
    axial_segments = max(1, int(math.ceil(height / edge_length)))
    z_min = -0.5 * height
    z_max = 0.5 * height

    points: list[tuple[float, float, float]] = []
    faces: list[int] = []

    def add_point(x: float, y: float, z: float) -> int:
        points.append((x, y, z))
        return len(points) - 1

    def add_triangle(i0: int, i1: int, i2: int) -> None:
        faces.extend((3, i0, i1, i2))

    # Split the cylindrical wall both around its circumference and through its
    # height. The old pv.Cylinder mesh used one full-height edge per triangle.
    side_rings: list[list[int]] = []
    for axial_index in range(axial_segments + 1):
        z_value = z_min + height * axial_index / axial_segments
        ring: list[int] = []
        for angle_index in range(circumferential_segments):
            theta = theta_step * angle_index
            ring.append(
                add_point(radius * math.cos(theta), radius * math.sin(theta), z_value)
            )
        side_rings.append(ring)

    for axial_index in range(axial_segments):
        lower_ring = side_rings[axial_index]
        upper_ring = side_rings[axial_index + 1]
        for angle_index in range(circumferential_segments):
            next_angle = (angle_index + 1) % circumferential_segments
            if (axial_index + angle_index) % 2 == 0:
                add_triangle(
                    lower_ring[angle_index],
                    lower_ring[next_angle],
                    upper_ring[next_angle],
                )
                add_triangle(
                    lower_ring[angle_index],
                    upper_ring[next_angle],
                    upper_ring[angle_index],
                )
            else:
                add_triangle(
                    lower_ring[angle_index],
                    lower_ring[next_angle],
                    upper_ring[angle_index],
                )
                add_triangle(
                    lower_ring[next_angle],
                    upper_ring[next_angle],
                    upper_ring[angle_index],
                )

    # Fill each cap with an equilateral-triangle lattice and an exact polygonal
    # rim. Delaunay triangulation of this convex point set preserves every rim
    # segment while avoiding the very long center-to-rim fan triangles.
    rim_xy = np.column_stack(
        (
            radius * np.cos(theta_step * np.arange(circumferential_segments)),
            radius * np.sin(theta_step * np.arange(circumferential_segments)),
        )
    )
    row_spacing = 0.5 * math.sqrt(3.0) * edge_length
    interior_xy: list[tuple[float, float]] = []
    row_limit = int(math.ceil(radius / row_spacing))
    column_limit = int(math.ceil(radius / edge_length)) + 1
    interior_limit = radius - 0.45 * edge_length
    for row_index in range(-row_limit, row_limit + 1):
        y_value = row_index * row_spacing
        x_offset = 0.5 * edge_length if row_index % 2 else 0.0
        for column_index in range(-column_limit, column_limit + 1):
            x_value = column_index * edge_length + x_offset
            if math.hypot(x_value, y_value) < interior_limit:
                interior_xy.append((x_value, y_value))

    cap_xy = np.vstack((rim_xy, np.asarray(interior_xy, dtype=float)))
    cap_triangles = Delaunay(cap_xy).simplices

    def add_cap(z_value: float, rim: Sequence[int], upward: bool) -> None:
        cap_indices = list(rim)
        for x_value, y_value in cap_xy[circumferential_segments:]:
            cap_indices.append(add_point(float(x_value), float(y_value), z_value))

        for triangle in cap_triangles:
            i0, i1, i2 = (cap_indices[int(index)] for index in triangle)
            triangle_xy = cap_xy[triangle]
            first_edge = triangle_xy[1] - triangle_xy[0]
            second_edge = triangle_xy[2] - triangle_xy[0]
            signed_area = (
                first_edge[0] * second_edge[1] - first_edge[1] * second_edge[0]
            )
            is_upward = signed_area > 0.0
            if is_upward != upward:
                i1, i2 = i2, i1
            add_triangle(i0, i1, i2)

    add_cap(z_max, side_rings[-1], upward=True)
    add_cap(z_min, side_rings[0], upward=False)

    return cast(pv.PolyData, pv.PolyData(np.asarray(points), np.asarray(faces)).clean())


def _representative_triangle_edge_length(surface: pv.PolyData) -> float:
    """Return the median nonzero triangle edge length of a surface."""
    triangle_surface = surface.triangulate(pass_verts=False, pass_lines=False)
    triangles = triangle_surface.faces.reshape(-1, 4)[:, 1:]
    triangle_points = np.asarray(triangle_surface.points)[triangles]
    edge_lengths = np.concatenate(
        (
            np.linalg.norm(triangle_points[:, 1] - triangle_points[:, 0], axis=1),
            np.linalg.norm(triangle_points[:, 2] - triangle_points[:, 1], axis=1),
            np.linalg.norm(triangle_points[:, 0] - triangle_points[:, 2], axis=1),
        )
    )
    valid_lengths = edge_lengths[np.isfinite(edge_lengths) & (edge_lengths > 0.0)]
    if valid_lengths.size == 0:
        raise ValueError("Cannot infer a hub edge length from an empty blade mesh.")
    return float(np.median(valid_lengths))


def _surface_for_export(
    surface: pv.PolyData,
    rotate_final_for_export: bool,
) -> pv.PolyData:
    """Apply the STL export orientation to a surface when requested."""
    if rotate_final_for_export:
        return cast(
            pv.PolyData,
            surface.rotate_x(FINAL_EXPORT_ROTATION_X_DEG, inplace=False),
        )
    return surface


def _save_surface_stl(
    surface: pv.PolyData,
    path: str,
    rotate_final_for_export: bool,
) -> None:
    """Save a surface as STL using the same orientation as combined exports."""
    _surface_for_export(surface, rotate_final_for_export).save(path)


def _validate_stl_surface(surface: pv.PolyData, minimum: float) -> None:
    vertices = np.asarray(surface.points, dtype=np.float32).astype(float)
    faces = surface.faces.reshape(-1, 4)[:, 1:]
    count = _self_intersecting_face_count(vertices, faces)
    if count:
        raise ValueError(f"STL surface has {count} self-intersecting faces.")
    if minimum <= 0:
        return
    areas = triangle_areas(vertices, faces)
    if np.any(areas < minimum):
        raise ValueError(
            f"STL precision or meshing produced {np.count_nonzero(areas < minimum)} "
            f"triangles below the requested minimum area {minimum:g} m²."
        )


def _self_intersecting_face_count(vertices: np.ndarray, faces: np.ndarray) -> int:
    """Check crossing faces; MeshLab does not cover every coplanar overlap."""
    checker = pymeshlab.MeshSet()
    checker.add_mesh(pymeshlab.Mesh(vertices, np.asarray(faces, dtype=np.int32)))
    checker.compute_selection_by_self_intersections_per_face()
    return checker.current_mesh().selected_face_number()


def _save_part_stls(
    output_dir: str,
    hub_surface: pv.PolyData,
    blade_surfaces: Sequence[pv.PolyData],
    rotate_final_for_export: bool,
    verbose: bool,
) -> dict[str, str]:
    """Save hub/blades as separate STL files and return their paths."""
    outputs: dict[str, str] = {}

    if verbose:
        print("[PyVistaBladeNew] Saving separate hub and blade STLs.")

    hub_path = os.path.join(output_dir, "hub.stl")
    _save_surface_stl(
        hub_surface,
        hub_path,
        rotate_final_for_export=rotate_final_for_export,
    )
    outputs["hub_stl"] = hub_path
    if verbose:
        print(f"[PyVistaBladeNew] Saved hub STL to {os.path.abspath(hub_path)}")

    for blade_index, blade_surface_part in enumerate(blade_surfaces, start=1):
        blade_path = os.path.join(output_dir, f"blade_{blade_index}.stl")
        _save_surface_stl(
            blade_surface_part,
            blade_path,
            rotate_final_for_export=rotate_final_for_export,
        )
        outputs[f"blade_{blade_index}_stl"] = blade_path
        if verbose:
            print(
                "[PyVistaBladeNew] Saved separate blade STL to "
                f"{os.path.abspath(blade_path)}"
            )

    return outputs


def _to_triangle_surface(mesh: pv.PolyData) -> pv.PolyData:
    """Return a cleaned triangle-only surface suitable for boolean operations."""
    surface = mesh.extract_surface(algorithm="dataset_surface")
    return cast(
        pv.PolyData,
        surface.triangulate(pass_verts=False, pass_lines=False).clean(),
    )


def _boolean_union_solids(
    solids: Sequence[pv.PolyData],
    verbose: bool = False,
    component_names: Sequence[str] | None = None,
    min_triangle_area_m2: float = 0.0,
    max_section_deviation_m: float | None = None,
) -> pv.PolyData:
    """Boolean-union multiple closed polydata solids into a single solid."""
    if not solids:
        raise ValueError("At least one solid is required for boolean union.")
    if component_names is not None and len(component_names) != len(solids):
        raise ValueError("component_names must match the number of solids.")

    manifold_inputs: list[trimesh.Trimesh] = []
    for index, solid in enumerate(solids):
        prepared = _to_triangle_surface(solid)
        triangle_faces = prepared.faces.reshape(-1, 4)[:, 1:]
        manifold_mesh = trimesh.Trimesh(
            vertices=np.asarray(prepared.points),
            faces=triangle_faces,
            process=False,
        )
        if not manifold_mesh.is_volume:
            label = component_names[index] if component_names else f"solid {index + 1}"
            raise ValueError(f"Boolean input {label} is not a closed, oriented volume.")
        manifold_inputs.append(manifold_mesh)

    try:
        union_result = trimesh.boolean.union(
            manifold_inputs,
            engine="manifold",
            check_volume=True,
        )
    except Exception as exc:  # pragma: no cover - backend-specific failure details
        raise RuntimeError("Manifold boolean union failed.") from exc

    if not isinstance(union_result, trimesh.Trimesh) or not union_result.is_volume:
        raise RuntimeError("Boolean union did not produce one closed, oriented volume.")

    if min_triangle_area_m2 > 0:
        solid = None
        deviation = (
            float(np.sqrt(min_triangle_area_m2))
            if max_section_deviation_m is None
            else max_section_deviation_m
        )
        last_error: ValueError | None = None
        for fraction in (0.0, 1e-5, 0.01, 0.03, 0.1, 0.3, 0.5):
            simplification_tolerance = deviation * fraction
            if fraction == 0:
                candidate_vertices = np.asarray(union_result.vertices)
                candidate_faces = np.asarray(union_result.faces)
            else:
                # Simplification is a fallback: even a very small tolerance
                # can fold nearly coincident surfaces in a physically thin tip.
                if solid is None:
                    solid = manifold3d.Manifold(
                        manifold3d.Mesh(
                            np.asarray(union_result.vertices, dtype=np.float32),
                            np.asarray(union_result.faces, dtype=np.uint32),
                        )
                    )
                simplified = solid.simplify(simplification_tolerance).to_mesh()
                candidate_vertices = np.asarray(
                    simplified.vert_properties[:, :3], dtype=float
                )
                candidate_faces = np.asarray(simplified.tri_verts)
            try:
                vertices, triangles = remove_small_triangles(
                    candidate_vertices,
                    candidate_faces,
                    min_triangle_area_m2=min_triangle_area_m2,
                    max_deviation_m=deviation - simplification_tolerance,
                )
                vertices = np.asarray(vertices, dtype=np.float32).astype(float)
                if _self_intersecting_face_count(vertices, triangles):
                    raise ValueError(
                        "Boolean sliver repair introduced self-intersections."
                    )
                break
            except ValueError as error:
                last_error = error
        else:
            assert last_error is not None
            raise last_error
        union_result = trimesh.Trimesh(
            vertices=vertices, faces=triangles, process=False
        )
        if not union_result.is_volume:
            raise RuntimeError("Removing boolean slivers broke the closed volume.")

    union_faces = np.column_stack(
        (
            np.full(len(union_result.faces), 3, dtype=np.int64),
            np.asarray(union_result.faces, dtype=np.int64),
        )
    )
    result = cast(
        pv.PolyData,
        pv.PolyData(np.asarray(union_result.vertices), union_faces.ravel()).clean(),
    )
    non_manifold_edges = result.extract_feature_edges(
        boundary_edges=False,
        non_manifold_edges=True,
        feature_edges=False,
        manifold_edges=False,
    ).n_cells
    if result.n_open_edges != 0 or non_manifold_edges != 0:
        raise RuntimeError(
            "Boolean union result is not watertight and manifold: "
            f"{result.n_open_edges} boundary edges, "
            f"{non_manifold_edges} non-manifold edges."
        )

    if verbose:
        print(
            "[PyVistaBladeNew] Manifold boolean union succeeded for "
            f"{len(manifold_inputs)} components with zero open edges."
        )
    return result


def _build_single_blade_surface(
    x_mesh: np.ndarray,
    y_mesh: np.ndarray,
    z_mesh: np.ndarray,
    cap_root: bool = True,
    cap_tip: bool = True,
    min_triangle_area_m2: float = 0.0,
    max_section_deviation_m: float | None = None,
) -> pv.PolyData:
    """Create a blade surface from section coordinate arrays."""
    sections = [
        np.column_stack((x_mesh[:-1, i], y_mesh[:-1, i], z_mesh[:-1, i]))
        for i in range(x_mesh.shape[1])
    ]
    points, triangles = adaptive_loft(
        sections,
        min_triangle_area_m2=min_triangle_area_m2 * 1.001,
        max_deviation_m=(
            float(np.sqrt(min_triangle_area_m2))
            if max_section_deviation_m is None
            else max_section_deviation_m
        ),
        cap_root=cap_root,
        cap_tip=cap_tip,
    )
    faces = np.column_stack((np.full(len(triangles), 3), triangles))
    surface = cast(pv.PolyData, pv.PolyData(points, faces.ravel()).clean())

    # APC airfoil families do not all use the same loop orientation. Normalize
    # the finished surface by its signed volume instead of applying a fixed
    # face flip, so every boolean input is outward-facing.
    triangle_indices = surface.faces.reshape(-1, 4)[:, 1:]
    triangle_points = np.asarray(surface.points)[triangle_indices]
    signed_volume = float(
        np.einsum(
            "ij,ij->i",
            triangle_points[:, 0],
            np.cross(triangle_points[:, 1], triangle_points[:, 2]),
        ).sum()
        / 6.0
    )
    if signed_volume < 0.0:
        surface = cast(pv.PolyData, surface.flip_faces(inplace=False).clean())
    return surface


def _build_blade_surface_from_sections(
    sections_xyz: Sequence[np.ndarray],
    cap_root: bool = True,
    cap_tip: bool = True,
) -> pv.PolyData:
    """Create a blade surface from ordered section point loops."""
    if not sections_xyz:
        raise ValueError("At least one section is required.")

    closed_sections = []
    for section in sections_xyz:
        points = np.asarray(section, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or points.shape[0] < 3:
            raise ValueError("Blade sections must have shape (n_points, 3).")
        if np.linalg.norm(points[0] - points[-1]) > 1e-9:
            points = np.vstack([points, points[0]])
        closed_sections.append(points)

    if len(closed_sections) == 1:
        return _fan_cap(closed_sections[0][:-1], reverse=False)

    return _build_single_blade_surface(
        np.column_stack([section[:, 0] for section in closed_sections]),
        np.column_stack([section[:, 1] for section in closed_sections]),
        np.column_stack([section[:, 2] for section in closed_sections]),
        cap_root=cap_root,
        cap_tip=cap_tip,
    )


def _build_blade_surfaces(
    blade_surface: pv.PolyData,
    n_blades: int,
) -> list[pv.PolyData]:
    """Mirror/copy the single blade surface around the hub axis."""
    blade_surfaces = [blade_surface]
    for angle_deg in blade_rotation_angles(n_blades)[1:]:
        blade_surfaces.append(blade_surface.rotate_z(angle_deg, inplace=False))
    return blade_surfaces


def _infer_edge_indices_from_sections(x_mesh: np.ndarray) -> tuple[int, int]:
    """Infer fixed leading- and trailing-edge indices from a blade section."""
    n_profile = x_mesh.shape[0] - 1
    if n_profile < 1:
        return 0, 0

    ref_section = 1 if x_mesh.shape[1] > 1 else 0
    section_x = x_mesh[:n_profile, ref_section]
    leading_idx = (int(np.argmin(section_x)) - 1) % n_profile
    trailing_idx = int(np.argmax(section_x)) % n_profile
    return leading_idx, trailing_idx


def _extract_edge_by_fixed_index(
    x_mesh: np.ndarray,
    y_mesh: np.ndarray,
    z_mesh: np.ndarray,
    edge_index: int,
) -> np.ndarray:
    """Extract a spanwise edge using one profile index across all sections."""
    n_profile = x_mesh.shape[0] - 1
    edge_index = int(edge_index) % max(1, n_profile)
    points = np.column_stack(
        [
            x_mesh[edge_index, :],
            y_mesh[edge_index, :],
            z_mesh[edge_index, :],
        ]
    )

    if x_mesh.shape[1] > 1 and n_profile > 1:
        root_points = np.column_stack(
            [
                x_mesh[:n_profile, 0],
                y_mesh[:n_profile, 0],
                z_mesh[:n_profile, 0],
            ]
        )
        root_index = int(np.argmin(np.linalg.norm(root_points - points[1], axis=1)))
        points[0] = root_points[root_index]

    return np.asarray(points, dtype=float)


def _rotate_points_z(points: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate points around the propeller Z axis."""
    points = np.asarray(points, dtype=float)
    theta = np.radians(float(angle_deg))
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)

    rotated = points.copy()
    rotated[:, 0] = cos_t * points[:, 0] - sin_t * points[:, 1]
    rotated[:, 1] = sin_t * points[:, 0] + cos_t * points[:, 1]
    return rotated


def _points_to_polydata_with_lines(
    points: np.ndarray,
    close_loop: bool = False,
) -> pv.PolyData:
    """Convert ordered points to PolyData line segments."""
    points = np.asarray(points, dtype=float)
    n_points = points.shape[0]
    if n_points < 2:
        return pv.PolyData(points)

    n_lines = n_points if close_loop else n_points - 1
    lines = np.zeros((n_lines, 3), dtype=np.int64)
    lines[:, 0] = 2
    lines[: n_points - 1, 1] = np.arange(n_points - 1)
    lines[: n_points - 1, 2] = np.arange(1, n_points)

    if close_loop:
        lines[-1, 1] = n_points - 1
        lines[-1, 2] = 0

    return pv.PolyData(points, lines=lines.ravel())


def _order_points_nearest_neighbor(points_xyz: np.ndarray) -> np.ndarray:
    """Order a point cloud into a nearest-neighbor polyline."""
    points_xyz = np.asarray(points_xyz, dtype=float)
    if points_xyz.shape[0] <= 2:
        return points_xyz

    remaining = np.arange(points_xyz.shape[0])
    ordered_indices = [int(remaining[0])]
    remaining = remaining[1:]

    while remaining.size > 0:
        current = points_xyz[ordered_indices[-1]]
        distances = np.linalg.norm(points_xyz[remaining] - current, axis=1)
        next_position = int(np.argmin(distances))
        ordered_indices.append(int(remaining[next_position]))
        remaining = np.delete(remaining, next_position)

    return points_xyz[np.asarray(ordered_indices, dtype=int)]


def _extract_points_at_hub_radius(
    points_xyz: np.ndarray,
    hub_radius_m: float,
    radius_tolerance: float,
) -> np.ndarray:
    """Extract points whose XY radius matches the cylindrical hub radius."""
    points_xyz = np.asarray(points_xyz, dtype=float)
    if points_xyz.shape[0] == 0:
        return np.empty((0, 3), dtype=float)

    radii = np.sqrt(points_xyz[:, 0] ** 2 + points_xyz[:, 1] ** 2)
    mask = np.isclose(
        radii,
        float(hub_radius_m),
        atol=float(radius_tolerance),
        rtol=0.0,
    )
    return np.asarray(points_xyz[mask], dtype=float)


def _save_feature_obj(
    feature_meshes: Sequence[pv.PolyData],
    path: str,
    rotate_final_for_export: bool,
) -> None:
    """Merge and save feature geometry in the same orientation as the STLs."""
    merged = cast(pv.PolyData, pv.merge(feature_meshes))
    _surface_for_export(merged, rotate_final_for_export).save(path)


def _generate_feature_edges(
    x_mesh: np.ndarray,
    y_mesh: np.ndarray,
    z_mesh: np.ndarray,
    feature_surface: pv.PolyData,
    n_blades: int,
    tip_feature_span_start: float,
    outer_radius_in: float,
    thickness_in: float,
    output_dir: str,
    rotate_final_for_export: bool,
    verbose: bool = False,
) -> dict[str, str]:
    """Extract and export tip, leading-edge, trailing-edge, and hub features."""
    outputs: dict[str, str] = {}
    leading_edge_feature_meshes: list[pv.PolyData] = []
    trailing_edge_feature_meshes: list[pv.PolyData] = []
    tip_feature_meshes: list[pv.PolyData] = []
    hub_feature_meshes: list[pv.PolyData] = []
    leading_idx, trailing_idx = _infer_edge_indices_from_sections(x_mesh)
    n_profile = x_mesh.shape[0] - 1

    leading_lines = [
        _extract_edge_by_fixed_index(
            x_mesh,
            y_mesh,
            z_mesh,
            edge_index=(leading_idx + offset) % n_profile,
        )
        for offset in (-4, -3, -2, -1, 0, 1, 2)
    ]
    trailing_line = _extract_edge_by_fixed_index(
        x_mesh,
        y_mesh,
        z_mesh,
        edge_index=trailing_idx,
    )

    span_positions = np.mean(y_mesh[:-1, :], axis=0)
    if span_positions[-1] >= span_positions[0]:
        tip_mask = span_positions >= float(tip_feature_span_start)
    else:
        tip_mask = span_positions <= float(tip_feature_span_start)

    tip_section_indices = np.where(tip_mask)[0]
    if tip_section_indices.size == 0:
        tip_section_indices = np.array([x_mesh.shape[1] - 1], dtype=int)

    tip_side_section_idx = max(0, x_mesh.shape[1] - 2)
    tip_section_indices = np.unique(
        np.concatenate(
            [np.array([tip_side_section_idx], dtype=int), tip_section_indices]
        )
    )
    tip_sections = [
        np.column_stack(
            [
                x_mesh[:-1, section_idx],
                y_mesh[:-1, section_idx],
                z_mesh[:-1, section_idx],
            ]
        )
        for section_idx in tip_section_indices
    ]

    tip_connectors: list[np.ndarray] = []
    if x_mesh.shape[1] >= 2:
        second_last_col = x_mesh.shape[1] - 2
        tip_col = x_mesh.shape[1] - 1
        for point_idx in range(n_profile):
            tip_connectors.append(
                np.array(
                    [
                        [
                            x_mesh[point_idx, second_last_col],
                            y_mesh[point_idx, second_last_col],
                            z_mesh[point_idx, second_last_col],
                        ],
                        [
                            x_mesh[point_idx, tip_col],
                            y_mesh[point_idx, tip_col],
                            z_mesh[point_idx, tip_col],
                        ],
                    ],
                    dtype=float,
                )
            )

    tip_end_section = np.column_stack(
        [x_mesh[:-1, -1], y_mesh[:-1, -1], z_mesh[:-1, -1]]
    )

    if verbose:
        print(
            "[PyVistaBladeNew] Extracting feature geometry for "
            f"{n_blades} blades and {tip_section_indices.size} tip sections."
        )

    for blade_index in range(int(n_blades)):
        angle_deg = 360.0 * blade_index / float(n_blades)

        for leading_line in leading_lines:
            leading_edge_feature_meshes.append(
                _points_to_polydata_with_lines(
                    _rotate_points_z(leading_line, angle_deg)
                )
            )
        trailing_edge_feature_meshes.append(
            _points_to_polydata_with_lines(_rotate_points_z(trailing_line, angle_deg))
        )

        for tip_section in tip_sections:
            tip_feature_meshes.append(
                _points_to_polydata_with_lines(
                    _rotate_points_z(tip_section, angle_deg),
                    close_loop=True,
                )
            )
        for connector in tip_connectors:
            tip_feature_meshes.append(
                _points_to_polydata_with_lines(_rotate_points_z(connector, angle_deg))
            )
        tip_feature_meshes.append(
            _fan_cap(
                _rotate_points_z(tip_end_section, angle_deg),
                reverse=False,
            )
        )

    hub_radius_m = float(outer_radius_in) * M_PER_INCH
    hub_half_height_m = 0.5 * float(thickness_in) * M_PER_INCH
    hub_radius_points = _extract_points_at_hub_radius(
        np.asarray(feature_surface.points, dtype=float),
        hub_radius_m=hub_radius_m,
        radius_tolerance=1e-5,
    )

    if hub_radius_points.shape[0] > 0:
        z_values = hub_radius_points[:, 2]
        top_mask = np.isclose(
            z_values,
            hub_half_height_m,
            atol=1e-5,
            rtol=0.0,
        )
        bottom_mask = np.isclose(
            z_values,
            -hub_half_height_m,
            atol=1e-5,
            rtol=0.0,
        )
        top_circle = hub_radius_points[top_mask]
        bottom_circle = hub_radius_points[bottom_mask]
        side_points = hub_radius_points[~(top_mask | bottom_mask)]
    else:
        top_circle = np.empty((0, 3), dtype=float)
        bottom_circle = np.empty((0, 3), dtype=float)
        side_points = np.empty((0, 3), dtype=float)

    for circle in (top_circle, bottom_circle):
        if circle.shape[0] > 1:
            hub_feature_meshes.append(
                _points_to_polydata_with_lines(
                    _order_points_nearest_neighbor(circle),
                    close_loop=True,
                )
            )

    for side_mask in (side_points[:, 1] >= 0.0, side_points[:, 1] < 0.0):
        side_line = side_points[side_mask]
        if side_line.shape[0] > 1:
            hub_feature_meshes.append(
                _points_to_polydata_with_lines(
                    _order_points_nearest_neighbor(side_line)
                )
            )

    feature_groups = (
        ("le", leading_edge_feature_meshes),
        ("te", trailing_edge_feature_meshes),
        ("tip", tip_feature_meshes),
        ("hub", hub_feature_meshes),
    )
    for feature_name, feature_meshes in feature_groups:
        if not feature_meshes:
            continue

        feature_path = os.path.join(output_dir, f"features_{feature_name}.obj")
        _save_feature_obj(
            feature_meshes,
            feature_path,
            rotate_final_for_export=rotate_final_for_export,
        )
        outputs[f"features_{feature_name}_obj"] = feature_path
        if verbose:
            print(
                f"[PyVistaBladeNew] Saved {feature_name}-feature OBJ to "
                f"{os.path.abspath(feature_path)}"
            )

    return outputs


def generate_blade_stl_pyvista(
    blade_dict: dict[str, Any],
    propeller_name: str,
    output_dir: str,
    airfoil_points: int | None = None,
    hub_resolution: int = 192,
    span_interpolation_factor: int = 1,
    boolean_union_parts: bool = True,
    rotate_final_for_export: bool = True,
    verbose: bool = False,
    chordwise_points: int | None = None,
    span_sections: int | None = None,
    min_triangle_area_m2: float = DEFAULT_MIN_TRIANGLE_AREA_M2,
    max_section_deviation_m: float | None = None,
) -> tuple[str, np.ndarray, np.ndarray, np.ndarray, dict[str, str]]:
    """Generate an STL from an APCParser blade dict.

    Always exports the hub, each blade, and feature OBJ files to a
    propeller-specific directory. When boolean_union_parts=True, also exports a
    fused STL and returns its path.

    The default area floor is 0.0001 mm². Perimeter samples are removed locally
    within max_section_deviation_m (default sqrt(area floor), or 0.01 mm).
    A vanishing tip can close on an edge or point within that tolerance.
    The returned coordinate grids retain the full sampling for feature export;
    adaptive sampling applies to the actual STL surface. An infeasible area
    floor raises ValueError instead of silently writing undersized triangles.
    """
    if not np.isfinite(min_triangle_area_m2) or min_triangle_area_m2 < 0:
        raise ValueError("Minimum triangle area must be finite and non-negative.")
    if max_section_deviation_m is not None and (
        not np.isfinite(max_section_deviation_m) or max_section_deviation_m < 0
    ):
        raise ValueError("Maximum section deviation must be finite and non-negative.")
    blade_output_dir = _prepare_blade_output_dir(
        output_dir,
        propeller_name,
        stale_patterns=(
            "hub.stl",
            "fused.stl",
            f"{propeller_name}.stl",
            "blade_*.stl",
            "features_other.obj",
            "features_le.obj",
            "features_te.obj",
            "features_tip.obj",
            "features_hub.obj",
        ),
    )
    outer_radius, thickness, hub_geometry_key = _resolve_hub_geometry(blade_dict)
    if verbose:
        print(
            "[PyVistaBladeNew] Using hub geometry "
            f"{hub_geometry_key}: radius={outer_radius:.6f} in, "
            f"thickness={thickness:.6f} in."
        )

    *_, n_blades = _validate_and_extract_blade_dict(blade_dict)

    x_mesh, y_mesh, z_mesh = build_blade_section_mesh_numpy(
        blade_dict=blade_dict,
        airfoil_points=airfoil_points,
        chordwise_points=chordwise_points,
        span_interpolation_factor=span_interpolation_factor,
        span_sections=span_sections,
        verbose=verbose,
    )

    if verbose:
        print("[PyVistaBladeNew] Creating closed blade surface.")

    hub_radius_m = float(outer_radius) * M_PER_INCH
    hub_half_height_m = 0.5 * float(thickness) * M_PER_INCH
    x_mesh, y_mesh, z_mesh = _move_root_section_inside_hub(
        x_mesh=x_mesh,
        y_mesh=y_mesh,
        z_mesh=z_mesh,
        hub_radius_m=hub_radius_m,
        hub_half_height_m=hub_half_height_m,
        verbose=verbose,
    )

    blade_surface = _build_single_blade_surface(
        x_mesh,
        y_mesh,
        z_mesh,
        min_triangle_area_m2=min_triangle_area_m2,
        max_section_deviation_m=max_section_deviation_m,
    )
    blade_surfaces = _build_blade_surfaces(blade_surface, n_blades=n_blades)
    blade_edge_length = _representative_triangle_edge_length(blade_surface)
    hub_surface = _build_cylindrical_hub(
        outer_radius_in=float(outer_radius),
        thickness_in=float(thickness),
        resolution=int(hub_resolution),
        target_edge_length_m=blade_edge_length,
    )
    if verbose:
        print(
            "[PyVistaBladeNew] Hub triangles target the blade median edge "
            f"length ({blade_edge_length:.6g} m)."
        )
    for component in (hub_surface, *blade_surfaces):
        _validate_stl_surface(
            _surface_for_export(component, rotate_final_for_export),
            min_triangle_area_m2,
        )
    extra_outputs = _save_part_stls(
        output_dir=blade_output_dir,
        hub_surface=hub_surface,
        blade_surfaces=blade_surfaces,
        rotate_final_for_export=rotate_final_for_export,
        verbose=verbose,
    )

    if boolean_union_parts:
        if verbose:
            print(
                "[PyVistaBladeNew] Manifold boolean union components: "
                "hub and all blade surfaces."
            )

        components = [hub_surface, *blade_surfaces]
        component_names = [
            "hub",
            *[f"blade {index}" for index in range(1, len(blade_surfaces) + 1)],
        ]
        final_surface = _boolean_union_solids(
            components,
            verbose=verbose,
            component_names=component_names,
            min_triangle_area_m2=min_triangle_area_m2,
            max_section_deviation_m=max_section_deviation_m,
        )
        _validate_stl_surface(
            _surface_for_export(final_surface, rotate_final_for_export),
            min_triangle_area_m2,
        )
        stl_path = os.path.join(blade_output_dir, f"{propeller_name}.stl")
        if verbose:
            print(f"[PyVistaBladeNew] Saving fused STL to {os.path.abspath(stl_path)}")
        _save_surface_stl(
            final_surface,
            stl_path,
            rotate_final_for_export=rotate_final_for_export,
        )
        extra_outputs["fused_stl"] = stl_path
        feature_surface = final_surface
    else:
        stl_path = ""
        feature_surface = cast(
            pv.PolyData,
            pv.merge([hub_surface, *blade_surfaces])
            .extract_surface(algorithm="dataset_surface")
            .triangulate()
            .clean(),
        )

    feature_outputs = _generate_feature_edges(
        x_mesh=x_mesh,
        y_mesh=y_mesh,
        z_mesh=z_mesh,
        feature_surface=feature_surface,
        n_blades=n_blades,
        tip_feature_span_start=float(np.asarray(blade_dict["r"], dtype=float)[-2]),
        outer_radius_in=float(outer_radius),
        thickness_in=float(thickness),
        output_dir=blade_output_dir,
        rotate_final_for_export=rotate_final_for_export,
        verbose=verbose,
    )
    extra_outputs.update(feature_outputs)

    return stl_path, x_mesh, y_mesh, z_mesh, extra_outputs
