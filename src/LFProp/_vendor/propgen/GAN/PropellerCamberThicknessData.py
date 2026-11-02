from __future__ import annotations

import pickle
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from LFProp._vendor.propgen.GAN.airfoil_geometry import (
    cosine_spacing,
    ordered_airfoil_to_camber_thickness,
)
from LFProp._vendor.propgen.GAN.coordinate_frames import (
    COORDINATE_FRAME,
    apc_to_lfprop,
    reflect_legacy_lfprop,
)
from LFProp._vendor.propgen.Utils.RadialSpacing import exponential_radial_spacing

FORMAT_VERSION = 4


def tip_clustered_spacing(
    n_points: int,
    *,
    concentration: float = 2.5,
    dtype: np.dtype = np.float64,
) -> np.ndarray:
    """Backward-compatible name for the default exponential span grid."""
    return exponential_radial_spacing(
        n_points, concentration=concentration, dtype=dtype
    )


@dataclass(frozen=True)
class PropellerCamberThickness:
    """Radius-normalized camber surface and section-normal half-thickness.

    ``camber`` and ``surface_normal`` have shape ``(sections, points, 3)``;
    ``half_thickness`` has shape ``(sections, points)``.  All coordinates and
    thicknesses are divided by the propeller radius. ``surface_normal`` is the
    historical field name for the stable section thickness direction: the
    chord-normal direction in each constant-radius section plane.
    """

    camber: np.ndarray
    half_thickness: np.ndarray
    surface_normal: np.ndarray
    radial_grid: np.ndarray
    chordwise_grid: np.ndarray
    source_radius_m: float
    max_offset_curvature_ratio: float

    @property
    def upper(self) -> np.ndarray:
        return self.camber + self.half_thickness[..., None] * self.surface_normal

    @property
    def lower(self) -> np.ndarray:
        return self.camber - self.half_thickness[..., None] * self.surface_normal


def _validate_blade_dict(blade: dict[str, Any]) -> None:
    required = {
        "r",
        "chord",
        "twist",
        "sweep",
        "rake",
        "airfoils",
        "tip_radius",
    }
    missing = sorted(required.difference(blade))
    if missing:
        raise KeyError(f"Blade dictionary is missing keys: {missing}.")

    r = np.asarray(blade["r"], dtype=float)
    if r.ndim != 1 or len(r) < 2 or np.any(np.diff(r) <= 0.0):
        raise ValueError('blade["r"] must be a strictly increasing 1D array.')
    if not np.isfinite(r).all():
        raise ValueError('blade["r"] contains non-finite values.')

    for key in ("chord", "twist", "sweep", "rake"):
        values = np.asarray(blade[key], dtype=float)
        if values.shape != r.shape or not np.isfinite(values).all():
            raise ValueError(f'blade["{key}"] must be finite and match blade["r"].')

    airfoils = np.asarray(blade["airfoils"], dtype=float)
    if airfoils.ndim != 3 or airfoils.shape[0] != len(r) or airfoils.shape[2] != 2:
        raise ValueError('blade["airfoils"] must have shape (n_sections, n_points, 2).')
    radius = float(blade["tip_radius"])
    if not np.isfinite(radius) or radius <= 0.0:
        raise ValueError('blade["tip_radius"] must be positive and finite.')


def _interp_span(
    values: np.ndarray, source_r: np.ndarray, target_r: np.ndarray
) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    flat = values.reshape(len(source_r), -1)
    result = np.empty((len(target_r), flat.shape[1]), dtype=float)
    for column in range(flat.shape[1]):
        result[:, column] = np.interp(target_r, source_r, flat[:, column])
    return result.reshape((len(target_r),) + values.shape[1:])


def surface_normals(camber: np.ndarray) -> np.ndarray:
    """Compute consistently oriented normals of a structured camber surface."""
    camber = np.asarray(camber, dtype=float)
    if camber.ndim != 3 or camber.shape[2] != 3:
        raise ValueError("camber must have shape (sections, points, 3).")
    if camber.shape[0] < 2 or camber.shape[1] < 3:
        raise ValueError("camber needs at least 2 sections and 3 chordwise points.")

    span_tangent = np.gradient(camber, axis=0, edge_order=1)
    chord_tangent = np.gradient(camber, axis=1, edge_order=2)
    normals = np.cross(chord_tangent, span_tangent)
    lengths = np.linalg.norm(normals, axis=2, keepdims=True)
    if np.any(lengths <= 1e-12):
        raise ValueError("Camber surface contains a degenerate tangent frame.")
    normals /= lengths

    # APC's positive airfoil ordinate maps to the generally positive axial
    # normal.  A global sign choice prevents arbitrary normal flips.
    if float(np.mean(normals[..., 0])) < 0.0:
        normals *= -1.0
    return normals


def section_thickness_directions(camber: np.ndarray) -> np.ndarray:
    """Return a stable chord-normal thickness direction for every section."""
    camber = np.asarray(camber, dtype=float)
    if camber.ndim != 3 or camber.shape[2] != 3:
        raise ValueError("camber must have shape (sections, points, 3).")
    if camber.shape[1] < 2:
        raise ValueError("camber needs at least two chordwise points.")

    leading_xz = camber[:, 0][:, [0, 2]]
    trailing_xz = camber[:, -1][:, [0, 2]]
    chord_xz = trailing_xz - leading_xz
    chord_lengths = np.linalg.norm(chord_xz, axis=1)
    if np.any(chord_lengths <= 1e-12):
        raise ValueError("Camber surface contains a zero-length section chord.")
    chord_xz /= chord_lengths[:, None]

    directions = np.zeros_like(camber)
    # ``cross(chord, +Y radial)`` is LFProp's positive section-normal side.
    # The APC dictionary's first contour branch (TE -> upper -> LE) maps here.
    directions[:, :, 0] = -chord_xz[:, 1, None]
    directions[:, :, 2] = chord_xz[:, 0, None]
    return directions


def offset_curvature_ratio(
    camber: np.ndarray,
    normals: np.ndarray,
    half_thickness: np.ndarray,
) -> float:
    """Return a conservative sampled estimate of ``thickness * curvature``.

    A regular offset surface requires ``abs(t * kappa) < 1`` for both principal
    curvatures.  This finite-difference estimate uses normal variation along
    both grid directions and is intended as a warning metric, not an exact
    principal-curvature calculation.  The intentional root/tip and leading-/
    trailing-edge closures are excluded because their grids may be singular.
    """
    span_slice = slice(1, -1) if camber.shape[0] > 2 else slice(None)
    chord_margin = max(1, int(np.ceil(0.05 * camber.shape[1])))
    chord_slice = slice(chord_margin, -chord_margin)
    worst = 0.0
    for axis in (0, 1):
        dn = np.gradient(normals, axis=axis, edge_order=1)
        ds = np.linalg.norm(np.gradient(camber, axis=axis, edge_order=1), axis=2)
        curvature = np.linalg.norm(dn, axis=2) / np.maximum(ds, 1e-12)
        ratio = np.abs(half_thickness) * curvature
        worst = max(worst, float(np.max(ratio[span_slice, chord_slice])))
    return worst


def structured_offset_mesh(
    camber: np.ndarray,
    half_thickness: np.ndarray,
    normals: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Triangulate the upper/lower offsets as one closed structured blade mesh."""
    camber = np.asarray(camber, dtype=float)
    half_thickness = np.asarray(half_thickness, dtype=float)
    if half_thickness.shape != camber.shape[:-1]:
        raise ValueError("half_thickness shape does not match camber.")
    if normals is None:
        normals = section_thickness_directions(camber)
    normals = np.asarray(normals, dtype=float)
    if normals.shape != camber.shape:
        raise ValueError("normals shape does not match camber.")

    upper = camber + half_thickness[..., None] * normals
    lower = camber - half_thickness[..., None] * normals
    n_sections, n_points = half_thickness.shape
    vertices = np.concatenate([upper.reshape(-1, 3), lower.reshape(-1, 3)])
    lower_offset = n_sections * n_points
    faces: list[tuple[int, int, int]] = []

    def upper_index(i: int, j: int) -> int:
        return i * n_points + j

    def lower_index(i: int, j: int) -> int:
        return lower_offset + i * n_points + j

    for i in range(n_sections - 1):
        for j in range(n_points - 1):
            u00, u10 = upper_index(i, j), upper_index(i + 1, j)
            u01, u11 = upper_index(i, j + 1), upper_index(i + 1, j + 1)
            l00, l10 = lower_index(i, j), lower_index(i + 1, j)
            l01, l11 = lower_index(i, j + 1), lower_index(i + 1, j + 1)
            faces.extend(((u00, u01, u11), (u00, u11, u10)))
            faces.extend(((l00, l11, l01), (l00, l10, l11)))

    # Source-faithful sections may retain a finite leading- or trailing-edge
    # gap. Close those spanwise edge walls; zero-gap training sections skip
    # these degenerate triangles.
    for j in (0, n_points - 1):
        if np.any(np.linalg.norm(upper[:, j] - lower[:, j], axis=1) > 1e-12):
            for i in range(n_sections - 1):
                u0, u1 = upper_index(i, j), upper_index(i + 1, j)
                l0, l1 = lower_index(i, j), lower_index(i + 1, j)
                if j == 0:
                    faces.extend(((u0, u1, l1), (u0, l1, l0)))
                else:
                    faces.extend(((u0, l1, u1), (u0, l0, l1)))

    # Root and tip caps.
    for i, reverse in ((0, False), (n_sections - 1, True)):
        for j in range(n_points - 1):
            u0, u1 = upper_index(i, j), upper_index(i, j + 1)
            l0, l1 = lower_index(i, j), lower_index(i, j + 1)
            pair: tuple[tuple[int, int, int], ...]
            start_is_closed = np.linalg.norm(upper[i, j] - lower[i, j]) <= 1e-12
            end_is_closed = np.linalg.norm(upper[i, j + 1] - lower[i, j + 1]) <= 1e-12
            if j == 0 and start_is_closed:
                pair = ((u0, l1, u1),)
            elif j == n_points - 2 and end_is_closed:
                pair = ((u0, l0, l1),)
            else:
                pair = ((u0, l1, u1), (u0, l0, l1))
            if reverse:
                faces.extend(tuple(reversed(face)) for face in pair)
            else:
                faces.extend(pair)

    # Upper and lower vertices coincide at the forced-zero leading and
    # trailing edges.  Mesh processors merge those vertices; adding separate
    # edge-wall triangles would therefore create degenerate/non-manifold faces.

    triangles = np.asarray(faces, dtype=np.int64)
    # A constructed point tip has one apex rather than a terminal section loop.
    # Weld its indices before export and omit collapsed side/cap triangles.
    if np.all(upper[-1] == upper[-1, :1]) and np.all(lower[-1] == upper[-1, :1]):
        apex = upper_index(n_sections - 1, 0)
        remap = np.arange(len(vertices))
        remap[apex : apex + n_points] = apex
        lower_tip = lower_index(n_sections - 1, 0)
        remap[lower_tip : lower_tip + n_points] = apex
        triangles = remap[triangles]
        distinct = (
            (triangles[:, 0] != triangles[:, 1])
            & (triangles[:, 1] != triangles[:, 2])
            & (triangles[:, 2] != triangles[:, 0])
        )
        triangles = triangles[distinct]
    return vertices.astype(np.float64), triangles


def registered_surfaces_to_camber_thickness(
    surfaces: np.ndarray,
    *,
    n_sections: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Encode clean registered blade skins as camber/thickness fields.

    This is the representation-neutral cleanup path for APC data.  It starts
    from registered upper/lower surfaces that have already had their exposed
    blade section contours repaired, rather than reintroducing malformed
    source-profile samples through a second interpolation route.  If a lower
    span count is requested, it selects stations from the valid source grid;
    interpolation is deliberately avoided at root transitions.
    """
    surfaces = np.asarray(surfaces, dtype=np.float64)
    if surfaces.ndim != 5 or surfaces.shape[1] != 2 or surfaces.shape[-1] != 3:
        raise ValueError("surfaces must have shape (samples, 2, sections, points, 3).")
    source_sections = surfaces.shape[2]
    if n_sections is None:
        n_sections = source_sections
    if n_sections < 2 or n_sections > source_sections:
        raise ValueError("n_sections must lie between 2 and the source count.")
    if n_sections != source_sections:
        indices = np.rint(np.linspace(0, source_sections - 1, n_sections)).astype(
            np.int64
        )
        surfaces = surfaces[:, :, indices]

    upper, lower = surfaces[:, 0], surfaces[:, 1]
    camber = 0.5 * (upper + lower)
    offset = upper - lower
    half_thickness = 0.5 * np.linalg.norm(offset, axis=-1)
    # Leading and trailing seams are intentional closures, not a zero-thickness
    # interior section.  Their direction comes from the section chord below.
    half_thickness[:, :, [0, -1]] = 0.0

    normals = np.empty_like(camber)
    for index, blade_camber in enumerate(camber):
        direction = section_thickness_directions(blade_camber)
        alignment = np.sum(offset[index, :, 1:-1] * direction[:, 1:-1])
        if alignment < 0.0:
            direction *= -1.0
        normals[index] = direction
    radial_grid = camber[:, :, 0, 1]
    return (
        camber.astype(np.float32),
        half_thickness.astype(np.float32),
        normals.astype(np.float32),
        radial_grid.astype(np.float32),
    )


def build_clean_apc_camber_thickness_dataset(
    surface_dataset_path: str | Path,
    output_path: str | Path,
    *,
    n_sections: int = 50,
    dictionary_root: str | Path = "Data/APC Dicts",
) -> dict[str, np.ndarray]:
    """Create a clean APC-only CT dataset from cleaned registered surfaces."""
    # Imported here to avoid a module-level dependency cycle in data tooling.
    from LFProp._vendor.propgen.GAN.PropellerBezierSurfaceData import (
        load_surface_dataset,
    )

    source = load_surface_dataset(surface_dataset_path)
    camber, half_thickness, normals, radial_grid = (
        registered_surfaces_to_camber_thickness(
            source["surfaces"], n_sections=n_sections
        )
    )
    names = np.asarray(
        [Path(str(name)).parent.name.removeprefix("APC_") for name in source["names"]]
    )
    dictionary_root = Path(dictionary_root)
    source_radius_m: list[float] = []
    blade_counts: list[int] = []
    for name in names:
        dictionary_path = dictionary_root / f"{name}.pkl"
        with dictionary_path.open("rb") as stream:
            blade = pickle.load(stream)
        source_radius_m.append(float(blade["tip_radius"]))
        blade_counts.append(int(blade.get("n_blades", 1)))
    result = {
        "camber": camber,
        "half_thickness": half_thickness,
        "surface_normal": normals,
        "radial_grid": radial_grid,
        "chordwise_grid": cosine_spacing(camber.shape[2]).astype(np.float32),
        "source_radius_m": np.asarray(source_radius_m, dtype=np.float32),
        "max_offset_curvature_ratio": np.asarray(
            [
                offset_curvature_ratio(
                    camber[index], normals[index], half_thickness[index]
                )
                for index in range(len(camber))
            ],
            dtype=np.float32,
        ),
        "n_blades": np.asarray(blade_counts, dtype=np.int16),
        "names": names,
        "failures": np.asarray([], dtype=str),
        "format_version": np.asarray(FORMAT_VERSION, dtype=np.int32),
        "coordinate_frame": np.asarray(COORDINATE_FRAME),
        "length_normalization": np.asarray("propeller_radius"),
        "thickness_direction": np.asarray("section_chord_normal"),
        "geometry_source": np.asarray("cleaned_registered_dictionary_surface"),
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **result)
    return result


def blade_dict_to_camber_thickness(
    blade: dict[str, Any],
    *,
    n_sections: int = 30,
    n_points: int = 100,
    minimum_half_thickness: float = 1e-6,
    minimum_normalized_half_thickness: float = 1e-6,
    normalized_radial_grid: np.ndarray | None = None,
) -> PropellerCamberThickness:
    """Convert one APC-style blade dictionary to a normalized surface field.

    Each 2D section is expressed as a camber line and vertical half-thickness
    in its chord frame. The corresponding 3D thickness direction is the stable
    chord-normal direction in that section plane. This exactly preserves the
    sampled upper/lower graphs and avoids differentiating the noisy camber line
    near a rounded leading edge. Sections hidden inside the hub are excluded
    before interpolation so their collapsed root chords cannot distort the
    exposed blade surface.
    """
    if n_sections < 2:
        raise ValueError("n_sections must be at least 2.")
    if n_points < 3:
        raise ValueError("n_points must be at least 3.")
    if minimum_normalized_half_thickness < 0.0:
        raise ValueError("minimum_normalized_half_thickness must be non-negative.")
    _validate_blade_dict(blade)

    source_r = np.asarray(blade["r"], dtype=float)
    exposed = source_r >= float(blade["hub_radius"])
    if np.count_nonzero(exposed) < 2:
        raise ValueError(
            "Blade must contain at least two sections at or outside the hub."
        )
    source_r = source_r[exposed]
    if normalized_radial_grid is None:
        normalized_span = exponential_radial_spacing(n_sections)
    else:
        normalized_span = np.asarray(normalized_radial_grid, dtype=float)
        if normalized_span.shape != (n_sections,):
            raise ValueError("normalized_radial_grid must have shape (n_sections,).")
        if (
            not np.isfinite(normalized_span).all()
            or normalized_span[0] != 0.0
            or normalized_span[-1] != 1.0
            or np.any(np.diff(normalized_span) <= 0.0)
        ):
            raise ValueError(
                "normalized_radial_grid must increase strictly from 0 to 1."
            )
    target_r = source_r[0] + normalized_span * (source_r[-1] - source_r[0])
    radius = float(blade["tip_radius"])
    chord = _interp_span(np.asarray(blade["chord"])[exposed], source_r, target_r)
    twist = _interp_span(np.asarray(blade["twist"])[exposed], source_r, target_r)
    sweep = _interp_span(np.asarray(blade["sweep"])[exposed], source_r, target_r)
    rake = _interp_span(np.asarray(blade["rake"])[exposed], source_r, target_r)
    airfoils = _interp_span(np.asarray(blade["airfoils"])[exposed], source_r, target_r)

    chordwise = cosine_spacing(n_points)
    camber = np.empty((n_sections, n_points, 3), dtype=np.float64)
    half_thickness = np.empty((n_sections, n_points), dtype=np.float64)

    for index in range(n_sections):
        section = ordered_airfoil_to_camber_thickness(
            airfoils[index],
            n_points=n_points,
            minimum_half_thickness=minimum_half_thickness,
        )
        theta = np.radians(float(twist[index]))
        cos_t = np.cos(theta)
        sin_t = np.sin(theta)
        x_local = section.x * chord[index]
        z_local = section.camber * chord[index]

        source = np.column_stack(
            (
                -sweep[index] + cos_t * x_local + sin_t * z_local,
                np.full_like(x_local, target_r[index]),
                rake[index] - sin_t * x_local + cos_t * z_local,
            )
        )
        camber[index] = apc_to_lfprop(source)
        half_thickness[index] = section.half_thickness * chord[index]

    camber /= radius
    half_thickness /= radius
    half_thickness[:, [0, -1]] = 0.0
    # At float32 resolution a physically valid, sharply closed leading edge
    # can otherwise collapse to identical upper/lower coordinates.  Preserve
    # the intentional seam endpoints while retaining a tiny resolvable gap at
    # every interior sample.
    half_thickness[:, 1:-1] = np.maximum(
        half_thickness[:, 1:-1], minimum_normalized_half_thickness
    )
    normals = section_thickness_directions(camber)
    try:
        geometric_normals = surface_normals(camber)
    except ValueError:
        # Densely sampled APC tips can contain a nearly collapsed tangent at
        # the terminal section. This only affects the diagnostic principal-
        # curvature estimate; the stable section-normal representation remains
        # well defined and is the direction stored in the dataset.
        geometric_normals = normals
    curvature_ratio = offset_curvature_ratio(camber, geometric_normals, half_thickness)

    return PropellerCamberThickness(
        camber=camber,
        half_thickness=half_thickness,
        surface_normal=normals,
        radial_grid=target_r / radius,
        chordwise_grid=chordwise,
        source_radius_m=radius,
        max_offset_curvature_ratio=curvature_ratio,
    )


def convert_apc_pickle_dataset(
    paths: Iterable[str | Path],
    output_path: str | Path,
    *,
    n_sections: int = 30,
    n_points: int = 100,
    skip_failures: bool = False,
    normalized_radial_grid: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Convert APC pickle dictionaries into one compressed training dataset."""
    records: list[PropellerCamberThickness] = []
    names: list[str] = []
    blade_counts: list[int] = []
    failures: list[str] = []

    for item in paths:
        path = Path(item)
        try:
            with path.open("rb") as stream:
                blade = pickle.load(stream)
            record = blade_dict_to_camber_thickness(
                blade,
                n_sections=n_sections,
                n_points=n_points,
                normalized_radial_grid=normalized_radial_grid,
            )
        except Exception as error:
            if not skip_failures:
                raise
            failures.append(f"{path}: {error}")
            continue
        records.append(record)
        names.append(path.stem)
        blade_counts.append(int(blade.get("n_blades", 1)))

    if not records:
        raise ValueError("No APC propellers were converted successfully.")

    data = {
        "camber": np.asarray([record.camber for record in records], dtype=np.float32),
        "half_thickness": np.asarray(
            [record.half_thickness for record in records], dtype=np.float32
        ),
        "surface_normal": np.asarray(
            [record.surface_normal for record in records], dtype=np.float32
        ),
        "radial_grid": np.asarray(
            [record.radial_grid for record in records], dtype=np.float32
        ),
        "chordwise_grid": records[0].chordwise_grid.astype(np.float32),
        "source_radius_m": np.asarray(
            [record.source_radius_m for record in records], dtype=np.float32
        ),
        "max_offset_curvature_ratio": np.asarray(
            [record.max_offset_curvature_ratio for record in records],
            dtype=np.float32,
        ),
        "n_blades": np.asarray(blade_counts, dtype=np.int16),
        "names": np.asarray(names),
        "failures": np.asarray(failures),
        "format_version": np.asarray(FORMAT_VERSION, dtype=np.int32),
        "coordinate_frame": np.asarray(COORDINATE_FRAME),
        "length_normalization": np.asarray("propeller_radius"),
        "thickness_direction": np.asarray("section_chord_normal"),
        "geometry_source": np.asarray("apc_dictionary_fitted_le_smooth_te"),
    }
    if normalized_radial_grid is not None:
        data["normalized_radial_grid"] = np.asarray(
            normalized_radial_grid, dtype=np.float32
        )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **data)
    return data


def load_propeller_camber_thickness_dataset(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path) as archive:
        data = {key: archive[key] for key in archive.files}
    version = int(data["format_version"])
    if version not in (2, 3, FORMAT_VERSION):
        raise ValueError(f"Unsupported dataset format {data['format_version']}.")
    camber = data["camber"]
    thickness = data["half_thickness"]
    if camber.ndim != 4 or camber.shape[-1] != 3:
        raise ValueError("camber must have shape (samples, sections, points, 3).")
    if thickness.shape != camber.shape[:-1]:
        raise ValueError("half_thickness shape does not match camber.")
    if np.any(thickness < 0.0):
        raise ValueError("half_thickness must be nonnegative.")
    frame = str(data.get("coordinate_frame", ""))
    if version == 3 and frame == COORDINATE_FRAME:
        data["camber"] = reflect_legacy_lfprop(camber)
        if "surface_normal" in data:
            data["surface_normal"] = reflect_legacy_lfprop(data["surface_normal"])
    elif frame != COORDINATE_FRAME:
        if frame or version != 2:
            raise ValueError(f"Unsupported 3-D coordinate frame {frame!r}.")
        data["camber"] = apc_to_lfprop(camber)
        if "surface_normal" in data:
            data["surface_normal"] = apc_to_lfprop(data["surface_normal"])
    data["coordinate_frame"] = np.asarray(COORDINATE_FRAME)
    data["format_version"] = np.asarray(FORMAT_VERSION, dtype=np.int32)
    return data
