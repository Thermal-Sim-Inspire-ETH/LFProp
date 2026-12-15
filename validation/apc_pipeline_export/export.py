"""Rebuild two-blade APC PE0 geometries for the pipeline.

Run with LFProp's pipeline extra; outputs are staged locally for review.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import re
import shutil
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "Data"
DEFAULT_OUT = Path("/tmp/apc_pipeline_stls")
FLOAT = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][-+]?\d+)?")


def span_grid(root, tip):
    """100 global uniform stations; subdivide the part in the last 10% 5:1."""
    initial = np.linspace(root, tip, 100)
    cutoff = root + 0.9 * (tip - root)
    pieces = [initial[0]]
    for left, right in zip(initial[:-1], initial[1:]):
        if left < cutoff < right:
            pieces.append(cutoff)
            left = cutoff
        count = 5 if left >= cutoff - 1e-14 * (tip - root) else 1
        pieces.extend(np.linspace(left, right, count + 1)[1:])
    return np.array(pieces)


def surfaces(p, x):
    le = int(np.argmin(p[:, 0]))
    result = []
    for side in (p[: le + 1], p[le:]):
        order = np.argsort(side[:, 0], kind="stable")
        xx, ids = np.unique(side[order, 0], return_index=True)
        result.append(np.interp(x, xx, side[order, 1][ids]))
    return np.maximum(*result), np.minimum(*result)


def parse_source(path):
    text = path.read_text(encoding="utf8", errors="ignore")
    blades = re.search(r"^\s*BLADES:\s*(\d+)", text, re.M)
    if not blades:
        raise ValueError("PE0 has no blade count")
    rows = []
    for line in text.splitlines():
        tokens = FLOAT.findall(line)
        if len(tokens) == 14:
            rows.append([float(v) for v in tokens])
    return int(blades.group(1)), np.asarray(rows)


def build_sections(blade, table):
    from LFProp._vendor.apc_geometry.bladeGeometry import _repair_legacy_root_winding

    source_r = np.asarray(blade["r"])
    profiles = _repair_legacy_root_winding(np.asarray(blade["airfoils"]))
    if len(source_r) != len(table):
        raise ValueError("source dictionary and PE0 have different station counts")
    for key, column, scale in [
        ("r", 0, 0.0254),
        ("chord", 1, 0.0254),
        ("sweep", 5, 0.0254),
        ("rake", 6, 0.0254),
        ("twist", 8, 1.0),
    ]:
        if not np.allclose(
            blade[key], table[:, column] * scale, rtol=1e-10, atol=1e-10
        ):
            raise ValueError(f"source dictionary {key} does not match PE0")
    x = (1 - np.cos(np.linspace(0, np.pi, 250))) / 2
    # Decode each source profile independently onto identical chord stations.
    upper = []
    lower = []
    for p in profiles:
        a, b = surfaces(p, x)
        upper.append(a)
        lower.append(b)
    upper = np.array(upper)
    lower = np.array(lower)
    root = float(source_r[0])
    if np.any(table[:, 7] <= 0):
        bad_r = source_r[table[:, 7] <= 0]
        if np.max(bad_r) >= float(blade["hub_radius"]):
            raise ValueError("nonpositive PE0 thickness extends outside hub")
        # PE0 occasionally prints negative thickness at the buried root. The
        # hidden cap starts inside the hub where interpolated t/c is positive.
        positive = np.flatnonzero(table[:, 7] > 0)
        if not len(positive):
            raise ValueError("no positive PE0 thickness ratios")
        root = max(
            root,
            float(os.getenv("APC_BURIED_ROOT_FRACTION", "0.9"))
            * float(blade["hub_radius"]),
            float(source_r[positive[0]]),
        )
        if root >= float(blade["hub_radius"]):
            raise ValueError("no positive buried root inside hub")
    r = span_grid(root, float(source_r[-1]))
    index = np.clip(
        np.searchsorted(source_r, r, side="right") - 1, 0, len(source_r) - 2
    )
    fraction = (r - source_r[index]) / (source_r[index + 1] - source_r[index])
    upper = (1 - fraction[:, None]) * upper[index] + fraction[:, None] * upper[
        index + 1
    ]
    lower = (1 - fraction[:, None]) * lower[index] + fraction[:, None] * lower[
        index + 1
    ]
    camber = (upper + lower) / 2
    thickness = upper - lower
    ratios = np.interp(r, source_r, table[:, 7])
    peak = thickness.max(axis=1)
    if np.any(peak <= 0) or np.any(ratios <= 0):
        raise ValueError("zero thickness or nonpositive PE0 thickness ratio")
    thickness *= ratios[:, None] / peak[:, None]
    x_each = np.broadcast_to(x, (len(r), len(x)))
    if os.getenv("APC_CHORD_REGRID"):
        new_x = []
        new_camber = []
        new_thickness = []
        for m, d in zip(camber, thickness):
            positive = np.flatnonzero(d > 1e-12)
            if not len(positive):
                raise ValueError("degenerate profile")
            lo = max(0, int(positive[0]) - 1)
            hi = min(249, int(positive[-1]) + 1)
            q = x[lo] + (x[hi] - x[lo]) * x
            new_x.append(q)
            new_camber.append(np.interp(q, x, m))
            new_thickness.append(np.interp(q, x, d))
        x_each = np.asarray(new_x)
        camber = np.asarray(new_camber)
        thickness = np.asarray(new_thickness)
        thickness *= ratios[:, None] / thickness.max(axis=1)[:, None]
    upper = camber + thickness / 2
    lower = camber - thickness / 2
    upper_x = x_each[:, ::-1]
    lower_x = x_each[:, 1:]
    xx = np.concatenate((upper_x, lower_x), axis=1)
    yy = np.concatenate((upper[:, ::-1], lower[:, 1:]), axis=1)
    chord = np.interp(r, source_r, blade["chord"])
    twist = np.radians(np.interp(r, source_r, blade["twist"]))
    sweep = np.interp(r, source_r, blade["sweep"])
    rake = np.interp(r, source_r, blade["rake"])
    x3 = -sweep[:, None] + chord[:, None] * (
        xx * np.cos(twist)[:, None] + yy * np.sin(twist)[:, None]
    )
    z3 = rake[:, None] + chord[:, None] * (
        -xx * np.sin(twist)[:, None] + yy * np.cos(twist)[:, None]
    )
    y3 = np.broadcast_to(r[:, None], x3.shape)
    # All loops are explicitly closed. The mesher handles coincident trailing
    # edges in its cleanup; finite trailing-edge gaps are preserved.
    grids = [np.column_stack((v, v[:, 0])).T for v in (x3, y3, z3)]
    return (
        r,
        grids,
        dict(
            max_tc_error=float(np.max(np.abs(thickness.max(axis=1) - ratios))),
            max_camber_error=float(np.max(np.abs((upper + lower) / 2 - camber))),
            source_sections=int(len(source_r)),
            chordwise_points_per_surface=250,
            buried_nonpositive_tc_cropped=bool(root > source_r[0]),
        ),
    )


def flip_crossing_edges(points, triangles):
    """Try local quad diagonal flips without changing sampled vertices."""
    import pymeshlab

    def selected(faces):
        ms = pymeshlab.MeshSet()
        ms.add_mesh(pymeshlab.Mesh(points, np.asarray(faces, dtype=np.int32)))
        ms.compute_selection_by_self_intersections_per_face()
        return np.flatnonzero(ms.current_mesh().face_selection_array())

    faces = np.asarray(triangles).copy()
    before = len(selected(faces))
    for iteration in range(8):
        bad = selected(faces)
        if not len(bad):
            break
        chosen = set(map(int, bad))
        edge_map = {}
        for idx, tri in enumerate(faces):
            for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
                key = tuple(sorted((int(a), int(b))))
                if idx in chosen or key in edge_map:
                    edge_map.setdefault(key, []).append(idx)
        # Add neighbours for selected edges (the first traversal may have
        # encountered a neighbour before the selected face).
        keys = set(edge_map)
        for idx, tri in enumerate(faces):
            if idx in chosen:
                continue
            for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
                key = tuple(sorted((int(a), int(b))))
                if key in keys and idx not in edge_map[key]:
                    edge_map[key].append(idx)
        improved = False
        for idx in bad:
            tri = faces[idx]
            for a, b, c in (
                (tri[0], tri[1], tri[2]),
                (tri[1], tri[2], tri[0]),
                (tri[2], tri[0], tri[1]),
            ):
                if abs(points[a, 1] - points[b, 1]) < 1e-12:
                    continue
                neighbors = edge_map.get(tuple(sorted((int(a), int(b)))), [])
                for other in neighbors:
                    if other == idx:
                        continue
                    othertri = faces[other]
                    remaining = [v for v in othertri if v != a and v != b]
                    if len(remaining) != 1:
                        continue
                    d = remaining[0]
                    # Shared edge must be oppositely directed.
                    if not any(
                        othertri[j] == b and othertri[(j + 1) % 3] == a
                        for j in range(3)
                    ):
                        continue
                    trial = faces.copy()
                    trial[idx] = [c, a, d]
                    trial[other] = [c, d, b]
                    if len(selected(trial)) < len(bad):
                        faces = trial
                        improved = True
                        break
                if improved:
                    break
            if improved:
                break
        if not improved:
            break
    return faces, before, len(selected(faces))


def validate_and_clean(solid):
    """Ensure STL float32 output remains a closed, non-self-crossing volume."""
    import manifold3d
    import pyvista as pv
    import trimesh

    from LFProp._vendor.apc_geometry.STLGenerator import (
        _surface_for_export,
        _validate_stl_surface,
    )

    faces = np.asarray(solid.faces).reshape(-1, 4)[:, 1:]
    source = manifold3d.Manifold(
        manifold3d.Mesh(
            np.asarray(solid.points, dtype=np.float32),
            np.asarray(faces, dtype=np.uint32),
        )
    )
    errors = []
    for tolerance in (0.0, 1e-8, 5e-8, 1e-7, 5e-7, 1e-6, 2e-6):
        if tolerance:
            m = source.simplify(tolerance).to_mesh()
            v = np.asarray(m.vert_properties[:, :3])
            f = np.asarray(m.tri_verts, dtype=np.int64)
            candidate = pv.PolyData(
                v, np.column_stack((np.full(len(f), 3), f)).ravel()
            ).clean()
        else:
            candidate = solid
        rotated = _surface_for_export(candidate, True)
        faces = np.asarray(rotated.faces).reshape(-1, 4)[:, 1:]
        vertices = np.asarray(rotated.points, dtype=np.float32).astype(float)
        tri = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        tri.merge_vertices(digits_vertex=10)
        try:
            if not tri.is_volume or np.any(tri.area_faces <= 0):
                raise ValueError(
                    f"float32 STL is not a closed nondegenerate volume ({int(np.sum(tri.area_faces <= 0))} degenerate faces)"
                )
            _validate_stl_surface(rotated, 0)
            return candidate, tolerance
        except ValueError as exc:
            errors.append(f"{tolerance:g}: {exc}")
    raise ValueError("STL quality repair failed: " + "; ".join(errors))


def worker(item):
    from LFProp._vendor.apc_geometry.bladeGeometry import _move_root_section_inside_hub
    from LFProp._vendor.apc_geometry.STLGenerator import (
        _boolean_union_solids,
        _build_blade_surfaces,
        _build_cylindrical_hub,
        _generate_feature_edges,
        _save_surface_stl,
    )
    from LFProp._vendor.apc_geometry.utils.APCParser import APCParser

    path, out = item
    start = time.monotonic()
    path = Path(path)
    out = Path(out)
    name = path.name[:-9]
    key = "APC" + name
    log = dict(
        name=name,
        source=str(path),
        chord_regrid=bool(os.getenv("APC_CHORD_REGRID")),
        triangulation=os.getenv("APC_DIAGONAL", "auto"),
        edge_flip=bool(os.getenv("APC_EDGEFLIP")),
    )
    work = out / "work" / key
    work.mkdir(parents=True, exist_ok=True)
    try:
        count, table = parse_source(path)
        header = next(
            (
                line
                for line in path.read_text(errors="ignore").splitlines()
                if "STATION" in line and "CHORD" in line and "SWEEP" in line
            ),
            "",
        )
        if "RAKE" not in header:
            raise ValueError(
                "PE0 station table has no RAKE column; source dictionary column mapping is invalid"
            )
        if count != 2:
            raise ValueError("not two blades")
        dictionary = SOURCE / "APC Dicts" / f"{name}.pkl"
        if dictionary.is_file():
            with dictionary.open("rb") as f:
                blade = pickle.load(f)
            log["source_geometry"] = "existing APC dictionary"
        else:
            blade = APCParser(
                base_airfoil_dir=SOURCE / "Base Airfoils", n_airfoil_points=201
            )(path)
            log["source_geometry"] = "fresh APC parser"
        r, (xx, yy, zz), info = build_sections(blade, table)
        log.update(info)
        log["span_stations"] = len(r)
        log["r_first_m"] = float(r[0])
        log["r_last_m"] = float(r[-1])
        log["tip_refinement_start_m"] = float(r[0] + 0.9 * (r[-1] - r[0]))
        hub_r = float(blade["hub_radius"])
        from LFProp._vendor.apc_geometry.utils.HubGeometry import HUB_GEOMETRY_TYPES

        hub_heights_path = os.getenv("APC_HUB_HEIGHTS_JSON")
        if hub_heights_path:
            with open(hub_heights_path, encoding="utf8") as file:
                hub_heights = json.load(file)
            value = hub_heights.get(name)
            if value is None:
                hub_thickness = float(HUB_GEOMETRY_TYPES["E-PERF"][2]) * 0.0254
                log["hub_height_source"] = "E-family default"
            else:
                if (
                    not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    or value <= 0
                ):
                    raise ValueError(f"invalid hub height in millimetres: {value!r}")
                hub_thickness = float(value) / 1000
                log["hub_height_source"] = "CSV"
        else:
            hub_thickness = (
                float(HUB_GEOMETRY_TYPES[blade["hub_geometry_key"]][2]) * 0.0254
            )
            log["hub_height_source"] = "legacy family default"
        log["hub_thickness_mm"] = hub_thickness * 1000
        xx, yy, zz = _move_root_section_inside_hub(xx, yy, zz, hub_r, hub_thickness / 2)
        # Trim coincident LE/TE surface samples, which have zero area and would
        # otherwise create overlapping polygon edges and degenerate triangles.
        import pyvista as pv

        from LFProp._vendor.apc_geometry._stl_meshing import (
            _strip_faces,
            triangulate_loop,
        )

        loops = []
        loop_indices = []
        tip_indices = None
        for section in range(len(r)):
            points = np.column_stack(
                (xx[:-1, section], yy[:-1, section], zz[:-1, section])
            )
            upper = points[:250][::-1]
            lower = np.vstack((upper[0], points[250:]))
            distance = np.linalg.norm(upper - lower, axis=1)
            positive = np.flatnonzero(distance > 1e-13)
            if len(positive) == 0:
                raise ValueError(f"section {section} has no thickness")
            lo = max(0, int(positive[0]) - 1)
            hi = min(249, int(positive[-1]) + 1)
            indices = np.r_[
                np.arange(249 - hi, 250 - lo), np.arange(250 + lo, 250 + hi)
            ]
            loop = points[indices]
            if np.linalg.norm(loop[-1] - loop[0]) < 1e-13:
                loop = loop[:-1]
                indices = indices[:-1]
            if section == len(r) - 1:
                tip_indices = indices
            loops.append(loop)
            loop_indices.append(indices)
        # Match retained vertices by their ORIGINAL chord index. Normalizing each
        # trimmed loop separately can connect opposite sides across the LE/TE.
        offsets = np.cumsum([0] + [len(loop) for loop in loops])
        triangles = []
        ids = [np.arange(offsets[i], offsets[i + 1]) for i in range(len(loops))]
        for i in range(len(loops) - 1):
            mode = os.getenv("APC_DIAGONAL", "auto")
            if mode != "auto" and np.array_equal(loop_indices[i], loop_indices[i + 1]):
                a = ids[i]
                b = ids[i + 1]
                an = np.roll(a, -1)
                bn = np.roll(b, -1)
                if mode == "forward":
                    triangles.extend(np.column_stack((a, an, bn)))
                    triangles.extend(np.column_stack((a, bn, b)))
                else:
                    triangles.extend(np.column_stack((a, an, b)))
                    triangles.extend(np.column_stack((an, bn, b)))
            else:
                triangles.extend(
                    _strip_faces(
                        loops[i],
                        loops[i + 1],
                        ids[i],
                        ids[i + 1],
                        loop_indices[i] / 499,
                        loop_indices[i + 1] / 499,
                    )
                )
        triangles.extend(ids[0][triangulate_loop(loops[0])][:, ::-1])
        triangles.extend(ids[-1][triangulate_loop(loops[-1])])
        points = np.vstack(loops)
        triangles = np.asarray(triangles, dtype=np.int64)
        if os.getenv("APC_EDGEFLIP"):
            (
                triangles,
                log["blade_intersections_before"],
                log["blade_intersections_after"],
            ) = flip_crossing_edges(points, triangles)
        if os.getenv("APC_DEBUG_MESH"):
            np.savez(
                work / "surface_debug.npz",
                points=points,
                triangles=triangles,
                offsets=offsets,
                indices=np.concatenate(loop_indices),
            )
        faces = np.column_stack((np.full(len(triangles), 3), triangles))
        blade_surface = pv.PolyData(points, faces=faces.ravel()).clean()
        v = np.asarray(blade_surface.points)[blade_surface.faces.reshape(-1, 4)[:, 1:]]
        volume = np.einsum("ij,ij->i", v[:, 0], np.cross(v[:, 1], v[:, 2])).sum() / 6
        if volume < 0:
            blade_surface = blade_surface.flip_faces(inplace=False).clean()
        if os.getenv("APC_DEBUG_MESH"):
            _save_surface_stl(
                blade_surface, str(work / "blade.stl"), rotate_final_for_export=True
            )
        blades = _build_blade_surfaces(blade_surface, n_blades=2)
        hub = _build_cylindrical_hub(
            hub_r / 0.0254, hub_thickness / 0.0254, resolution=192
        )
        area_floor = float(os.getenv("APC_BOOLEAN_AREA_FLOOR", "0"))
        solid = _boolean_union_solids(
            [hub, *blades],
            min_triangle_area_m2=area_floor,
            max_section_deviation_m=math.sqrt(area_floor),
            verbose=False,
        )
        if os.getenv("APC_DEBUG_MESH"):
            _save_surface_stl(
                solid, str(work / "debug.stl"), rotate_final_for_export=True
            )
        # A valid, single closed manifold STL is required for downstream CFD.
        solid, log["simplification_tolerance_m"] = validate_and_clean(solid)
        result = out / "Propellers" / f"{key}.stl"
        _save_surface_stl(solid, str(result), rotate_final_for_export=True)
        # The feature helper triangulates the untrimmed end section; use
        # the same non-degenerate indices as the physical tip cap.
        import LFProp._vendor.apc_geometry.STLGenerator as stl_module

        fan_cap = stl_module._fan_cap
        stl_module._fan_cap = lambda points, reverse: fan_cap(
            points[tip_indices], reverse
        )
        try:
            features = _generate_feature_edges(
                x_mesh=xx,
                y_mesh=yy,
                z_mesh=zz,
                feature_surface=solid,
                n_blades=2,
                tip_feature_span_start=log["tip_refinement_start_m"],
                outer_radius_in=hub_r / 0.0254,
                thickness_in=hub_thickness / 0.0254,
                output_dir=str(work),
                rotate_final_for_export=True,
                verbose=False,
            )
        finally:
            stl_module._fan_cap = fan_cap
        features_saved = []
        for k, p in features.items():
            feature = k.removeprefix("features_").removesuffix("_obj")
            target = out / "Features" / f"{key}_{feature}.obj"
            shutil.copyfile(p, target)
            features_saved.append(feature)
        if not set(["le", "te", "tip", "hub"]).issubset(features_saved):
            raise ValueError(
                "missing features: "
                + str(set(["le", "te", "tip", "hub"]) - set(features_saved))
            )
        log.update(
            status="ok",
            stl=str(result),
            triangles=int(solid.n_cells),
            features=sorted(features_saved),
            seconds=time.monotonic() - start,
        )
        shutil.rmtree(work)
    except Exception as exc:
        (out / "Propellers" / f"{key}.stl").unlink(missing_ok=True)
        for stale in (out / "Features").glob(f"{key}_*.obj"):
            stale.unlink()
        log.update(
            status="failed",
            error=f"{type(exc).__name__}: {exc}",
            traceback=traceback.format_exc(),
            seconds=time.monotonic() - start,
        )
    return log


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--only", nargs="*")
    p.add_argument("--retry-failed", action="store_true")
    p.add_argument("--hub-heights-json", type=Path)
    args = p.parse_args()
    if args.hub_heights_json:
        path = args.hub_heights_json.expanduser().resolve()
        with path.open(encoding="utf8") as file:
            values = json.load(file)
        if not isinstance(values, dict):
            raise ValueError("hub heights must be a name-to-height JSON object")
        os.environ["APC_HUB_HEIGHTS_JSON"] = str(path)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    for sub in ["Propellers", "Features", "work"]:
        (out / sub).mkdir(exist_ok=True)
    sources = sorted((SOURCE / "APC Data").glob("*.PE0"))
    eligible = []
    excluded = []
    if not sources:
        raise FileNotFoundError(f"No PE0 input files found in {SOURCE / 'APC Data'}")
    for path in sources:
        name = path.name[:-9]
        blades, table = parse_source(path)
        # Folding F/MRF files use a 13-column table with no rake; exclude all.
        folding = bool(re.search(r"(?:\dF|MRF)(?:-RH)?$", name, re.I))
        if name in {"20x15(WCAR-T6)", "20x18(F1-GT)"}:
            reason = "excluded by user: missing reference airfoils"
        elif blades != 2:
            reason = f"{blades} blades"
        elif folding:
            reason = "folding propeller"
        elif re.search(r"(?:-LH|MRP|SFP)$", name, re.I):
            reason = "reverse rotation"
        elif len(table) == 0:
            reason = "unsupported PE0 station table"
        else:
            reason = None
        if reason:
            excluded.append(dict(name=name, reason=reason))
            continue
        if args.only and name not in args.only:
            continue
        eligible.append(path)
    (out / "excluded.json").write_text(json.dumps(excluded, indent=2) + "\n")
    print(
        f"{len(eligible)} eligible, {len(excluded)} excluded; jobs={args.jobs}",
        flush=True,
    )
    records = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = {
            pool.submit(worker, (str(path), str(out))): path for path in eligible
        }
        for i, future in enumerate(as_completed(futures), 1):
            try:
                result = future.result()
            except BaseException as e:
                result = dict(
                    name=futures[future].name[:-9],
                    status="failed",
                    error=f"worker: {e}",
                )
            records.append(result)
            (out / "manifest.json").write_text(
                json.dumps(
                    dict(eligible=len(eligible), excluded=excluded, records=records),
                    indent=2,
                )
                + "\n"
            )
            print(
                f"[{i}/{len(eligible)}] {result['name']}: {result['status']} {result.get('error', '')} {result.get('seconds', 0):.1f}s",
                flush=True,
            )
    print(
        f"Completed {sum(r['status'] == 'ok' for r in records)}/{len(eligible)}",
        flush=True,
    )
    if any(r["status"] != "ok" for r in records):
        sys.exit(1)


if __name__ == "__main__":
    main()
