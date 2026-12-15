"""Merge verified batch and repair attempts without replacing good geometry."""

import json
import shutil
import sys
from pathlib import Path

primary = Path("/tmp/apc_pipeline_release")
attempts = [
    (Path("/tmp/apc_pipeline_retry"), {"method": "precision retry"}),
    (Path("/tmp/apc_debug_noregrid"), {"method": "edge flips"}),
    (Path("/tmp/apc_debug_noregrid2"), {"method": "reverse diagonals and edge flips"}),
    (Path("/tmp/apc_pipeline_retry2"), {"method": "resample over nondegenerate chord"}),
    (Path("/tmp/apc_debug_reverse"), {"method": "reverse diagonals"}),
    (Path("/tmp/apc_debug_flip"), {"method": "edge flips"}),
    (
        Path("/tmp/apc_debug_last2"),
        {"method": "buried root at 86% of hub radius and edge flips"},
    ),
    (
        Path("/tmp/apc_debug_last"),
        {"method": "buried root at 97% of hub radius and reverse diagonals"},
    ),
    (
        Path("/tmp/apc_debug_last3"),
        {"method": "buried root at 95% of hub radius, chord resampling and edge flips"},
    ),
]
manifest = json.loads((primary / "manifest.json").read_text())
records = {r["name"]: r for r in manifest["records"]}
for folder, metadata in attempts:
    if not (folder / "manifest.json").exists():
        continue
    trial = json.loads((folder / "manifest.json").read_text())
    for candidate in trial["records"]:
        name = candidate["name"]
        if (
            candidate["status"] != "ok"
            or name not in records
            or records[name]["status"] == "ok"
        ):
            continue
        key = "APC" + name
        for sub, pattern in [
            ("Propellers", f"{key}.stl"),
            ("Features", f"{key}_*.obj"),
        ]:
            for path in (folder / sub).glob(pattern):
                shutil.copy2(path, primary / sub / path.name)
        candidate["recovery"] = metadata
        candidate["stl"] = f"Propellers/{key}.stl"
        records[name] = candidate
for record in records.values():
    if record["status"] == "ok":
        record["stl"] = f"Propellers/APC{record['name']}.stl"
failed = [r for r in records.values() if r["status"] != "ok"]
output = {
    "source": str(Path(__file__).resolve().parents[2] / "Data/APC Data"),
    "coordinate_units": "metres",
    "export_axis": "rotation axis Y; final rotation of -90 degrees about X",
    "counterclockwise_view": "viewed from the front; standard APC rotation and explicit RH models",
    "sampling": "100 uniformly distributed stations across sampled source span; add 5:1 subdivision in outer 10%; 250 cosine-spaced chordwise locations per surface",
    "profile_modification": "scale thickness about unchanged camber to local interpolated PE0 thickness ratio",
    "surface_meshing": "Boolean union with 192-segment hub and two blades; remove duplicate coincident edge points; optional small manifold simplification after Boolean union",
    "eligible_count": len(records),
    "generated_count": sum(r["status"] == "ok" for r in records.values()),
    "excluded_count": len(manifest["excluded"]),
    "excluded": manifest["excluded"],
    "failure_count": len(failed),
    "failures": failed,
    "records": sorted(records.values(), key=lambda r: r["name"]),
}
(primary / "manifest.json").write_text(json.dumps(output, indent=2) + "\n")
for record in output["records"]:
    if record["status"] != "ok":
        continue
    assert record["span_stations"] == 141, (record["name"], record["span_stations"])
    assert record["chordwise_points_per_surface"] == 250
    assert record["max_tc_error"] < 1e-12 and record["max_camber_error"] < 1e-12
    assert (primary / record["stl"]).is_file()
    for feat in ("hub", "le", "te", "tip"):
        assert (primary / "Features" / f"APC{record['name']}_{feat}.obj").is_file()
print(
    "eligible",
    len(records),
    "generated",
    output["generated_count"],
    "failed",
    len(failed),
    "excluded",
    len(manifest["excluded"]),
)
print("recoveries", sum("recovery" in r for r in records.values()))
if failed:
    print("unresolved:", ", ".join(r["name"] for r in failed))
    sys.exit(1)
