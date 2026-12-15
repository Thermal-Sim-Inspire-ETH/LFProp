"""Stage a complete hub-height regeneration, with conservative mesh retries."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
PYTHON = sys.executable


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--heights-json", type=Path, required=True)
    p.add_argument("--manifest", type=Path, default=HERE / "manifest.json")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    output = a.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    previous = json.loads(a.manifest.read_text())
    heights = json.loads(a.heights_json.read_text())
    names = sorted(r["name"] for r in previous["records"] if r["status"] == "ok")
    unknown = set(heights) - set(names)
    if unknown:
        raise ValueError(f"Unknown models in mapped CSV: {sorted(unknown)}")
    plans = [
        ("base", {}),
        ("reverse", {"APC_DIAGONAL": "reverse"}),
        ("edgeflip", {"APC_EDGEFLIP": "1"}),
        ("reverse_edgeflip", {"APC_DIAGONAL": "reverse", "APC_EDGEFLIP": "1"}),
        ("buried86", {"APC_BURIED_ROOT_FRACTION": ".86", "APC_EDGEFLIP": "1"}),
        (
            "buried97",
            {
                "APC_BURIED_ROOT_FRACTION": ".97",
                "APC_DIAGONAL": "reverse",
                "APC_EDGEFLIP": "1",
            },
        ),
    ]
    selected = {}
    pending = names
    for stage, overrides in plans:
        if not pending:
            break
        root = output / "attempts" / stage
        root.mkdir(parents=True, exist_ok=True)
        env = dict(
            os.environ,
            MPLCONFIGDIR="/tmp/lfprop-mpl",
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            **overrides,
        )
        cmd = [
            PYTHON,
            str(HERE / "export.py"),
            "--out",
            str(root),
            "--jobs",
            str(a.jobs),
            "--hub-heights-json",
            str(a.heights_json.resolve()),
            "--only",
            *pending,
        ]
        print(f"{stage}: exporting {len(pending)} models", flush=True)
        with (root / "batch.log").open("w") as log:
            result = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        manifest_path = root / "manifest.json"
        if not manifest_path.is_file():
            raise RuntimeError(
                f"{stage} failed without a manifest: exit {result.returncode}"
            )
        records = json.loads(manifest_path.read_text())["records"]
        returned = {r["name"] for r in records}
        if returned != set(pending):
            raise RuntimeError(f"{stage}: incomplete worker results")
        for record in records:
            if record["status"] == "ok":
                selected[record["name"]] = (root, record, overrides)
        pending = [n for n in pending if n not in selected]
        print(
            f"{stage}: {len(selected)}/{len(names)} complete; {len(pending)} require retry",
            flush=True,
        )
        (output / "progress.json").write_text(
            json.dumps(
                dict(completed=len(selected), total=len(names), pending=pending),
                indent=2,
            )
            + "\n"
        )
    if pending:
        print("Unresolved mesh failures: " + ", ".join(pending), flush=True)
        sys.exit(1)
    final = output / "Pipeline STLs"
    for sub in ["Propellers", "Features"]:
        (final / sub).mkdir(parents=True, exist_ok=True)
    result_records = []
    for name in names:
        root, record, overrides = selected[name]
        expected = heights.get(name, 10.16)
        if abs(record["hub_thickness_mm"] - expected) > 1e-9:
            raise ValueError(f"Wrong hub height for {name}")
        if record["max_tc_error"] > 1e-12 or record["max_camber_error"] > 1e-12:
            raise ValueError(f"Bad thickness scaling for {name}")
        stem = "APC" + name
        shutil.copy2(
            root / "Propellers" / f"{stem}.stl", final / "Propellers" / f"{stem}.stl"
        )
        for feature in ["le", "te", "tip", "hub"]:
            filename = f"{stem}_{feature}.obj"
            shutil.copy2(root / "Features" / filename, final / "Features" / filename)
        record.update(stl=f"Propellers/{stem}.stl", recovery_environment=overrides)
        result_records.append(record)
    previous.update(
        records=result_records,
        generated_count=len(names),
        failure_count=0,
        failures=[],
        hub_thickness_method="Per-model CSV in millimetres; missing entries use E-family 10.16 mm",
        hub_heights_json_sha256=hashlib.sha256(a.heights_json.read_bytes()).hexdigest(),
        hub_height_sources=dict(
            Counter(r["hub_height_source"] for r in result_records)
        ),
    )
    (final / "manifest.json").write_text(json.dumps(previous, indent=2) + "\n")
    (final / "hub_heights_mm.json").write_bytes(a.heights_json.read_bytes())
    print(f"Staged {len(names)} models at {final}", flush=True)


if __name__ == "__main__":
    main()
