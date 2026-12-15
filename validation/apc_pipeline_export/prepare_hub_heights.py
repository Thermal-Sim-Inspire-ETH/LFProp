"""Map a per-propeller hub-thickness CSV to exporter input without guessing.

The program proposes a model identifier column based on actual matches to the
local PE0 catalog (or an explicitly supplied export manifest) and writes a reviewable mapping report. If the identifier
column cannot be established uniquely or conflicting values occur, it fails.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path


def normalize(name):
    name = str(name).strip().upper()
    name = re.sub(r"\.STL$", "", name)
    name = re.sub(r"-PERF(?:\.PE0)?$", "", name)
    name = re.sub(r"^APC[ _-]*", "", name)
    return re.sub(r"[^A-Z0-9]", "", name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_path", type=Path)
    parser.add_argument(
        "--manifest",
        type=Path,
        help="Optionally restrict mapping to successful exports in a previous manifest",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "Data",
        help="Local APC data directory",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-column")
    args = parser.parse_args()
    with args.csv_path.open(encoding="utf-8-sig", newline="") as f:
        sample = f.read(16384)
        f.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        except csv.Error:
            dialect = csv.excel
        reader = csv.DictReader(f, dialect=dialect)
        rows = list(reader)
        headers = reader.fieldnames or []
    thickness_columns = [h for h in headers if h.strip().lower() == "hub_thickness_mm"]
    if len(thickness_columns) != 1:
        raise ValueError("Expected exactly one hub_thickness_mm column")
    hcol = thickness_columns[0]
    if args.manifest is not None:
        manifest = json.loads(args.manifest.read_text())
        names = [r["name"] for r in manifest["records"] if r["status"] == "ok"]
    else:
        names = sorted(p.name[:-9] for p in (args.data / "APC Data").glob("*-PERF.PE0"))
    if not names:
        raise ValueError("No APC models found for hub-height mapping")
    name_map = {}
    for name in names:
        name_map.setdefault(normalize(name), []).append(name)
    if any(len(v) > 1 for v in name_map.values()):
        raise ValueError("Ambiguous normalized catalog names")
    candidates = []
    for column in headers:
        if column == hcol:
            continue
        count = sum(normalize(row.get(column, "")) in name_map for row in rows)
        if count:
            candidates.append((count, column))
    candidates.sort(reverse=True)
    if args.model_column:
        if args.model_column not in headers:
            raise ValueError("Requested model column not present")
        model_column = args.model_column
    elif candidates and (len(candidates) == 1 or candidates[0][0] > candidates[1][0]):
        model_column = candidates[0][1]
    else:
        raise ValueError(
            f"Cannot uniquely identify model column; candidates: {candidates}"
        )
    values = {}
    unmatched = []
    missing = []
    for index, row in enumerate(rows, start=2):
        label = row.get(model_column, "").strip()
        raw = row.get(hcol, "").strip()
        normalized = normalize(label)
        if normalized not in name_map:
            if label:
                unmatched.append(
                    {"row": index, "model": label, "hub_thickness_mm": raw}
                )
            continue
        name = name_map[normalized][0]
        if not raw or raw.lower() in {"na", "n/a", "nan", "null", "none", "-"}:
            missing.append(name)
            continue
        try:
            value = float(raw.replace(",", "."))
        except ValueError as e:
            raise ValueError(f"Invalid hub height at row {index}: {raw!r}") from e
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid hub height at row {index}: {raw!r}")
        if name in values and not math.isclose(
            values[name], value, rel_tol=1e-12, abs_tol=1e-12
        ):
            raise ValueError(f"Conflicting heights for {name}: {values[name]}, {value}")
        values[name] = value
    if not values:
        raise ValueError("No nonempty hub heights matched any exported propeller")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(values, indent=2, sort_keys=True) + "\n")
    report = {
        "source": str(args.csv_path.resolve()),
        "model_column": model_column,
        "thickness_column": hcol,
        "source_rows": len(rows),
        "matched_height_count": len(values),
        "fallback_count": len(set(names) - values.keys()),
        "unmatched_rows": unmatched,
        "blank_rows": missing,
        "model_column_candidates": candidates,
    }
    path = args.output.with_name(args.output.stem + "_report.json")
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
