"""Check that every exported STL contains exactly one connected solid."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import trimesh


def check(path):
    m = trimesh.load(path, process=False)
    m.merge_vertices(digits_vertex=10)
    return dict(
        name=Path(path).name,
        bodies=int(m.body_count),
        watertight=bool(m.is_watertight),
        volume=float(m.volume),
        degenerate=int(np.count_nonzero(m.area_faces <= 0)),
    )


def main():
    folder = Path(sys.argv[1])
    paths = sorted((folder / "Propellers").glob("*.stl"))
    records = []
    with ProcessPoolExecutor(max_workers=8) as pool:
        for i, future in enumerate(
            as_completed([pool.submit(check, str(p)) for p in paths]), 1
        ):
            r = future.result()
            records.append(r)
            if i % 50 == 0:
                print(i, "/", len(paths), flush=True)
    bad = [
        r
        for r in records
        if r["bodies"] != 1
        or not r["watertight"]
        or r["volume"] <= 0
        or r["degenerate"]
    ]
    (folder / "mesh_validation.json").write_text(
        json.dumps(
            dict(
                checked=len(records),
                bad=bad,
                records=sorted(records, key=lambda x: x["name"]),
            ),
            indent=2,
        )
        + "\n"
    )
    print("checked", len(records), "bad", len(bad), bad, flush=True)
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
