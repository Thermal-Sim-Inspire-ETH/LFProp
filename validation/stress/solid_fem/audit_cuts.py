"""Check solid stress resultants against independent applied-load quadrature."""

import json
import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1])
d = np.load(root / "loads.npz")
results = []
for case in root.glob("p2_*/cuts.npz"):
    with np.load(case.parent / "solution.npz") as archive:
        z = {k: archive[k] for k in archive.files}
    cuts = np.load(case)
    rows = []
    factors = (
        (0, 1)
        if case.parent.name.endswith("_centrifugal")
        else ((1, 0) if case.parent.name.endswith("_pressure") else (1, 1))
    )
    for ii, i in enumerate(cuts["stations"]):
        F = np.zeros(3)
        M = np.zeros(3)
        for (positions, forces), factor in zip(
            (
                (z["points"], z["pressure_vectors"]),
                (z["body_points"], z["body_vectors"]),
            ),
            factors,
        ):
            sel = positions[:, 1] > d["r"][i]
            F += factor * forces[sel].sum(axis=0)
            M += factor * np.cross(positions[sel] - d["centroids"][i], forces[sel]).sum(
                axis=0
            )
        rows.append(
            {
                "station": int(i),
                "r_R": float(d["r"][i] / d["tip_radius"]),
                "stress_force_N": cuts["force"][ii].tolist(),
                "load_force_N": F.tolist(),
                "force_relative_error": float(
                    np.linalg.norm(cuts["force"][ii] - F)
                    / max(np.linalg.norm(F), 1e-15)
                ),
                "stress_moment_Nm": cuts["moment"][ii].tolist(),
                "load_moment_Nm": M.tolist(),
                "moment_relative_error": float(
                    np.linalg.norm(cuts["moment"][ii] - M)
                    / max(np.linalg.norm(M), 1e-15)
                ),
            }
        )
    results.append({"case": case.parent.name, "cuts": rows})
(root / "cut_equilibrium.json").write_text(json.dumps(results, indent=2))
print(json.dumps(results, indent=2))
