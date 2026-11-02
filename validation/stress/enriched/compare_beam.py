"""Historical beam field errors on the original FEM quadrature points."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from LFProp import Propeller
from LFProp.Analyze import BladeStressCalculator

ROOT = next(
    p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists()
)
OUT = Path(__file__).resolve().parent


def interpolate_surface(values, points, saved):
    """Interpolate section values by physical side, chord and radius."""
    r = saved["r"]
    radial = points[:, 1]
    theta = np.deg2rad(np.interp(radial, r, saved["twist"]))
    chord = np.interp(radial, r, saved["chord"])
    x = points[:, 0] + np.interp(radial, r, saved["sweep"])
    z = points[:, 2] - np.interp(radial, r, saved["rake"])
    xc = (np.cos(theta) * x - np.sin(theta) * z) / chord
    zc = (np.sin(theta) * x + np.cos(theta) * z) / chord
    lo = np.clip(np.searchsorted(r, radial, side="right") - 1, 0, len(r) - 2)
    fraction = (radial - r[lo]) / (r[lo + 1] - r[lo])
    output = np.zeros(len(points))
    for i in np.unique(lo):
        selected = np.flatnonzero(lo == i)
        camber = np.zeros(len(selected))
        for station, weight in (
            (i, 1 - fraction[selected]),
            (i + 1, fraction[selected]),
        ):
            af = saved["airfoils"][station]
            le = np.argmin(af[:, 0])
            upper = np.interp(
                xc[selected], af[: le + 1, 0][::-1], af[: le + 1, 1][::-1]
            )
            lower = np.interp(xc[selected], af[le:, 0], af[le:, 1])
            camber += weight * (upper + lower) / 2
        upper_side = zc[selected] >= camber
        for upper in (True, False):
            ids = selected[upper_side == upper]
            for station, weight in ((i, 1 - fraction[ids]), (i + 1, fraction[ids])):
                af = saved["airfoils"][station]
                le = np.argmin(af[:, 0])
                indices = np.arange(le + 1) if upper else np.arange(le, len(af))
                order = np.argsort(af[indices, 0])
                output[ids] += weight * np.interp(
                    xc[ids], af[indices, 0][order], values[station, indices][order]
                )
    return output


def main():
    with np.load(ROOT / "validation/stress/solid_fem/loads.npz") as archive:
        saved = dict(archive)
    with np.load(
        ROOT / "validation/stress/solid_fem/p2_s0.5_combined/solution.npz"
    ) as archive:
        points, actual, weights = (
            archive["points"],
            archive["vm"],
            archive["area_weights"],
        )
    propeller = Propeller.from_file(ROOT / "Data/10x7E.pkl")
    frame = pd.read_csv(
        ROOT / "validation/stress/archive/beam_fidelity/operating_point.csv"
    )
    bemt = SimpleNamespace(
        resolve_operating_point=lambda rpm, v: (7000.0, 0.0),
        solution_for=lambda rpm, v: frame,
    )
    beam = BladeStressCalculator(propeller).compute_full_stress(1700.0, bemt)
    vm = interpolate_surface(beam.von_mises_stress, points, saved)
    a, b = vm >= 0.8 * vm.max(), actual >= 0.8 * actual.max()
    row = dict(
        peak_on_FEM_skin_MPa=float(vm.max() / 1e6),
        normalized_stress_rmse=float(
            np.sqrt(
                np.sum(weights * (vm / vm.max() - actual / actual.max()) ** 2)
                / weights.sum()
            )
        ),
        stress_rmse_MPa=float(
            np.sqrt(np.sum(weights * (vm - actual) ** 2) / weights.sum()) / 1e6
        ),
        hotspot_jaccard=float(weights[a & b].sum() / weights[a | b].sum()),
    )
    (OUT / "beam_field_comparison.json").write_text(json.dumps(row, indent=2) + "\n")
    np.savez_compressed(OUT / "beam_on_skin.npz", vm=vm)
    print(row)


if __name__ == "__main__":
    main()
