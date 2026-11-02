import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from LFProp import Propeller
from LFProp.Analyze import BladeStressCalculator, NeuralFoilConfig
from LFProp.Analyze._structural_pressure import surface_pressure

ROOT = next(
    p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists()
)
OUT = Path(__file__).resolve().parent


def main():
    saved = np.load(ROOT / "validation/stress/solid_fem/loads.npz")
    fem = np.load(ROOT / "validation/stress/solid_fem/p2_s0.5_combined/solution.npz")
    p = Propeller.from_file(ROOT / "Data/10x7E.pkl")
    calc = BladeStressCalculator(p)
    b = SimpleNamespace(
        collective_deg=0.0, resolve_operating_point=lambda rpm, v: (7000.0, 0.0)
    )
    w = fem["area_weights"]
    actual = fem["vm"]
    points = fem["points"]
    rows = []
    for sub in (2, 4):
        result = calc.compute_enriched_stress(
            1700,
            b,
            21.37e9,
            0.35,
            pressure=saved["pressure"],
            pressure_x=saved["x_nf"],
            span_subdivisions=sub,
        )
        model = calc.prepare_enriched_stress(
            21.37e9, 0.35, pressure_x=saved["x_nf"], span_subdivisions=sub
        )
        stress = model.recover_stress(points, result.generalized_displacement)
        dev = stress - np.trace(stress, axis1=1, axis2=2)[:, None, None] * np.eye(3) / 3
        vm = np.sqrt(1.5 * np.sum(dev**2, axis=(1, 2)))
        # Recovery consistency at within-element midspan surface nodes.
        midpoint = model._recovery_points[1::3].reshape(-1, 3)
        rec = model.recover_stress(midpoint, result.generalized_displacement)
        known = result.stress_tensor.reshape(-1, len(saved["profiles"][0]), 3, 3)[
            1::3
        ].reshape(-1, 3, 3)
        np.testing.assert_allclose(rec, known, rtol=1e-7, atol=1e-3)
        a = vm >= 0.8 * vm.max()
        bb = actual >= 0.8 * actual.max()
        row = dict(
            subdivisions=sub,
            peak_on_FEM_skin_MPa=float(vm.max() / 1e6),
            normalized_stress_rmse=float(
                np.sqrt(
                    np.sum(w * (vm / vm.max() - actual / actual.max()) ** 2) / w.sum()
                )
            ),
            stress_rmse_MPa=float(
                np.sqrt(np.sum(w * (vm - actual) ** 2) / w.sum()) / 1e6
            ),
            hotspot_jaccard=float(w[a & bb].sum() / w[a | bb].sum()),
        )
        rows.append(row)
        np.savez_compressed(
            OUT / f"comparison_skin_s{sub}.npz", points=points, stress=stress, vm=vm
        )
        print(row, flush=True)
    (OUT / "field_comparison.json").write_text(json.dumps(rows, indent=2))
    # Measure fresh pressure reconstruction separately; cached structural solve above.
    frame = pd.read_csv(
        ROOT / "validation/stress/archive/beam_fidelity/operating_point.csv"
    )
    b.neuralfoil_config = NeuralFoilConfig()
    b.solution_for = lambda rpm, v: frame

    pressure_times = []
    for _ in range(3):
        start = time.perf_counter()
        pressure, x, confidence = surface_pressure(calc, b, 7000.0, 0.0)
        pressure_times.append(time.perf_counter() - start)
        np.testing.assert_allclose(pressure, saved["pressure"], rtol=1e-9, atol=1e-8)
    (OUT / "pressure_timing.json").write_text(
        json.dumps(
            dict(
                seconds=pressure_times, median_seconds=float(np.median(pressure_times))
            ),
            indent=2,
        )
    )
    print("pressure reconstruction seconds", pressure_times, flush=True)


if __name__ == "__main__":
    main()
