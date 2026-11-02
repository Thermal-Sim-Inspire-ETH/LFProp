import importlib.util
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from LFProp import Propeller
from LFProp.Analyze import BEMT, BladeStressCalculator
from LFProp.Analyze._structural_pressure import (
    operating_cases,
    surface_pressure,
    surface_pressure_batch,
)

ROOT = next(
    p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists()
)
OUT = Path(__file__).resolve().parent


def main():
    p = Propeller.from_file(ROOT / "Data/10x7E.pkl")
    calc = BladeStressCalculator(p)
    print("BEMT J=[0,.2,.4,.6]", flush=True)
    b = BEMT(p, rpm=7000.0, J=[0.0, 0.2, 0.4, 0.6])
    cases = operating_cases(calc, b)
    start = perf_counter()
    pressure, x, confidence = surface_pressure_batch(calc, cases)
    batch_pressure_time = perf_counter() - start
    start = perf_counter()
    single = [surface_pressure(calc, src, rpm, v)[0] for src, rpm, v in cases]
    scalar_pressure_time = perf_counter() - start
    np.testing.assert_allclose(pressure, np.array(single), rtol=1e-8, atol=1e-7)
    old_spec = importlib.util.spec_from_file_location(
        "LFProp.Analyze._pre_batch_stress", OUT / "baseline/stress.py"
    )
    oldmodule = importlib.util.module_from_spec(old_spec)
    sys.modules[old_spec.name] = oldmodule
    old_spec.loader.exec_module(oldmodule)
    old = oldmodule.BladeStressCalculator(p)
    beam = calc.compute_full_stress_batch(1700, b)
    reference = [old.compute_full_stress(1700, src, rpm, v) for src, rpm, v in cases]
    for a, z in zip(beam, reference):
        for key in [
            "internal_force",
            "internal_moment",
            "normal_stress",
            "von_mises_stress",
        ]:
            np.testing.assert_allclose(
                getattr(a, key), getattr(z, key), rtol=1e-9, atol=1e-5
            )
    model = calc.prepare_enriched_stress(
        21.37e9, 0.35, pressure_x=x, span_subdivisions=4
    )
    print("prepared enriched model", flush=True)
    # Evaluate old single-RHS path from the saved implementation on the same model.
    spec = importlib.util.spec_from_file_location(
        "LFProp.Analyze._pre_batch_enriched", OUT / "baseline/enriched.py"
    )
    old_enriched = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = old_enriched
    spec.loader.exec_module(old_enriched)

    # Threadpool limits are preserved by the old decorated method when used directly.
    def old_solve(i):
        return old_enriched.EnrichedBladeModel.solve(
            model, 1700, cases[i][1], pressure[i]
        )

    ref = [old_solve(i) for i in range(len(cases))]
    result = calc.compute_enriched_stress_batch(
        1700, b, 21.37e9, 0.35, pressure=pressure, pressure_x=x, span_subdivisions=4
    )
    for a, z in zip(result, ref):
        np.testing.assert_allclose(
            a.stress_tensor, z.stress_tensor, rtol=1e-6, atol=0.1
        )
    functions = {
        "beam_before_loop": lambda: [
            old.compute_full_stress(1700, src, rpm, v) for src, rpm, v in cases
        ],
        "beam_batched": lambda: calc.compute_full_stress_batch(1700, b),
        "enriched_before_loop": lambda: [old_solve(i) for i in range(len(cases))],
        "enriched_batched": lambda: calc.compute_enriched_stress_batch(
            1700, b, 21.37e9, 0.35, pressure=pressure, pressure_x=x, span_subdivisions=4
        ),
    }
    timings = {k: [] for k in functions}
    for _ in range(11):
        for name in np.random.default_rng(_).permutation(list(functions)):
            start = perf_counter()
            functions[name]()
            timings[name].append(perf_counter() - start)
    metrics = dict(
        advance_ratios=[0, 0.2, 0.4, 0.6],
        rpms=[v[1] for v in cases],
        v_inf=[v[2] for v in cases],
        case_count=len(cases),
        geometry_preparation_seconds=model.preparation_seconds,
        pressure_batch_seconds=batch_pressure_time,
        pressure_scalar_seconds=scalar_pressure_time,
        timings={
            k: dict(
                median_seconds=float(np.median(v)),
                p10_seconds=float(np.percentile(v, 10)),
                p90_seconds=float(np.percentile(v, 90)),
            )
            for k, v in timings.items()
        },
        enriched_peak_MPa=[float(a.von_mises_stress.max() / 1e6) for a in result],
        linear_solves_per_batch=result[0].metrics["batch_linear_solves"],
    )
    (OUT / "benchmark_results.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
