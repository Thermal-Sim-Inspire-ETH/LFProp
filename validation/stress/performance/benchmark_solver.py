"""Paired geometry/solve benchmark against a saved enriched.py implementation.

Run from the repository root with --baseline /path/to/enriched_before.py.
Uses the same physical profiles, pressures and resolution for both versions.
No aerodynamic query is included in the structural timings.
"""

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from LFProp import Propeller
from LFProp.Analyze.enriched import EnrichedBladeModel
from LFProp.Analyze.stress import BladeStressCalculator


def load_baseline(path):
    spec = importlib.util.spec_from_file_location("stress_baseline", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.EnrichedBladeModel


def compare_results(before, after):
    differences = {}
    for field in (
        "stress_tensor",
        "von_mises_stress",
        "displacement",
        "section_force",
        "section_moment",
        "applied_section_force",
        "applied_section_moment",
    ):
        a, b = getattr(before, field), getattr(after, field)
        scale = max(float(np.max(np.abs(a))), 1e-30)
        differences[field] = float(np.max(np.abs(a - b)) / scale)
        # A field-scale tolerance includes near-zero tensor components.
        np.testing.assert_allclose(b, a, rtol=0, atol=scale * 1e-7)
    np.testing.assert_array_equal(before.points, after.points)
    return differences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cold-repeats", type=int, default=5)
    parser.add_argument("--warm-repeats", type=int, default=31)
    parser.add_argument("--settings", nargs="+", default=["4:2", "4:4", "6:4"])
    args = parser.parse_args()
    baseline = load_baseline(args.baseline)
    root = Path(__file__).resolve().parents[3]
    calc = BladeStressCalculator(Propeller.from_file(root / "Data/10x7E.pkl"))
    profiles = np.array(
        [calc._physical_profile(i) for i in range(len(calc.geometry["r"]))]
    )
    pressure_x = np.linspace(0, 1, 32)
    # Smooth upper/lower pressure fields on every original radial station.
    shape = np.sin(np.pi * pressure_x)
    pressure = np.broadcast_to(
        np.array([-1500.0, 500.0])[None, :, None] * shape,
        (len(profiles), 2, len(pressure_x)),
    ).copy()
    pressures = np.array([pressure * a for a in (0.0, 1.0, 0.7, 1.2)])
    rpms = [7000.0, 0.0, 7000.0, 9000.0]
    rng = np.random.default_rng(20261026)
    report = dict(
        baseline_sha256=hashlib.sha256(args.baseline.read_bytes()).hexdigest(),
        python=platform.python_version(),
        numpy=np.__version__,
        thread_environment={
            name: os.environ.get(name)
            for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")
        },
        cold_repeats=args.cold_repeats,
        warm_repeats=args.warm_repeats,
        cases=[],
    )
    for setting in args.settings:
        order, subdivisions = map(int, setting.split(":"))
        models = {}
        cold = {"before": [], "after": []}
        warm = {"before": [], "after": []}
        batch = {"before": [], "after": []}
        factories = {"before": baseline, "after": EnrichedBladeModel}
        for _ in range(args.cold_repeats):
            for name in rng.permutation(["before", "after"]):
                start = perf_counter()
                model = factories[name](
                    profiles,
                    calc.geometry["twist"],
                    pressure_x,
                    21.37e9,
                    0.35,
                    order=order,
                    span_subdivisions=subdivisions,
                    **({"recovery_device": "cpu"} if name == "after" else {}),
                )
                cold[name].append(perf_counter() - start)
                models[name] = model
        before = models["before"].solve_batch(1700, rpms, pressures)
        after = models["after"].solve_batch(1700, rpms, pressures)
        differences = [compare_results(a, b) for a, b in zip(before, after)]
        del before, after
        for _ in range(args.warm_repeats):
            for name in rng.permutation(["before", "after"]):
                start = perf_counter()
                models[name].solve(1700, 7000, pressure)
                warm[name].append(perf_counter() - start)
                start = perf_counter()
                models[name].solve_batch(1700, rpms, pressures)
                batch[name].append(perf_counter() - start)
        row = dict(
            order=order,
            span_subdivisions=subdivisions,
            relative_field_differences=differences,
        )
        for label, timings in [
            ("preparation", cold),
            ("scalar", warm),
            ("batch_four", batch),
        ]:
            row[label] = {
                name: dict(median_s=float(np.median(values)), samples_s=values)
                for name, values in timings.items()
            }
            row[label]["speedup"] = np.median(timings["before"]) / np.median(
                timings["after"]
            )
        report["cases"].append(row)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(
            json.dumps(
                dict(
                    order=order,
                    span_subdivisions=subdivisions,
                    **{
                        label: dict(
                            before_s=row[label]["before"]["median_s"],
                            after_s=row[label]["after"]["median_s"],
                            speedup=row[label]["speedup"],
                        )
                        for label in ("preparation", "scalar", "batch_four")
                    },
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
