"""Benchmark production CPU and CPU+CUDA recovery using identical float64 loads.

Assembly, banded factorization, residuals and section resultants stay on CPU.
CUDA recovery includes transfers of the full stress fields back to NumPy.
"""

import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from LFProp import Propeller
from LFProp.Analyze import BladeStressCalculator, EnrichedBladeModel

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def compare(reference, candidate):
    differences = {}
    for cpu, gpu in zip(reference, candidate, strict=True):
        assert cpu.displacement is None and gpu.displacement is None
        assert cpu.metrics["stress_recovery_device"] == "cpu"
        assert gpu.metrics["stress_recovery_device"].startswith("cuda:")
        for field in (
            "stress_tensor",
            "von_mises_stress",
            "generalized_displacement",
            "section_force",
            "section_moment",
            "applied_section_force",
            "applied_section_moment",
        ):
            expected, actual = getattr(cpu, field), getattr(gpu, field)
            scale = max(float(np.max(np.abs(expected))), 1e-30)
            relative = float(np.max(np.abs(actual - expected)) / scale)
            differences[field] = max(relative, differences.get(field, 0))
            np.testing.assert_allclose(actual, expected, rtol=0, atol=scale * 1e-12)
        np.testing.assert_array_equal(cpu.points, gpu.points)
        assert gpu.metrics["relative_residual"] < 1e-5
    return differences


def statistics(values):
    return dict(
        median_ms=float(np.median(values) * 1e3),
        p10_ms=float(np.percentile(values, 10) * 1e3),
        p90_ms=float(np.percentile(values, 90) * 1e3),
        samples_s=values,
    )


def cold_speedup_interval(timings):
    cpu = np.array(timings["cpu"]["samples_s"])
    gpu = np.array(timings["cuda"]["samples_s"])
    ids = np.random.default_rng(42).integers(0, len(cpu), (10000, len(cpu)))
    ratios = np.median(cpu[ids], axis=1) / np.median(gpu[ids], axis=1)
    return dict(
        median_speedup=float(np.median(cpu) / np.median(gpu)),
        paired_bootstrap_95_percent_interval=np.percentile(
            ratios, [2.5, 97.5]
        ).tolist(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=31)
    parser.add_argument("--preparation-repeats", type=int, default=3)
    parser.add_argument("--cold-repeats", type=int, default=7)
    parser.add_argument("--output", type=Path, default=HERE / "results.json")
    args = parser.parse_args()
    if min(args.repeats, args.preparation_repeats, args.cold_repeats) < 1:
        parser.error("Repeat counts must be positive.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; no CPU fallback is timed as GPU.")
    init = perf_counter()
    torch.zeros(1, device="cuda")
    torch.cuda.synchronize()
    report = dict(
        gpu=torch.cuda.get_device_name(0),
        torch=torch.__version__,
        cuda_runtime=torch.version.cuda,
        platform=platform.platform(),
        context_initialization_s=perf_counter() - init,
        repeats=args.repeats,
        preparation_repeats=args.preparation_repeats,
        cold_repeats=args.cold_repeats,
        thread_environment={
            name: os.environ.get(name)
            for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")
        },
        source_sha256={
            name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            for name in (
                "src/LFProp/Analyze/enriched.py",
                "src/LFProp/Analyze/_stress_recovery.py",
                "validation/stress/gpu/benchmark_gpu.py",
            )
        },
        implementation="production recovery_device=cpu versus recovery_device=cuda",
        dtype="float64",
        recover_displacement=False,
        scope="Prepared model API; complete NumPy outputs and transfers included",
        pressure="Saved hover pressure, scaled by 1.0/0.8/0.6 for three cases; no new aerodynamic query",
        cases=[],
    )
    propeller = Propeller.from_file(ROOT / "Data/10x7E.pkl")
    calc = BladeStressCalculator(propeller)
    physical = np.array(
        [calc._physical_profile(i) for i in range(len(calc.geometry["r"]))]
    )
    with np.load(ROOT / "validation/stress/solid_fem/loads.npz") as saved:
        pressure, pressure_x = saved["pressure"], saved["x_nf"]
    rng = np.random.default_rng(20261026)
    for sections, subdivisions in [(30, 2), (51, 2), (51, 4)]:
        ids = np.rint(np.linspace(0, len(physical) - 1, sections)).astype(int)

        def build(device):
            return EnrichedBladeModel(
                physical[ids],
                np.asarray(calc.geometry["twist"])[ids],
                pressure_x,
                21.37e9,
                0.35,
                order=4,
                span_subdivisions=subdivisions,
                recovery_device=device,
            )

        models = {}
        preparation = {name: [] for name in ("cpu", "cuda")}
        for _ in range(args.preparation_repeats):
            for name in rng.permutation(list(preparation)):
                torch.cuda.synchronize()
                start = perf_counter()
                models[name] = build(name)
                torch.cuda.synchronize()
                preparation[name].append(perf_counter() - start)
        cases = pressure[ids][None] * np.array([1.0, 0.8, 0.6])[:, None, None, None]

        def solve(model, count):
            return model.solve_batch(
                1700.0,
                [7000.0] * count,
                cases[:count],
                recover_displacement=False,
            )

        errors = compare(solve(models["cpu"], 3), solve(models["cuda"], 3))
        for model in models.values():
            for _ in range(3):
                solve(model, 3)
        samples = {count: {name: [] for name in models} for count in (1, 3)}
        for _ in range(args.repeats):
            for count in (1, 3):
                for name in rng.permutation(list(models)):
                    torch.cuda.synchronize()
                    start = perf_counter()
                    solve(models[name], count)
                    torch.cuda.synchronize()
                    samples[count][name].append(perf_counter() - start)
        cold = {name: [] for name in models}
        for _ in range(args.cold_repeats):
            for name in rng.permutation(list(models)):
                torch.cuda.synchronize()
                start = perf_counter()
                solve(build(name), 3)
                torch.cuda.synchronize()
                cold[name].append(perf_counter() - start)
        row = dict(
            input_sections=sections,
            order=4,
            span_subdivisions=subdivisions,
            dofs=models["cpu"].ndof,
            field_differences=errors,
            preparation={
                name: statistics(values) for name, values in preparation.items()
            },
            new_geometry_three_cases={
                name: statistics(values) for name, values in cold.items()
            },
            timings={
                str(count): {
                    name: statistics(values) for name, values in methods.items()
                }
                for count, methods in samples.items()
            },
        )
        row["new_geometry_speedup"] = cold_speedup_interval(
            row["new_geometry_three_cases"]
        )
        report["cases"].append(row)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(
            json.dumps(
                dict(
                    input_sections=sections,
                    span_subdivisions=subdivisions,
                    prepared_ms={
                        count: {
                            name: values["median_ms"]
                            for name, values in methods.items()
                        }
                        for count, methods in row["timings"].items()
                    },
                    new_geometry_three_cases_ms={
                        name: values["median_ms"]
                        for name, values in row["new_geometry_three_cases"].items()
                    },
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        main()
