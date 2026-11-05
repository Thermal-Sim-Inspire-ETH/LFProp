"""Compare CPU banded and explicit float64 CUDA solves on real blade models.

Run outside the filesystem/device sandbox to access CUDA. Surface recovery is
CUDA for both variants. Frozen, identical pressure inputs isolate structural
work. Timings synchronize CUDA and include all transfers. CPU assembly remains.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import subprocess
import time
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from LFProp import Propeller
from LFProp.Analyze._structural_pressure import surface_pressure_batch
from LFProp.Analyze.stress import BladeStressCalculator
from LFProp.Optimize.common.launcher import build_problem_from_config


def gpu_state():
    return subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()


def timed(call):
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = call()
    torch.cuda.synchronize()
    return result, time.perf_counter() - start


def compare(before, after):
    report = []
    for index, (a, b) in enumerate(zip(before, after, strict=True)):
        values = {}
        for field in fields(a):
            x, y = getattr(a, field.name), getattr(b, field.name)
            if field.name == "metrics":
                continue
            if x is None:
                assert y is None
                continue
            x, y = np.asarray(x), np.asarray(y)
            peak = float(np.max(np.abs(x)))
            error = float(np.max(np.abs(x - y)))
            np.testing.assert_allclose(
                y, x, rtol=1e-5, atol=1e-9 * max(peak, 1e-10), err_msg=field.name
            )
            values[field.name] = dict(
                shape=list(x.shape),
                max_absolute_difference=error,
                difference_relative_to_peak=error / max(peak, 1e-30),
            )
        report.append(
            dict(
                condition=index,
                fields=values,
                cpu_residual=a.metrics["relative_residual"],
                gpu_residual=b.metrics["relative_residual"],
            )
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warm-repeats", type=int, default=5)
    args = parser.parse_args()
    if min(args.repeats, args.warm_repeats) < 1:
        parser.error("Repeat counts must be positive")
    if not torch.cuda.is_available():
        parser.error(
            "CUDA unavailable: run this benchmark on the host outside the sandbox"
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = dict(
        gpu_before=gpu_state(),
        torch_version=torch.__version__,
        cuda_version=torch.version.cuda,
        settings=dict(
            recovery_device="cuda:0",
            solve_devices=["cpu", "cuda:0"],
            dtype="float64",
            blas_threads=1,
            repeats=args.repeats,
            warm_repeats=args.warm_repeats,
        ),
        source_sha256={
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path("src/LFProp").rglob("*.py"))
        },
        measurements=[],
        field_comparisons=[],
    )
    with threadpool_limits(1, user_api="blas"):
        # Warm CUDA context and linear algebra libraries independently of blade timings.
        _, report["cuda_linalg_warmup_seconds"] = timed(
            lambda: torch.linalg.cholesky(
                torch.eye(32, dtype=torch.float64, device="cuda")
            )
        )
        problem = build_problem_from_config(Path("sdsc_resume_config.toml"))
        x = torch.tensor(
            json.loads(Path(__file__).with_name("designs.json").read_text())["X"],
            dtype=torch.float64,
        )
        shapes, rpms, tips = problem.decode_design_variables(x)
        for design, (shape, rpm, tip) in enumerate(
            zip(shapes, rpms, tips, strict=True)
        ):
            propeller = Propeller(
                geometry=problem._generate_blade_dict(shape, rpm, tip),
                environment=problem.environment,
                simulation=problem.simulation,
            )
            _, cases, _ = problem._select_rpm_for_thrust(propeller)
            pressure, pressure_x, _ = surface_pressure_batch(
                BladeStressCalculator(propeller),
                [(case, *case.operating_points[0]) for case in cases],
            )
            reference = None
            for repeat in range(args.repeats):
                order = ["cpu", "cuda:0"] if repeat % 2 == 0 else ["cuda:0", "cpu"]
                outputs = {}
                for device in order:
                    calculator = BladeStressCalculator(propeller)

                    def run(calculator=calculator, device=device):
                        return calculator.compute_enriched_stress_batch(
                            problem.material_density,
                            cases,
                            problem.youngs_modulus,
                            problem.poisson_ratio,
                            pressure=pressure,
                            pressure_x=pressure_x,
                            recovery_device="cuda:0",
                            solve_device=device,
                            recover_displacement=False,
                        )

                    torch.cuda.reset_peak_memory_stats()
                    memory_before = torch.cuda.memory_allocated()
                    result, cold = timed(run)
                    peak_extra = torch.cuda.max_memory_allocated() - memory_before
                    model = calculator._enriched_model_cache[1]
                    inputs = pressure.reshape(len(cases), -1).T
                    coefficients = (
                        problem.material_density
                        * (
                            np.array([case.operating_points[0][0] for case in cases])
                            * 2
                            * np.pi
                            / 60
                        )
                        ** 2
                    )
                    force = (
                        model.body_load[:, None] * coefficients[None, :]
                        + model.pressure_map @ inputs
                    )
                    rhs = model.scaling[:, None] * force[model.fixed :]
                    factor_solve = []
                    for _ in range(args.warm_repeats):
                        _, seconds = timed(lambda model=model: model.factor.solve(rhs))
                        factor_solve.append(seconds)
                    warm = []
                    for _ in range(args.warm_repeats):
                        _, seconds = timed(run)
                        warm.append(seconds)
                    row = dict(
                        design=design,
                        repeat=repeat,
                        solve_device=device,
                        free_dofs=model.k.shape[0],
                        matrix_nonzeros=model.k.nnz,
                        cold_total_seconds=cold,
                        warm_total_seconds=warm,
                        linear_solve_seconds=factor_solve,
                        peak_extra_cuda_bytes=peak_extra,
                        max_relative_residual=max(
                            r.metrics["relative_residual"] for r in result
                        ),
                        reported_solve_device=result[0].metrics["stress_solve_device"],
                    )
                    report["measurements"].append(row)
                    outputs[device] = result
                    print(
                        design,
                        repeat + 1,
                        device,
                        "cold",
                        round(cold, 4),
                        "warm",
                        round(statistics.median(warm), 4),
                        "solve",
                        round(statistics.median(factor_solve), 6),
                        flush=True,
                    )
                    del model, calculator, run
                if reference is None:
                    reference = outputs["cpu"]
                report["field_comparisons"].append(
                    dict(
                        design=design,
                        repeat=repeat,
                        comparisons=compare(reference, outputs["cuda:0"]),
                    )
                )
                args.output.write_text(json.dumps(report, indent=2) + "\n")
        report["summary"] = {}
        for device in ["cpu", "cuda:0"]:
            rows = [r for r in report["measurements"] if r["solve_device"] == device]
            report["summary"][device] = dict(
                cold_median_seconds=statistics.median(
                    r["cold_total_seconds"] for r in rows
                ),
                warm_median_seconds=statistics.median(
                    t for r in rows for t in r["warm_total_seconds"]
                ),
                linear_solve_median_seconds=statistics.median(
                    t for r in rows for t in r["linear_solve_seconds"]
                ),
                peak_extra_cuda_bytes=max(r["peak_extra_cuda_bytes"] for r in rows),
                max_relative_residual=max(r["max_relative_residual"] for r in rows),
            )
        report["gpu_after"] = gpu_state()
        report["complete"] = True
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
