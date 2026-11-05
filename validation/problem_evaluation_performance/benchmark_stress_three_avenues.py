"""Compare complete stress fields and cold preparations against saved baseline."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from contextlib import ExitStack
from dataclasses import fields
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from benchmark_three_avenues import baseline_functions
from threadpoolctl import threadpool_limits

from LFProp import Propeller
from LFProp.Analyze import enriched
from LFProp.Analyze._structural_pressure import surface_pressure_batch
from LFProp.Analyze.stress import BladeStressCalculator
from LFProp.Optimize.common.launcher import build_problem_from_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("sdsc_resume_config.toml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=4)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    baseline = baseline_functions()
    report = dict(
        config=str(args.config), repeats=args.repeats, recovery_device="cpu", results=[]
    )
    with threadpool_limits(1, user_api="blas"):
        problem = build_problem_from_config(args.config)
        designs = torch.tensor(
            json.loads(Path(__file__).with_name("designs.json").read_text())["X"],
            dtype=torch.float64,
        )
        shapes, rpms, tips = problem.decode_design_variables(designs)
        for index, (shape, rpm, tip) in enumerate(zip(shapes, rpms, tips, strict=True)):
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
            entry = dict(
                design=index,
                samples={"baseline": [], "optimized": []},
                field_differences=[],
            )
            reference = None
            for repeat in range(args.repeats):
                for mode in (
                    ["baseline", "optimized"]
                    if repeat % 2 == 0
                    else ["optimized", "baseline"]
                ):
                    calculator = BladeStressCalculator(propeller)
                    with ExitStack() as stack:
                        if mode == "baseline":
                            for name in ("_section", "_assemble", "_pressure_section"):
                                stack.enter_context(
                                    patch.object(
                                        enriched.EnrichedBladeModel,
                                        name,
                                        baseline[name],
                                    )
                                )
                            stack.enter_context(
                                patch.object(enriched, "_basis", baseline["_basis"])
                            )
                        start = time.perf_counter()
                        result = calculator.compute_enriched_stress_batch(
                            problem.material_density,
                            cases,
                            problem.youngs_modulus,
                            problem.poisson_ratio,
                            pressure=pressure,
                            pressure_x=pressure_x,
                            recovery_device="cpu",
                            recover_displacement=True,
                        )
                        elapsed = time.perf_counter() - start
                    preparation = calculator._enriched_model_cache[
                        1
                    ].preparation_seconds
                    entry["samples"][mode].append(
                        dict(seconds=elapsed, preparation_seconds=preparation)
                    )
                    if reference is None:
                        reference = result
                    for condition, (before, after) in enumerate(
                        zip(reference, result, strict=True)
                    ):
                        for field in fields(before):
                            if field.name == "metrics":
                                continue
                            a, b = (
                                getattr(before, field.name),
                                getattr(after, field.name),
                            )
                            if a is None:
                                assert b is None
                                continue
                            a, b = np.asarray(a), np.asarray(b)
                            peak = float(np.max(np.abs(a)))
                            np.testing.assert_allclose(
                                b,
                                a,
                                rtol=1e-7,
                                atol=1e-9 * max(peak, 1e-10),
                                err_msg=field.name,
                            )
                            error = float(np.max(np.abs(b - a))) / max(peak, 1e-30)
                            entry["field_differences"].append(
                                dict(
                                    mode=mode,
                                    repeat=repeat,
                                    condition=condition,
                                    field=field.name,
                                    relative_to_peak=error,
                                )
                            )
                    print(index, mode, repeat + 1, f"{elapsed:.3f}s", flush=True)
            entry["median_seconds"] = {
                mode: statistics.median(s["seconds"] for s in rows)
                for mode, rows in entry["samples"].items()
            }
            report["results"].append(entry)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
    report["complete"] = True
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
