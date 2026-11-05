"""Time final BEMTs with and without reuse of the same load-only trial roots."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from LFProp import Propeller
from LFProp.Analyze import BEMT, BEMTAerodynamicCache
from LFProp.Optimize.common.launcher import build_problem_from_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("sdsc_resume_config.toml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=6)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(1, user_api="blas"):
        problem = build_problem_from_config(args.config)
        designs = torch.tensor(
            json.loads(Path(__file__).with_name("designs.json").read_text())["X"],
            dtype=torch.float64,
        )
        shapes, rpms, tips = problem.decode_design_variables(designs)
        report = dict(config=str(args.config), repeats=args.repeats, results=[])
        for index, (shape, rpm, tip) in enumerate(zip(shapes, rpms, tips, strict=True)):
            propeller = Propeller(
                geometry=problem._generate_blade_dict(shape, rpm, tip),
                environment=problem.environment,
                simulation=problem.simulation,
            )
            selected, _, _ = problem._select_rpm_for_thrust(propeller)
            cache = BEMTAerodynamicCache("cpu")
            source = BEMT(
                propeller,
                rpm=selected,
                J=problem.advance_ratios,
                calculate_boundary_layer=False,
                polar_workers=problem.bemt_polar_workers,
                aerodynamic_cache=cache,
            )
            entry = dict(
                design=index, rpm=selected, samples={"baseline": [], "reused": []}
            )
            reference = None
            for repeat in range(args.repeats):
                for mode in (
                    ["baseline", "reused"]
                    if repeat % 2 == 0
                    else ["reused", "baseline"]
                ):
                    start = time.perf_counter()
                    bemts = [
                        BEMT(
                            propeller,
                            rpm=selected,
                            J=float(ratio),
                            polar_workers=problem.bemt_polar_workers,
                            aerodynamic_cache=cache,
                            _load_solution=source if mode == "reused" else None,
                        )
                        for ratio in problem.advance_ratios
                    ]
                    elapsed = time.perf_counter() - start
                    values = [
                        (case.solution_data.to_numpy(), case.performance.to_numpy())
                        for case in bemts
                    ]
                    if reference is None:
                        reference = values
                    for expected, actual in zip(reference, values, strict=True):
                        for a, b in zip(expected, actual, strict=True):
                            np.testing.assert_array_equal(a, b)
                    entry["samples"][mode].append(elapsed)
                    print(index, mode, repeat + 1, f"{elapsed:.4f}s", flush=True)
            entry["median_seconds"] = {
                mode: statistics.median(values)
                for mode, values in entry["samples"].items()
            }
            report["results"].append(entry)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
        report["complete"] = True
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
