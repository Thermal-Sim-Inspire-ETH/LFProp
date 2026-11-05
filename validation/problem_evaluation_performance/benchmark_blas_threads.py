"""Measure BLAS oversubscription with the production problem evaluator.

Model loading/reference calibration is excluded. All samples construct fresh
candidate geometries and caches. Thread counts change only between complete
population evaluations, never inside concurrent candidate/polar workers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import statistics
from pathlib import Path

import numpy as np
import torch
from benchmark import _evaluate
from threadpoolctl import threadpool_info, threadpool_limits

from LFProp.Optimize.common.launcher import build_problem_from_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("sdsc_resume_config.toml"))
    parser.add_argument(
        "--designs", type=Path, default=Path(__file__).with_name("designs.json")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--threads",
        type=int,
        nargs="+",
        help="BLAS threads per worker; defaults to inherited limits versus one.",
    )
    args = parser.parse_args()
    inherited_pools = threadpool_info()
    inherited_threads = [
        pool["num_threads"] for pool in inherited_pools if pool["user_api"] == "blas"
    ]
    threads = list(
        dict.fromkeys(args.threads or [max(inherited_threads, default=1), 1])
    )
    if args.repeats < 1 or any(count < 1 for count in threads):
        parser.error("Repeat and thread counts must be positive.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Use the production default for setup. Explicit contexts below emulate
    # the pre-change inherited limits without disabling any other optimization.
    problem = build_problem_from_config(args.config)
    designs = torch.tensor(
        json.loads(args.designs.read_text())["X"], dtype=torch.float64
    )
    report = {
        "config": str(args.config),
        "config_text": args.config.read_text(),
        "designs": str(args.designs),
        "inherited_threadpools": inherited_pools,
        "configured_threadpools": threadpool_info(),
        "observers": problem.n_downward_hemisphere_observers,
        "timesteps": problem.simulation.n_timesteps,
        "torch_threads": torch.get_num_threads(),
        "polar_workers": problem.bemt_polar_workers,
        "bemt_workers": problem.bemt_workers,
        "candidates_per_sample": len(designs),
        "load_average_at_start": os.getloadavg(),
        "source_sha256": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(Path("src/LFProp").rglob("*.py"))
        },
        "samples": {str(count): [] for count in threads},
    }
    reference = None
    order = threads.copy()
    random.Random(20261105).shuffle(order)
    for repeat in range(args.repeats):
        # Adjacent pairs alternate which setting runs first.
        for count in order if repeat % 2 == 0 else reversed(order):
            print(f"BLAS threads {count}, repeat {repeat + 1}", flush=True)
            with threadpool_limits(limits=count, user_api="blas"):
                pools = threadpool_info()
                sample = _evaluate(problem, designs, "combined")
            sample["threadpools"] = pools
            if reference is None:
                reference = sample
            for field in ("output", "condition_rpms"):
                actual, expected = (
                    np.asarray(value[field]) for value in (sample, reference)
                )
                tolerance = dict(rtol=1e-6, atol=1e-8)
                if field == "condition_rpms":
                    tolerance = dict(rtol=0, atol=1e-6)
                np.testing.assert_allclose(actual, expected, **tolerance)
                sample[f"max_absolute_{field}_difference"] = float(
                    np.max(np.abs(actual - expected))
                )
            report["samples"][str(count)].append(sample)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            print(f"{count} threads: {sample['seconds']:.3f} s", flush=True)
    report["median_seconds"] = {
        count: statistics.median(sample["seconds"] for sample in samples)
        for count, samples in report["samples"].items()
    }
    report["total_seconds"] = {
        count: sum(sample["seconds"] for sample in samples)
        for count, samples in report["samples"].items()
    }
    report["complete"] = True
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["median_seconds"], indent=2), flush=True)


if __name__ == "__main__":
    main()
