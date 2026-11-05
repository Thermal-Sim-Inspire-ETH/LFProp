"""Paired production evaluation timings with/without per-airfoil polar batching."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from benchmark import _evaluate
from threadpoolctl import threadpool_limits

from LFProp.Analyze.aerodynamics import BEMT
from LFProp.Optimize.common.launcher import build_problem_from_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("optimization_config.toml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1, user_api="blas"):
        problem = build_problem_from_config(args.config)
        designs = torch.tensor(
            json.loads(Path(__file__).with_name("designs.json").read_text())["X"],
            dtype=torch.float64,
        )
        report = dict(
            config=str(args.config),
            observers=problem.n_downward_hemisphere_observers,
            timesteps=problem.simulation.n_timesteps,
            torch_threads=torch.get_num_threads(),
            polar_workers=problem.bemt_polar_workers,
            bemt_workers=problem.bemt_workers,
            samples={"baseline": [], "batched": []},
            source_sha256={
                str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(Path("src/LFProp").rglob("*.py"))
            },
        )
        reference = None
        rng = random.Random(20261104)
        for repeat in range(args.repeats):
            modes = ["baseline", "batched"]
            rng.shuffle(modes)
            for mode in modes:
                control = (
                    patch.object(BEMT, "_preload_operating_polars", lambda *args: None)
                    if mode == "baseline"
                    else nullcontext()
                )
                with control:
                    sample = _evaluate(problem, designs, "combined")
                if reference is None:
                    reference = sample
                np.testing.assert_allclose(
                    sample["output"], reference["output"], rtol=1e-7, atol=1e-9
                )
                np.testing.assert_array_equal(
                    sample["condition_rpms"], reference["condition_rpms"]
                )
                sample["max_absolute_output_difference"] = float(
                    np.max(np.abs(np.asarray(sample["output"]) - reference["output"]))
                )
                report["samples"][mode].append(sample)
                args.output.write_text(json.dumps(report, indent=2) + "\n")
                print(
                    mode,
                    repeat + 1,
                    sample["seconds"],
                    sample["counts"],
                    "max difference",
                    sample["max_absolute_output_difference"],
                    flush=True,
                )
        report["median_seconds"] = {
            mode: statistics.median(s["seconds"] for s in rows)
            for mode, rows in report["samples"].items()
        }
        report["complete"] = True
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(report["median_seconds"], flush=True)


if __name__ == "__main__":
    main()
