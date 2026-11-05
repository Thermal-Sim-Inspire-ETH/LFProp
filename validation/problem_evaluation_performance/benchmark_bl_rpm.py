"""Paired timings for exact-state boundary-layer batches and RPM interpolation."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
from contextlib import ExitStack
from pathlib import Path
from threading import Lock
from unittest.mock import patch

import numpy as np
import torch
from benchmark import _evaluate
from threadpoolctl import threadpool_limits

from LFProp.Analyze._aerodynamic_cache import SectionAerodynamicCache
from LFProp.Analyze.aerodynamics import BEMT
from LFProp.Optimize.common.launcher import build_problem_from_config


def bisection(self, lower, upper, lower_margin, upper_margin, evaluate):
    for _ in range(self.rpm_search_max_iterations):
        if upper - lower <= self.rpm_search_tolerance:
            break
        midpoint = 0.5 * (lower + upper)
        if evaluate(midpoint) >= 0:
            upper = midpoint
        else:
            lower = midpoint
    return upper


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("sdsc_resume_config.toml"))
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
        modes = ["baseline", "boundary_batch", "rpm_search", "combined"]
        report = dict(
            config=str(args.config),
            observers=problem.n_downward_hemisphere_observers,
            timesteps=problem.simulation.n_timesteps,
            rpm_tolerance=problem.rpm_search_tolerance,
            torch_threads=torch.get_num_threads(),
            polar_workers=problem.bemt_polar_workers,
            samples={mode: [] for mode in modes},
            source_sha256={
                str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(Path("src/LFProp").rglob("*.py"))
            },
        )
        original_init = BEMT.__init__
        original_batch = SectionAerodynamicCache.query_batch
        rng = random.Random(20261104)
        for repeat in range(args.repeats):
            order = modes.copy()
            rng.shuffle(order)
            for mode in order:
                counts = dict(
                    load_only_bemts=0,
                    full_bemts=0,
                    boundary_batches=0,
                    boundary_states=0,
                )
                lock = Lock()

                def init(self, *args, **kwargs):
                    key = (
                        "full_bemts"
                        if kwargs.get("calculate_boundary_layer", True)
                        else "load_only_bemts"
                    )
                    with lock:
                        counts[key] += 1
                    original_init(self, *args, **kwargs)

                def query_batch(caches, **kwargs):
                    with lock:
                        counts["boundary_batches"] += 1
                        counts["boundary_states"] += len(caches)
                    return original_batch(caches, **kwargs)

                with ExitStack() as stack:
                    if mode in ("baseline", "rpm_search"):
                        stack.enter_context(
                            patch.object(
                                BEMT, "_preload_boundary_layers", lambda *args: None
                            )
                        )
                    if mode in ("baseline", "boundary_batch"):
                        stack.enter_context(
                            patch.object(
                                problem,
                                "_refine_rpm_bracket",
                                bisection.__get__(problem),
                            )
                        )
                    stack.enter_context(patch.object(BEMT, "__init__", init))
                    stack.enter_context(
                        patch.object(
                            SectionAerodynamicCache,
                            "query_batch",
                            staticmethod(query_batch),
                        )
                    )
                    sample = _evaluate(problem, designs, "combined")
                sample.update(counts)
                assert np.all(np.asarray(sample["output"])[:, 2] <= 1e-10), (
                    "Thrust feasibility lost"
                )
                report["samples"][mode].append(sample)
                args.output.write_text(json.dumps(report, indent=2) + "\n")
                print(
                    mode,
                    repeat + 1,
                    round(sample["seconds"], 3),
                    sample["counts"],
                    counts,
                    flush=True,
                )
        reference = report["samples"]["baseline"][0]
        for mode, rows in report["samples"].items():
            for sample in rows:
                delta = np.abs(
                    np.asarray(sample["condition_rpms"]) - reference["condition_rpms"]
                )
                sample["max_rpm_difference"] = float(np.max(delta))
                sample["objective_constraint_difference"] = (
                    np.asarray(sample["output"]) - reference["output"]
                ).tolist()
                assert np.max(delta) <= problem.rpm_search_tolerance + 1e-8
                if mode in ("baseline", "boundary_batch"):
                    np.testing.assert_array_equal(
                        sample["condition_rpms"], reference["condition_rpms"]
                    )
                    np.testing.assert_allclose(
                        sample["output"], reference["output"], rtol=1e-6, atol=1e-8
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
