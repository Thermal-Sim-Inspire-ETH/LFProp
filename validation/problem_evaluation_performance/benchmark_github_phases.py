"""Time an evaluator revision against the same inputs and beam-stress settings.

Use a separate process with PYTHONPATH pointing to the revision's src directory.
The baseline selection constructs full BEMTs for every RPM trial; their selected
instances are assigned to the BEMT phase, while discarded trials count as search.
"""

import argparse
import json
import statistics
import time
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from LFProp.Analyze.aerodynamics import BEMT
from LFProp.Analyze.stress import BladeStressCalculator

try:
    from LFProp.Optimize.common.launcher import build_problem_from_config
except ImportError:
    from LFProp.Optimize.launcher import build_problem_from_config


def measure(problem, designs):
    times = defaultdict(float)
    calls = []
    active = [False]
    events = []
    original_bemt = BEMT.__init__

    def bemt_init(self, *args, **kwargs):
        start = time.perf_counter()
        try:
            return original_bemt(self, *args, **kwargs)
        finally:
            if active[0]:
                calls.append((self, time.perf_counter() - start))

    original_select = problem._select_rpm_for_thrust

    def select(*args, **kwargs):
        calls.clear()
        active[0] = True
        start = time.perf_counter()
        try:
            result = original_select(*args, **kwargs)
            elapsed = time.perf_counter() - start
            selected = {id(obj) for obj in result[1]}
            final = sum(t for obj, t in calls if id(obj) in selected)
            times["bemt"] += final
            times["rpm_search"] += elapsed - final
            times["bemt_calls"] += len(calls)
            return result
        finally:
            active[0] = False

    def timed(name, original):
        def run(*args, **kwargs):
            start = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                times[name] += time.perf_counter() - start

        return run

    with ExitStack() as stack:
        stack.enter_context(patch.object(BEMT, "__init__", bemt_init))
        stack.enter_context(patch.object(problem, "_select_rpm_for_thrust", select))
        for method, name in [
            ("_generate_blade_dict", "geometry"),
            ("_evaluate_acoustic_batch", "acoustics_including_stress"),
        ]:
            stack.enter_context(
                patch.object(problem, method, timed(name, getattr(problem, method)))
            )
        if hasattr(problem, "_compute_stress_batch"):
            stack.enter_context(
                patch.object(
                    problem,
                    "_compute_stress_batch",
                    timed("stress", problem._compute_stress_batch),
                )
            )
        else:
            original = BladeStressCalculator.compute_full_stress
            stack.enter_context(
                patch.object(
                    BladeStressCalculator,
                    "compute_full_stress",
                    timed("stress", original),
                )
            )
        stack.enter_context(patch.object(problem, "candidate_callback", events.append))
        with torch.no_grad():
            start = time.perf_counter()
            output = problem(designs).detach().cpu().numpy()
            elapsed = time.perf_counter() - start
    errors = [event.error for event in events if event.error is not None]
    if errors or not np.isfinite(output).all():
        raise RuntimeError(f"Candidate errors: {errors}; output: {output}")
    times["acoustics"] = times.pop("acoustics_including_stress") - times["stress"]
    return {
        "seconds": elapsed,
        "phases": dict(times),
        "output": output.tolist(),
        "design_rpms": np.asarray(problem.last_design_rpms).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--designs", default="validation/problem_evaluation_performance/designs.json"
    )
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(8)
    with threadpool_limits(1, user_api="blas"):
        start = time.perf_counter()
        problem = build_problem_from_config(args.config)
        print("calibration seconds", time.perf_counter() - start, flush=True)
        designs = torch.tensor(
            json.loads(Path(args.designs).read_text())["X"], dtype=torch.float64
        )
        report = {
            "config": args.config,
            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
            "candidates": len(designs),
            "torch_threads": 8,
            "blas_threads": 1,
            "samples": [],
        }
        for i in range(args.repeats):
            sample = measure(problem, designs)
            report["samples"].append(sample)
            Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
            print("repeat", i + 1, sample["seconds"], sample["phases"], flush=True)
        report["medians"] = {
            "total": statistics.median(x["seconds"] for x in report["samples"])
        }
        for key in report["samples"][0]["phases"]:
            report["medians"][key] = statistics.median(
                x["phases"][key] for x in report["samples"]
            )
        Path(args.output).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
