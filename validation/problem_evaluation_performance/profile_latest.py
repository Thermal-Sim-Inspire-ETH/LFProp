"""Time production evaluation and profile one candidate without worker threads.

Setup/reference calibration is timed separately. Throughput samples use the
configured worker counts; the detailed cProfile run uses one BEMT/polar worker
because cProfile does not capture Python calls in other threads.
"""

from __future__ import annotations

import argparse
import cProfile
import hashlib
import json
import os
import pstats
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from benchmark import _evaluate
from threadpoolctl import threadpool_limits

from LFProp.Optimize.common.launcher import build_problem_from_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("optimization_config.toml"))
    parser.add_argument(
        "--designs", type=Path, default=Path(__file__).with_name("designs.json")
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--reuse-timings",
        action="store_true",
        help="Reuse saved timings when configuration and source hashes match.",
    )
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1, user_api="blas"):
        start = time.perf_counter()
        problem = build_problem_from_config(args.config)
        setup_seconds = time.perf_counter() - start
        designs = torch.tensor(
            json.loads(args.designs.read_text())["X"], dtype=torch.float64
        )
        report = {
            "config": str(args.config),
            "config_text": args.config.read_text(),
            "observers": problem.n_downward_hemisphere_observers,
            "timesteps": problem.simulation.n_timesteps,
            "torch_threads": torch.get_num_threads(),
            "blas_threads": 1,
            "polar_workers": problem.bemt_polar_workers,
            "bemt_workers": problem.bemt_workers,
            "acoustic_batch_size": problem.acoustic_batch_size,
            "candidates_per_sample": len(designs),
            "setup_and_reference_calibration_seconds": setup_seconds,
            "load_average_at_start": os.getloadavg(),
            "source_sha256": {
                str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(Path("src/LFProp").rglob("*.py"))
            },
            "samples": [],
        }
        reference = None
        if args.reuse_timings:
            previous = json.loads(args.output.read_text())
            for key in ("config_text", "source_sha256", "candidates_per_sample"):
                if previous[key] != report[key]:
                    raise ValueError(f"Saved timings differ in {key}")
            report = previous
            reference = report["samples"][0]
        for repeat in range(0 if args.reuse_timings else args.repeats):
            sample = _evaluate(problem, designs, "combined")
            if reference is None:
                reference = sample
            for field in ("output", "condition_rpms"):
                x, y = (
                    np.asarray(s[field], dtype=np.float64) for s in (sample, reference)
                )
                assert x.shape == y.shape and x.tobytes() == y.tobytes(), field
            report["samples"].append(sample)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            print(
                f"Repeat {repeat + 1}/{args.repeats}: {sample['seconds']:.3f} s; stages={sample['stages_seconds']}",
                flush=True,
            )
        report["median_seconds"] = statistics.median(
            s["seconds"] for s in report["samples"]
        )
        report["median_seconds_per_candidate"] = report["median_seconds"] / len(designs)
        report["median_stages_seconds"] = {
            key: statistics.median(
                s["stages_seconds"].get(key, 0) for s in report["samples"]
            )
            for key in reference["stages_seconds"]
        }
        representative = min(
            report["samples"],
            key=lambda sample: abs(sample["seconds"] - report["median_seconds"]),
        )
        stages = representative["stages_seconds"]
        report["representative_median_run"] = {
            "seconds": representative["seconds"],
            "bemt_rpm_search_seconds": stages["_select_rpm_for_thrust"],
            "stress_seconds": stages["_compute_stress_batch"],
            "acoustics_excluding_nested_stress_seconds": (
                stages["_evaluate_acoustic_batch"] - stages["_compute_stress_batch"]
            ),
            "geometry_seconds": stages["_generate_blade_dict"],
        }
        problem.bemt_polar_workers = 1
        problem.bemt_workers = 1
        profiler = cProfile.Profile()
        with torch.no_grad():
            profiler.enable()
            profiled_output = problem(designs[:1]).detach().cpu().numpy()
            profiler.disable()
        # Scalar and batched acoustics differ slightly under float32 reduction.
        expected = np.asarray(reference["output"])[:1]
        np.testing.assert_allclose(profiled_output, expected, rtol=1e-6, atol=1e-8)
        report["profile_max_absolute_output_difference"] = float(
            np.max(np.abs(profiled_output - expected))
        )
        profiler.dump_stats(str(args.output.with_suffix(".prof")))
        stats = pstats.Stats(profiler)
        functions = [
            dict(
                file=file,
                line=line,
                function=name,
                primitive_calls=primitive,
                calls=calls,
                own_seconds=own,
                cumulative_seconds=cumulative,
            )
            for (file, line, name), (
                primitive,
                calls,
                own,
                cumulative,
                _,
            ) in stats.stats.items()
        ]
        functions.sort(key=lambda row: row["cumulative_seconds"], reverse=True)
        report["single_worker_profile"] = {
            "note": "One candidate, one polar worker and one BEMT worker. Includes profiling overhead; excludes setup. Cumulative function times overlap.",
            "total_seconds": stats.total_tt,
            "functions": functions,
        }
        report["complete"] = True
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(
            f"Median: {report['median_seconds']:.3f} s / {len(designs)} candidates; profile {stats.total_tt:.3f} s",
            flush=True,
        )


if __name__ == "__main__":
    main()
