"""Compare production aerodynamic caches with selectively disabled caches.

Temporary patches affect only this process. Every evaluation constructs fresh
candidate propellers, so caches start empty for each candidate on every run.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
from pathlib import Path
from threading import Lock
from unittest.mock import patch

import aerosandbox as asb
import numpy as np
import torch
from threadpoolctl import threadpool_info, threadpool_limits

from LFProp.Analyze._aerodynamic_cache import SectionAerodynamicCache
from LFProp.Analyze.section import SectionForces
from LFProp.Optimize.common.launcher import build_problem_from_config


@contextmanager
def _prototype(mode):
    share_tables = mode in {"polar_cache", "combined"}
    prepare_airfoils = mode in {"prepared_airfoils", "combined"}

    def raw_query(self, **kwargs):
        return self.airfoil.get_aero_from_neuralfoil(**kwargs)

    with ExitStack() as stack:
        if not share_tables:
            stack.enter_context(
                patch.object(
                    SectionAerodynamicCache,
                    "coefficient_tables",
                    lambda self, config: {},
                )
            )
        if not prepare_airfoils:
            stack.enter_context(
                patch.object(SectionAerodynamicCache, "query", raw_query)
            )
        yield


@contextmanager
def _measure(problem):
    lock = Lock()
    counts = Counter()
    stages = defaultdict(float)
    original_query = SectionForces._query_neuralfoil
    original_fit = asb.Airfoil.to_kulfan_airfoil

    def query(self, **kwargs):
        name = "polar_queries" if np.size(kwargs["alpha"]) > 1 else "bl_queries"
        with lock:
            counts[name] += 1
        return original_query(self, **kwargs)

    def fit(self, *args, **kwargs):
        with lock:
            counts["kulfan_fits"] += 1
        return original_fit(self, *args, **kwargs)

    def timed(name, original):
        def call(*args, **kwargs):
            start = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                with lock:
                    stages[name] += time.perf_counter() - start

        return call

    with ExitStack() as stack:
        stack.enter_context(patch.object(SectionForces, "_query_neuralfoil", query))
        stack.enter_context(patch.object(asb.Airfoil, "to_kulfan_airfoil", fit))
        for name in (
            "_generate_blade_dict",
            "_select_rpm_for_thrust",
            "_evaluate_acoustic_batch",
            "_evaluate_operating_point",
            "_compute_stress_batch",
        ):
            stack.enter_context(
                patch.object(problem, name, timed(name, getattr(problem, name)))
            )
        yield counts, stages


def _evaluate(problem, designs, mode):
    events = []
    with (
        patch.object(problem, "candidate_callback", events.append),
        _prototype(mode),
        _measure(problem) as (counts, stages),
        torch.no_grad(),
    ):
        start = time.perf_counter()
        output = problem(designs).detach().cpu().numpy()
        elapsed = time.perf_counter() - start
    errors = [event.error for event in events]
    if any(error is not None for error in errors):
        raise RuntimeError(f"Incomplete evaluation: {errors}")
    if not np.isfinite(output).all():
        raise RuntimeError("Nonfinite evaluator output.")
    return {
        "seconds": elapsed,
        "stages_seconds": dict(stages),
        "counts": dict(counts),
        "output": output.tolist(),
        "condition_rpms": problem.last_condition_rpms.tolist(),
        "errors": errors,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("optimization_config.toml"))
    parser.add_argument(
        "--designs", type=Path, required=True, help="JSON with an X array"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--torch-threads", type=int, default=8)
    parser.add_argument("--blas-threads", type=int, default=1)
    parser.add_argument("--observers", type=int)
    parser.add_argument("--timesteps", type=int)
    parser.add_argument("--polar-workers", type=int)
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("baseline", "polar_cache", "prepared_airfoils", "combined"),
        default=["baseline", "polar_cache", "prepared_airfoils", "combined"],
    )
    args = parser.parse_args()
    if args.repeats < 1 or args.torch_threads < 1 or args.blas_threads < 1:
        parser.error("Repeats and thread counts must be positive.")
    # Import here to keep the regular public config builder untouched.
    import tomllib

    from LFProp.Optimize.common.launcher import _build_configured_problem

    torch.set_num_threads(args.torch_threads)
    with threadpool_limits(limits=args.blas_threads, user_api="blas"):
        if args.observers is None and args.timesteps is None:
            problem = build_problem_from_config(args.config)
        else:
            with args.config.open("rb") as handle:
                config = tomllib.load(handle)
            if args.observers is not None:
                config["problem"]["n_downward_hemisphere_observers"] = args.observers
            if args.timesteps is not None:
                config["simulation"]["timesteps_per_revolution"] = args.timesteps
            problem = _build_configured_problem(config, args.config.resolve().parent)
        torch.set_num_threads(args.torch_threads)
        if args.polar_workers is not None:
            problem.bemt_polar_workers = args.polar_workers
        with args.designs.open() as handle:
            designs = torch.as_tensor(json.load(handle)["X"], dtype=torch.float64)
        if designs.ndim != 2 or designs.shape[1] != problem.dim:
            raise ValueError("Design array does not match the configured problem.")
        report = {
            "config": str(args.config),
            "designs": str(args.designs),
            "observers": problem.n_downward_hemisphere_observers,
            "timesteps": problem.simulation.timesteps_per_revolution,
            "polar_workers": problem.bemt_polar_workers,
            "bemt_workers": problem.bemt_workers,
            "acoustic_batch_size": problem.acoustic_batch_size,
            "torch_threads": torch.get_num_threads(),
            "threadpools": threadpool_info(),
            "samples": {mode: [] for mode in args.modes},
        }
        reference = None
        rng = random.Random(20261104)
        for repeat in range(args.repeats):
            order = list(args.modes)
            rng.shuffle(order)
            for mode in order:
                sample = _evaluate(problem, designs, mode)
                if reference is None:
                    reference = sample
                output = np.asarray(sample["output"])
                expected = np.asarray(reference["output"])
                np.testing.assert_allclose(output, expected, rtol=1e-12, atol=1e-12)
                np.testing.assert_array_equal(
                    sample["condition_rpms"], reference["condition_rpms"]
                )
                sample["max_absolute_output_difference"] = float(
                    np.max(np.abs(output - expected))
                )
                report["samples"][mode].append(sample)
                print(
                    f"{mode} repeat {repeat + 1}: {sample['seconds']:.4f} s; "
                    f"queries/fits {sample['counts']}",
                    flush=True,
                )
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(report, indent=2) + "\n")
        report["median_seconds"] = {
            mode: statistics.median(sample["seconds"] for sample in samples)
            for mode, samples in report["samples"].items()
        }
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report["median_seconds"], indent=2), flush=True)


if __name__ == "__main__":
    main()
