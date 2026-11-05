"""Compare follow-up optimizations against the cached eight-observer evaluator.

The scalar scan below is the production implementation before this study,
including signed-flow recovery and physical root validation. The control retains
all existing airfoil/polar caches and uses the same current solver everywhere
except scan evaluation and unnecessary worker-pool creation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
from contextlib import ExitStack, contextmanager
from pathlib import Path
from threading import Lock
from unittest.mock import patch

import numpy as np
import numpy.typing as npt
import scipy.optimize
import torch
from benchmark import _evaluate
from threadpoolctl import threadpool_limits

from LFProp.Analyze import aerodynamics, section
from LFProp.Analyze.angles import wrap_radians
from LFProp.Analyze.section import SectionForces
from LFProp.Optimize.common.launcher import build_problem_from_config


def _scalar_scan(self, phi_grid: npt.NDArray[np.float64]) -> list[float]:
    """Bracket genuine residual zeros, rejecting poles and failed solves."""
    residual = np.asarray([self._safe_residual(phi) for phi in phi_grid])
    roots: list[float] = []
    for lower, upper, f_lower, f_upper in zip(
        phi_grid[:-1], phi_grid[1:], residual[:-1], residual[1:], strict=True
    ):
        if not np.isfinite(f_lower) or not np.isfinite(f_upper):
            continue
        if f_lower == 0.0:
            root = float(lower)
        elif f_lower * f_upper < 0.0:
            try:
                result = scipy.optimize.root_scalar(
                    self.residual_function,
                    method="brentq",
                    xtol=1e-12,
                    bracket=[lower, upper],
                )
            except (ValueError, RuntimeError, ArithmeticError):
                continue
            if not result.converged:
                continue
            root = float(result.root)
        else:
            continue
        root_residual = self._safe_residual(root)
        if not np.isfinite(root_residual) or abs(root_residual) > 1e-7:
            continue
        *_, axial, tangential = self.section_parameters(root)
        if (
            not np.isfinite(axial)
            or not np.isfinite(tangential)
            or tangential <= 0.0
            or abs(wrap_radians(np.arctan2(axial, tangential) - root)) > 1e-7
        ):
            continue
        if not roots or abs(root - roots[-1]) > 1e-6:
            roots.append(root)
    return roots


@contextmanager
def _variant(mode):
    pool_count = [0]
    lock = Lock()
    original_pool = aerodynamics.ThreadPoolExecutor

    def counted_pool(*args, **kwargs):
        with lock:
            pool_count[0] += 1
        return original_pool(*args, **kwargs)

    with ExitStack() as stack:
        stack.enter_context(
            patch.object(aerodynamics, "ThreadPoolExecutor", counted_pool)
        )
        if mode in {"baseline", "cached_pool"}:
            stack.enter_context(
                patch.object(SectionForces, "_scan_inflow_grid", _scalar_scan)
            )
        if mode in {"baseline", "vector_scan"}:
            stack.enter_context(
                patch.object(
                    aerodynamics.BEMT,
                    "_polar_tables_cached",
                    staticmethod(lambda sections: False),
                )
            )
        yield pool_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("optimization_config.toml"))
    parser.add_argument(
        "--designs", type=Path, default=Path(__file__).with_name("designs.json")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--torch-threads", type=int, default=8)
    parser.add_argument("--blas-threads", type=int, default=1)
    parser.add_argument("--polar-workers", type=int)
    parser.add_argument("--bemt-workers", type=int)
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["baseline", "vector_scan", "cached_pool", "combined"],
        default=["baseline", "vector_scan", "cached_pool", "combined"],
    )
    args = parser.parse_args()
    if min(args.repeats, args.torch_threads, args.blas_threads) < 1:
        parser.error("Repeat and thread counts must be positive.")
    if any(
        workers is not None and workers < 1
        for workers in (args.polar_workers, args.bemt_workers)
    ):
        parser.error("BEMT worker counts must be positive.")
    with threadpool_limits(limits=args.blas_threads, user_api="blas"):
        problem = build_problem_from_config(args.config)
        torch.set_num_threads(args.torch_threads)
        if args.polar_workers is not None:
            problem.bemt_polar_workers = args.polar_workers
        if args.bemt_workers is not None:
            problem.bemt_workers = args.bemt_workers
        designs = torch.tensor(
            json.loads(args.designs.read_text())["X"], dtype=torch.float64
        )
        report = {
            "config": str(args.config),
            "designs": str(args.designs),
            "observers": problem.n_downward_hemisphere_observers,
            "torch_threads": torch.get_num_threads(),
            "blas_threads": args.blas_threads,
            "polar_workers": problem.bemt_polar_workers,
            "bemt_workers": problem.bemt_workers,
            "source_sha256": {
                str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in [
                    Path(aerodynamics.__file__),
                    Path(section.__file__),
                    Path(section.__file__).with_name("_bemt_physics.py"),
                ]
            },
            "samples": {mode: [] for mode in args.modes},
        }
        reference = None
        rng = random.Random(20261104)
        for repeat in range(args.repeats):
            order = list(args.modes)
            rng.shuffle(order)
            for mode in order:
                with _variant(mode) as pool_count:
                    sample = _evaluate(problem, designs, "combined")
                sample["polar_pools_created"] = pool_count[0]
                if reference is None:
                    reference = sample
                actual = np.asarray(sample["output"])
                expected = np.asarray(reference["output"])
                np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
                np.testing.assert_array_equal(
                    sample["condition_rpms"], reference["condition_rpms"]
                )
                sample["max_absolute_output_difference"] = float(
                    np.max(np.abs(actual - expected))
                )
                report["samples"][mode].append(sample)
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(report, indent=2) + "\n")
                print(
                    f"{mode} repeat {repeat + 1}: {sample['seconds']:.4f} s; pools {pool_count[0]}; max difference {sample['max_absolute_output_difference']:.3g}",
                    flush=True,
                )
        report["median_seconds"] = {
            mode: statistics.median(s["seconds"] for s in samples)
            for mode, samples in report["samples"].items()
        }
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report["median_seconds"], indent=2), flush=True)


if __name__ == "__main__":
    main()
