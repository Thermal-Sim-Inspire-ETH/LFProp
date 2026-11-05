"""Paired evaluation timings for pressure reuse, stress assembly and raw NF reuse."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import random
import statistics
from contextlib import ExitStack
from pathlib import Path
from threading import Lock
from unittest.mock import patch

import neuralfoil as nf
import numpy as np
import torch
from benchmark import _evaluate
from threadpoolctl import threadpool_limits

from LFProp.Analyze import _structural_pressure, enriched
from LFProp.Analyze._aerodynamic_cache import SectionAerodynamicCache
from LFProp.Optimize.common.launcher import build_problem_from_config


def public_evaluator(self, airfoil, **kwargs):
    return airfoil.get_aero_from_neuralfoil(**kwargs)


def baseline_assembly():
    bundle = json.loads(
        Path(__file__).with_name("stress_assembly_before_reuse.json").read_text()
    )
    node = ast.parse(bundle["method"]).body[0]
    namespace = {}
    exec(
        compile(
            ast.Module(body=[node], type_ignores=[]), "<baseline assembly>", "exec"
        ),
        enriched.__dict__,
        namespace,
    )
    return namespace["_assemble"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("sdsc_resume_config.toml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["baseline", "pressure", "stress", "mach", "combined"],
    )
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
        modes = args.modes or ["baseline", "pressure", "stress", "mach", "combined"]
        if "baseline" not in modes:
            parser.error("--modes must include baseline for comparisons")
        report = dict(
            config=str(args.config),
            observers=problem.n_downward_hemisphere_observers,
            timesteps=problem.simulation.n_timesteps,
            torch_threads=torch.get_num_threads(),
            polar_workers=problem.bemt_polar_workers,
            samples={mode: [] for mode in modes},
            source_sha256={
                str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(Path("src/LFProp").rglob("*.py"))
            },
        )
        original_query = nf.get_aero_from_kulfan_parameters
        assembly = baseline_assembly()
        rng = random.Random(20261104)
        for repeat in range(args.repeats):
            order = modes.copy()
            rng.shuffle(order)
            for mode in order:
                counts = dict(network_queries=0, network_cases=0)
                lock = Lock()

                def query(*args, **kwargs):
                    with lock:
                        counts["network_queries"] += 1
                        counts["network_cases"] += int(
                            np.size(
                                kwargs.get("alpha", args[1] if len(args) > 1 else 0)
                            )
                        )
                    return original_query(*args, **kwargs)

                with ExitStack() as stack:
                    if mode not in ("pressure", "combined"):
                        stack.enter_context(
                            patch.object(
                                _structural_pressure,
                                "_saved_boundary_layer",
                                lambda *args: None,
                            )
                        )
                    if mode not in ("stress", "combined"):
                        stack.enter_context(
                            patch.object(enriched, "_quadrature", enriched.leg.leggauss)
                        )
                        stack.enter_context(
                            patch.object(
                                enriched.EnrichedBladeModel, "_assemble", assembly
                            )
                        )
                    if mode not in ("mach", "combined"):
                        stack.enter_context(
                            patch.object(
                                SectionAerodynamicCache,
                                "_evaluate_prepared",
                                public_evaluator,
                            )
                        )
                    stack.enter_context(
                        patch.object(nf, "get_aero_from_kulfan_parameters", query)
                    )
                    sample = _evaluate(problem, designs, "combined")
                sample.update(counts)
                assert np.all(np.asarray(sample["output"])[:, 2] <= 1e-10)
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
                sample["max_rpm_difference"] = float(
                    np.max(
                        np.abs(
                            np.asarray(sample["condition_rpms"])
                            - reference["condition_rpms"]
                        )
                    )
                )
                sample["max_absolute_output_difference"] = float(
                    np.max(np.abs(np.asarray(sample["output"]) - reference["output"]))
                )
                np.testing.assert_allclose(
                    sample["condition_rpms"],
                    reference["condition_rpms"],
                    rtol=0,
                    atol=1e-5,
                )
                np.testing.assert_allclose(
                    sample["output"], reference["output"], rtol=1e-7, atol=1e-9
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
