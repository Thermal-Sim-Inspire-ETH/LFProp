"""Compare GPU inference, final-root reuse and stress assembly independently."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import random
import statistics
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from benchmark import _evaluate
from threadpoolctl import threadpool_limits

from LFProp.Analyze import enriched
from LFProp.Optimize.common import problem as problem_module
from LFProp.Optimize.common.launcher import _build_configured_problem, _load_config


def baseline_functions():
    bundle = json.loads(
        Path(__file__).with_name("three_avenues_baseline.json").read_text()
    )
    result = {}
    for filename, namespace in (
        ("problem.py", problem_module.__dict__),
        ("enriched.py", enriched.__dict__),
    ):
        for name, source in bundle[filename]["functions"].items():
            node = ast.parse(source).body[0]
            result[name] = {}
            exec(
                compile(
                    ast.Module(body=[node], type_ignores=[]),
                    f"<baseline {filename}>",
                    "exec",
                ),
                namespace,
                result[name],
            )
            result[name] = result[name][name]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("sdsc_resume_config.toml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["baseline", "roots", "stress", "cuda", "combined"],
        default=["baseline", "roots", "stress", "cuda", "combined"],
    )
    args = parser.parse_args()
    if args.repeats < 1 or "baseline" not in args.modes:
        parser.error("Positive repeats and a baseline mode are required.")
    if (
        any(mode in args.modes for mode in ("cuda", "combined"))
        and not torch.cuda.is_available()
    ):
        parser.error(
            "CUDA is unavailable; use --modes baseline roots stress to benchmark CPU only."
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    baseline = baseline_functions()
    with threadpool_limits(1, user_api="blas"):
        config_path = args.config.resolve()
        config = _load_config(config_path)
        config["simulation"]["neuralfoil_device"] = "cpu"
        problem = _build_configured_problem(config, config_path.parent)
        designs = torch.tensor(
            json.loads(Path(__file__).with_name("designs.json").read_text())["X"],
            dtype=torch.float64,
        )
        report = dict(
            config=str(args.config),
            config_text=args.config.read_text(),
            candidates=len(designs),
            repeats=args.repeats,
            simulation_device=str(problem.simulation.device),
            reference_neuralfoil_device=problem.neuralfoil_device,
            torch_threads=torch.get_num_threads(),
            blas_threads=1,
            polar_workers=problem.bemt_polar_workers,
            candidate_workers=problem.bemt_workers,
            gpu_name=torch.cuda.get_device_name()
            if torch.cuda.is_available()
            else None,
            load_average=os.getloadavg(),
            source_sha256={
                str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(Path("src/LFProp").rglob("*.py"))
            },
            samples={mode: [] for mode in args.modes},
        )
        rng = random.Random(20261105)
        for repeat in range(args.repeats):
            order = args.modes.copy()
            rng.shuffle(order)
            for mode in order:
                problem.neuralfoil_device = (
                    "cuda:0" if mode in {"cuda", "combined"} else "cpu"
                )
                with ExitStack() as stack:
                    if mode in {"baseline", "stress", "cuda"}:
                        for name in (
                            "_select_rpm_for_thrust_cached",
                            "_select_shared_rpm_for_thrust",
                        ):
                            stack.enter_context(
                                patch.object(
                                    problem_module.ProblemOutputs, name, baseline[name]
                                )
                            )
                    if mode in {"baseline", "roots", "cuda"}:
                        for name in ("_section", "_assemble", "_pressure_section"):
                            stack.enter_context(
                                patch.object(
                                    enriched.EnrichedBladeModel, name, baseline[name]
                                )
                            )
                        stack.enter_context(
                            patch.object(enriched, "_basis", baseline["_basis"])
                        )
                    sample = _evaluate(problem, designs, "combined")
                report["samples"][mode].append(sample)
                args.output.write_text(json.dumps(report, indent=2) + "\n")
                print(
                    mode,
                    repeat + 1,
                    f"{sample['seconds']:.3f}s",
                    sample["stages_seconds"],
                    flush=True,
                )
        reference = report["samples"]["baseline"][0]
        for mode, samples in report["samples"].items():
            for sample in samples:
                for field in ("output", "condition_rpms"):
                    actual = np.asarray(sample[field])
                    expected = np.asarray(reference[field])
                    sample[f"max_absolute_{field}_difference"] = float(
                        np.max(np.abs(actual - expected))
                    )
                    np.testing.assert_allclose(
                        actual,
                        expected,
                        rtol=1e-6 if field == "output" else 0,
                        atol=1e-8 if field == "output" else 1e-4,
                    )
        report["median_seconds"] = {
            mode: statistics.median(s["seconds"] for s in samples)
            for mode, samples in report["samples"].items()
        }
        report["complete"] = True
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report["median_seconds"], indent=2), flush=True)


if __name__ == "__main__":
    main()
