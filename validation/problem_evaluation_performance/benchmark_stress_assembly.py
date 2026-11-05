"""Compare stress assembly with a saved Git revision on the same designs."""

from __future__ import annotations

import argparse
import ast
import json
import random
import statistics
import subprocess
import textwrap
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from benchmark import _evaluate
from threadpoolctl import threadpool_limits

from LFProp.Analyze import enriched
from LFProp.Optimize.common.launcher import build_problem_from_config


def baseline_methods(revision):
    source = subprocess.check_output(
        ["git", "show", f"{revision}:src/LFProp/Analyze/enriched.py"], text=True
    )
    tree = ast.parse(source)
    cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "EnrichedBladeModel"
    )
    result = {}
    for node in cls.body:
        if isinstance(node, ast.FunctionDef) and node.name in {
            "_rigid_modes",
            "_pressure_section",
        }:
            namespace = dict(enriched.__dict__)
            code = textwrap.dedent(
                "\n".join(source.splitlines()[node.lineno - 1 : node.end_lineno])
            )
            exec(compile(code, f"<baseline {revision}>", "exec"), namespace)
            result[node.name] = namespace[node.name]
    if len(result) != 2:
        raise ValueError("The baseline revision does not contain both methods.")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("sdsc_resume_config.toml"))
    parser.add_argument("--baseline-ref", default="f709e79")
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    baseline = baseline_methods(args.baseline_ref)
    with threadpool_limits(1, user_api="blas"):
        torch.set_num_threads(8)
        problem = build_problem_from_config(args.config)
        designs = torch.tensor(
            json.loads(Path(__file__).with_name("designs.json").read_text())["X"],
            dtype=torch.float64,
        )
        report = {
            "baseline_ref": args.baseline_ref,
            "config": str(args.config),
            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
            "samples": {"baseline": [], "optimized": []},
        }
        rng = random.Random(412)
        for repeat in range(args.repeats):
            order = ["baseline", "optimized"]
            rng.shuffle(order)
            for mode in order:
                with ExitStack() as stack:
                    if mode == "baseline":
                        for name, method in baseline.items():
                            stack.enter_context(
                                patch.object(enriched.EnrichedBladeModel, name, method)
                            )
                    sample = _evaluate(problem, designs, "combined")
                report["samples"][mode].append(sample)
                print(
                    mode,
                    repeat + 1,
                    f"total={sample['seconds']:.3f}s",
                    f"stress={sample['stages_seconds']['_compute_stress_batch']:.3f}s",
                    flush=True,
                )
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(report, indent=2) + "\n")
        reference = report["samples"]["baseline"][0]
        for samples in report["samples"].values():
            for sample in samples:
                np.testing.assert_allclose(
                    sample["output"], reference["output"], rtol=1e-10, atol=1e-10
                )
                np.testing.assert_allclose(
                    sample["condition_rpms"],
                    reference["condition_rpms"],
                    rtol=0,
                    atol=1e-8,
                )
        report["medians"] = {
            mode: {
                "total": statistics.median(s["seconds"] for s in rows),
                "stress": statistics.median(
                    s["stages_seconds"]["_compute_stress_batch"] for s in rows
                ),
            }
            for mode, rows in report["samples"].items()
        }
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(report["medians"])


if __name__ == "__main__":
    main()
