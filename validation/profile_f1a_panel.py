"""Profile compact/panel F1A and the real single-candidate optimizer path.

Benchmark-only patches select the acoustic model without changing production
optimization defaults. Run from the repository root with the local environment.
"""

from __future__ import annotations

import argparse
import cProfile
import json
import platform
import pstats
import statistics
import time
import tomllib
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from LFProp.Analyze import BEMT, BPM, F1A, F1APanel
from LFProp.Optimize.common import problem as problem_module
from LFProp.Optimize.common.launcher import _build_configured_problem

ROOT = Path(__file__).resolve().parents[1]
CUDA_DEVICE = None


def synchronize():
    if CUDA_DEVICE is not None:
        torch.cuda.synchronize(CUDA_DEVICE)


class Timings:
    def __init__(self):
        self.seconds = defaultdict(float)
        self.calls = Counter()

    def wrap(self, function, label):
        def measured(*args, **kwargs):
            name = label(*args, **kwargs) if callable(label) else label
            synchronize()
            start = time.perf_counter()
            try:
                return function(*args, **kwargs)
            finally:
                synchronize()
                self.seconds[name] += time.perf_counter() - start
                self.calls[name] += 1

        return measured


def full_evaluation(problem, x, panels, observer_chunk, profiler=None):
    """Run the public evaluator; disjoint stages sum to wall time."""
    timer = Timings()
    build_tbl = problem._build_tbl_noise_model
    f1a_run = F1A.run

    def source_factory(*args, **kwargs):
        if panels:
            return F1APanel(*args, panels_per_side=panels, **kwargs)
        return F1A(*args, **kwargs)

    def run_sources(model, *args, **kwargs):
        if isinstance(model, F1APanel):
            kwargs["observer_batch_size"] = observer_chunk
        return f1a_run(model, *args, **kwargs)

    def build_noise(propeller, bemt, f1a):
        # BPM requires the original radial section grid, not surface centroids.
        shared = SimpleNamespace(kinematics=propeller.kinematics)
        return build_tbl(propeller, bemt, shared)

    events = []
    with ExitStack() as stack:
        stack.enter_context(
            patch.object(problem_module, "F1A", timer.wrap(source_factory, "F1A setup"))
        )
        stack.enter_context(
            patch.object(F1A, "run", timer.wrap(run_sources, "F1A run"))
        )
        stack.enter_context(
            patch.object(BPM, "__init__", timer.wrap(BPM.__init__, "BPM setup"))
        )
        stack.enter_context(patch.object(BPM, "run", timer.wrap(BPM.run, "BPM run")))
        stack.enter_context(
            patch.object(
                BEMT,
                "__init__",
                timer.wrap(
                    BEMT.__init__,
                    lambda *a, **kw: (
                        "BEMT search"
                        if not kw.get("calculate_boundary_layer", True)
                        else "BEMT final"
                    ),
                ),
            )
        )
        for method, label in (
            ("_generate_blade_dict", "Geometry"),
            ("_stress_result_for", "Stress"),
        ):
            stack.enter_context(
                patch.object(
                    problem, method, timer.wrap(getattr(problem, method), label)
                )
            )
        stack.enter_context(
            patch.object(problem, "_build_tbl_noise_model", build_noise)
        )
        stack.enter_context(patch.object(problem, "candidate_callback", events.append))
        if profiler:
            profiler.enable()
        synchronize()
        start = time.perf_counter()
        result = problem(x)
        synchronize()
        elapsed = time.perf_counter() - start
        if profiler:
            profiler.disable()
    if not events or events[0].error:
        raise RuntimeError(f"Incomplete evaluation: {events}")
    if timer.calls["F1A run"] != 3 or timer.calls["Stress"] != 3:
        raise RuntimeError("Expected all three operating points and stress calls.")
    stages = dict(timer.seconds)
    stages["Other"] = elapsed - sum(stages.values())
    return {
        "wall_s": elapsed,
        "stages_s": stages,
        "calls": dict(timer.calls),
        "selected_rpm": float(problem.last_design_rpms[0]),
        "outputs": result.detach().cpu().tolist(),
    }


def acoustic_evaluation(problem, geometry, panels, chunk):
    """Fixed BEMT operating point isolates setup and observer execution."""
    from LFProp import Propeller

    propeller = Propeller(geometry, problem.environment, problem.simulation)
    synchronize()
    start = time.perf_counter()
    bemt = BEMT(propeller, rpm=7000.0, J=0.0, polar_workers=problem.bemt_polar_workers)
    synchronize()
    bemt_s = time.perf_counter() - start
    start = time.perf_counter()
    model = (
        F1APanel(propeller, bemt, panels_per_side=panels)
        if panels
        else F1A(propeller, bemt)
    )
    synchronize()
    setup_s = time.perf_counter() - start
    start = time.perf_counter()
    model.run(
        problem.r_observers,
        propeller.simulation.observer_duration,
        n_observer_times=propeller.simulation.n_timesteps,
        observer_batch_size=chunk,
    )
    synchronize()
    run_s = time.perf_counter() - start
    return {
        "bemt_s": bemt_s,
        "setup_s": setup_s,
        "run_s": run_s,
        "acoustic_total_s": setup_s + run_s,
        "sources_per_blade": model.n_sections,
        "observer_chunk": chunk,
    }


def main():
    global CUDA_DEVICE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--panel-chunk", type=int, default=4)
    parser.add_argument(
        "--resume", action="store_true", help="Keep completed trials from timings.json"
    )
    parser.add_argument(
        "--skip-cprofile", action="store_true", help="Collect stage timings only"
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="One compact/panel measurement, no cProfile",
    )
    args = parser.parse_args()
    if args.device == "cuda":
        if not torch.cuda.is_available():
            parser.error("CUDA requested but unavailable; refusing CPU fallback.")
        CUDA_DEVICE = torch.device("cuda:0")
        torch.cuda.init()
    if args.output is None:
        suffix = "_gpu" if args.device == "cuda" else ""
        args.output = ROOT / f"validation/f1a_panel_profile{suffix}"
    if args.repeats < 1 or args.panel_chunk < 1:
        parser.error("Repeat count and observer chunk must be positive.")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    with threadpool_limits(limits=1):
        start = time.perf_counter()
        with (ROOT / "optimization_ffd_config.toml").open("rb") as stream:
            config = tomllib.load(stream)
        config["simulation"]["device"] = args.device
        problem = _build_configured_problem(config, ROOT)
        synchronize()
        startup_s = time.perf_counter() - start
        x = torch.zeros((1, problem.dim), dtype=torch.float64, device=problem.device)
        x[0, problem.r_tip_index] = problem.r_tip
        geometry = problem._generate_blade_dict(
            np.zeros(problem.shape_dim), problem.rpm, problem.r_tip
        )
        print(
            f"Startup/reference calibration: {startup_s:.3f} s; stations: {len(geometry['r'])}",
            flush=True,
        )
        previous = None
        if args.resume:
            previous = json.loads((args.output / "timings.json").read_text())
            if previous["settings"]["panel_chunk"] != args.panel_chunk:
                raise ValueError("Cannot resume with a different observer chunk.")
            if previous["environment"].get("device", "cpu") != args.device:
                raise ValueError("Cannot mix CPU and GPU timing trials.")
            warmup = previous["warmup"]
        else:
            print("Warmup full compact evaluation", flush=True)
            warmup = full_evaluation(problem, x, 0, args.panel_chunk)
        results = {
            "environment": {
                "platform": platform.platform(),
                "processor": platform.processor(),
                "torch_threads": torch.get_num_threads(),
                "blas_threads": 1,
                "torch_version": torch.__version__,
                "device": args.device,
                "cuda_version": torch.version.cuda,
                "gpu_name": torch.cuda.get_device_name(CUDA_DEVICE)
                if CUDA_DEVICE is not None
                else None,
            },
            "settings": {
                "config": "optimization_ffd_config.toml",
                "sample": "zero FFD displacement, reference tip radius",
                "timesteps": problem.simulation.n_timesteps,
                "observers": len(problem.r_observers),
                "advance_ratios": problem.advance_ratios.tolist(),
                "stations": len(geometry["r"]),
                "panel_chunk": args.panel_chunk,
                "polar_workers": problem.bemt_polar_workers,
            },
            "startup_s": startup_s,
            "warmup": warmup,
            "acoustics": {},
            "full": {},
        }
        if previous is not None:
            results = previous
        cases = [
            ("compact", 0, problem.observer_batch_size),
            ("compact_matched_chunk", 0, args.panel_chunk),
            ("panel_8", 8, args.panel_chunk),
            ("panel_16", 16, args.panel_chunk),
            ("panel_32", 32, args.panel_chunk),
        ]
        if args.quick:
            cases = [cases[0], cases[-1]]
        repeats = 1 if args.quick else args.repeats
        # Alternate order to reduce timing drift.
        for repeat in range(repeats):
            for name, panels, chunk in cases[:: 1 if repeat % 2 == 0 else -1]:
                if len(results["acoustics"].get(name, [])) > repeat:
                    continue
                result = acoustic_evaluation(problem, geometry, panels, chunk)
                results["acoustics"].setdefault(name, []).append(result)
                print(f"Acoustics {repeat + 1} {name}: {result}", flush=True)
            full_cases = [("compact", 0), ("panel_32", 32)]
            for name, panels in full_cases[:: 1 if repeat % 2 == 0 else -1]:
                if len(results["full"].get(name, [])) > repeat:
                    continue
                result = full_evaluation(problem, x, panels, args.panel_chunk)
                results["full"].setdefault(name, []).append(result)
                print(f"Full {repeat + 1} {name}: {result}", flush=True)
            (args.output / "timings.json").write_text(json.dumps(results, indent=2))
        if not args.quick and not args.skip_cprofile:
            for name, panels in (("compact", 0), ("panel_32", 32)):
                profile = cProfile.Profile()
                result = full_evaluation(problem, x, panels, args.panel_chunk, profile)
                profile.dump_stats(str(args.output / f"{name}.prof"))
                with (args.output / f"{name}_cprofile.txt").open("w") as stream:
                    pstats.Stats(profile, stream=stream).strip_dirs().sort_stats(
                        "cumulative"
                    ).print_stats(45)
                results.setdefault("profiled_runs", {})[name] = result
        (args.output / "timings.json").write_text(json.dumps(results, indent=2))
        print(
            "Median full evaluations:",
            {
                k: statistics.median(r["wall_s"] for r in v)
                for k, v in results["full"].items()
            },
        )


if __name__ == "__main__":
    main()
