"""Compare production float32 GPU NeuralFoil arithmetic with float64.

Only network weights, activations and matrix multiplications change precision.
Input preparation, output decoding, aerodynamic corrections and downstream
evaluation remain float64, as in the current implementation. This script uses
temporary process-local patches and does not change production configuration.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from functools import lru_cache
from pathlib import Path
from threading import Lock
from unittest.mock import patch

import aerosandbox as asb
import numpy as np
import torch
from benchmark import _evaluate
from threadpoolctl import threadpool_limits

from LFProp.Analyze import _neuralfoil_torch as backend
from LFProp.Analyze._stress_recovery import _CUDA_LOCK
from LFProp.Optimize.common.launcher import _build_configured_problem, _load_config


class Float64Network:
    """Load the original trained weights at float64 precision on CUDA."""

    def __init__(self, source, model_size):
        self.device = source.device
        self.lock = Lock()
        with _CUDA_LOCK, torch.inference_mode():
            parameters = backend.native._nn_parameters[model_size]
            indices = sorted({int(key.split(".")[1]) for key in parameters})
            self.layers = [
                (
                    torch.tensor(
                        parameters[f"net.{i}.weight"],
                        device=self.device,
                        dtype=torch.float64,
                    ),
                    torch.tensor(
                        parameters[f"net.{i}.bias"],
                        device=self.device,
                        dtype=torch.float64,
                    ),
                )
                for i in indices
            ]

    def __call__(self, inputs):
        with self.lock, _CUDA_LOCK, torch.inference_mode():
            x = torch.as_tensor(
                inputs.T.copy(), device=self.device, dtype=torch.float64
            )
            for index, (weight, bias) in enumerate(self.layers):
                x = torch.addmm(bias[:, None], weight, x)
                if index + 1 < len(self.layers):
                    x = torch.nn.functional.silu(x)
            # Keep the downstream confidence, symmetry and output decoding in
            # float64; only the actual network execution uses float32.
            return x.T.cpu().numpy().astype(np.float64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("sdsc_resume_config.toml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--query-repeats", type=int, default=8)
    args = parser.parse_args()
    if min(args.repeats, args.query_repeats) < 1:
        parser.error("Repeat counts must be positive.")
    if not torch.cuda.is_available():
        parser.error("CUDA is unavailable; run on a host with GPU access.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    original_network = backend._network

    @lru_cache(maxsize=8)
    def float64_network(model_size, device):
        return Float64Network(original_network(model_size, device), model_size)

    def run(precision, call):
        with patch.object(
            backend,
            "_network",
            float64_network if precision == "float64" else original_network,
        ):
            return call()

    report = dict(
        description=__doc__,
        config=str(args.config),
        gpu=torch.cuda.get_device_name(),
        torch_version=torch.__version__,
        tf32_allowed=torch.backends.cuda.matmul.allow_tf32,
        cpu_affinity=sorted(os.sched_getaffinity(0)),
        load_average=os.getloadavg(),
        query_results=[],
        evaluations={"float64": [], "float32": []},
    )
    with threadpool_limits(1, user_api="blas"):
        torch.set_num_threads(8)
        for name in ("naca0012", "naca2412", "naca4412"):
            airfoil = asb.Airfoil(name).to_kulfan_airfoil()
            for count in (121, 363):
                kwargs = dict(
                    kulfan_parameters=airfoil.kulfan_parameters,
                    alpha=np.tile(np.linspace(-20.0, 40.0, 121), count // 121),
                    Re=np.repeat(np.linspace(8e4, 4e5, count // 121), 121),
                    model_size="xxxlarge",
                    device="cuda:0",
                )
                outputs = {
                    precision: run(
                        precision,
                        lambda: backend.get_aero_from_kulfan_parameters(**kwargs),
                    )
                    for precision in ("float64", "float32")
                }
                samples = {"float64": [], "float32": []}
                for repeat in range(args.query_repeats):
                    order = (
                        ("float64", "float32")
                        if repeat % 2 == 0
                        else ("float32", "float64")
                    )
                    for precision in order:
                        torch.cuda.synchronize()
                        start = time.perf_counter()
                        run(
                            precision,
                            lambda: backend.get_aero_from_kulfan_parameters(**kwargs),
                        )
                        torch.cuda.synchronize()
                        samples[precision].append(time.perf_counter() - start)
                differences = {}
                for field in outputs["float64"]:
                    expected = np.asarray(outputs["float64"][field])
                    actual = np.asarray(outputs["float32"][field])
                    error = np.abs(actual - expected)
                    peak = float(np.max(np.abs(expected)))
                    differences[field] = dict(
                        max_absolute=float(np.max(error)),
                        p99_absolute=float(np.percentile(error, 99)),
                        max_relative_to_field_peak=float(np.max(error))
                        / max(peak, 1e-30),
                    )
                report["query_results"].append(
                    dict(
                        airfoil=name,
                        cases=count,
                        samples=samples,
                        median_seconds={
                            p: statistics.median(v) for p, v in samples.items()
                        },
                        field_differences=differences,
                    )
                )
                print(
                    name,
                    count,
                    report["query_results"][-1]["median_seconds"],
                    flush=True,
                )
                args.output.write_text(json.dumps(report, indent=2) + "\n")

        config_path = args.config.resolve()
        config = _load_config(config_path)
        config["simulation"]["neuralfoil_device"] = "cpu"
        problem = _build_configured_problem(config, config_path.parent)
        problem.neuralfoil_device = "cuda:0"
        designs = torch.tensor(
            json.loads(Path(__file__).with_name("designs.json").read_text())["X"],
            dtype=torch.float64,
        )
        report["evaluation_settings"] = dict(
            candidates=len(designs),
            conditions=len(problem.min_thrust),
            timesteps=problem.simulation.n_timesteps,
            polar_workers=problem.bemt_polar_workers,
            candidate_workers=problem.bemt_workers,
            simulation_device=str(problem.simulation.device),
            reference_calibration="same float64 CPU NeuralFoil reference for both variants",
        )
        for repeat in range(args.repeats):
            order = (
                ("float64", "float32") if repeat % 2 == 0 else ("float32", "float64")
            )
            for precision in order:
                sample = run(precision, lambda: _evaluate(problem, designs, "combined"))
                report["evaluations"][precision].append(sample)
                args.output.write_text(json.dumps(report, indent=2) + "\n")
                print(precision, repeat + 1, f"{sample['seconds']:.3f}s", flush=True)
        reference = report["evaluations"]["float64"][0]
        for precision, samples in report["evaluations"].items():
            for sample in samples:
                for field in ("output", "condition_rpms"):
                    before, after = (
                        np.asarray(reference[field]),
                        np.asarray(sample[field]),
                    )
                    sample[f"{field}_difference"] = (after - before).tolist()
                    sample[f"max_absolute_{field}_difference"] = float(
                        np.max(np.abs(after - before))
                    )
        report["median_seconds"] = {
            precision: statistics.median(row["seconds"] for row in samples)
            for precision, samples in report["evaluations"].items()
        }
        report["complete"] = True
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report["median_seconds"], indent=2), flush=True)


if __name__ == "__main__":
    main()
