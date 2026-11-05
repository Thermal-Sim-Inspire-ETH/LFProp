"""Sweep CPU thread counts and observer chunks for a two-candidate noise batch."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from LFProp import Propeller
from LFProp.Analyze import BEMT, Simulation
from LFProp.Analyze.aeroacoustics.batch import run_bpm_batch, run_f1a_batch
from LFProp.Analyze.aeroacoustics.bpm import BPM
from LFProp.Analyze.aeroacoustics.f1a import F1A
from LFProp.Analyze.observers import axisymmetric_downward_hemisphere


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, nargs="+", default=[8])
    parser.add_argument("--observers", type=int, default=8)
    parser.add_argument("--timesteps", type=int, default=36)
    parser.add_argument("--observer-batch-sizes", type=int, nargs="+", default=[16])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=1)
    args = parser.parse_args()
    if (
        args.repeats < 1
        or args.warmups < 0
        or min(args.threads) < 1
        or min(args.observer_batch_sizes) < 1
    ):
        parser.error("Thread/batch/repeat counts must be positive; warmups >= 0.")
    initial_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1, user_api="blas"), torch.no_grad():
        models = []
        for rpm in (6500.0, 7000.0):
            propeller = Propeller.from_file(
                "Data/10x7E.pkl", simulation=Simulation(1, args.timesteps, "cpu")
            )
            bemt = BEMT(propeller, rpm=rpm, J=0.3, polar_workers=4)
            f1a = F1A(propeller, bemt)
            bpm = BPM(propeller, bemt, kinematics=f1a.kinematics)
            models.append((f1a, bpm))
        observers, _ = axisymmetric_downward_hemisphere(1.88, args.observers)
        report = {
            "initial_torch_threads": initial_threads,
            "observers": args.observers,
            "timesteps": args.timesteps,
            "rpms": [6500.0, 7000.0],
            "advance_ratio": 0.3,
            "warmups_per_setting": args.warmups,
            "samples": [],
        }
        reference = None
        for threads in args.threads:
            torch.set_num_threads(threads)
            for aggregate_size in args.observer_batch_sizes:
                chunk = max(1, aggregate_size // len(models))
                print(f"Starting threads={threads}, aggregate chunk={aggregate_size}")
                samples = []
                for iteration in range(args.warmups + args.repeats):
                    start = time.perf_counter()
                    f1a = run_f1a_batch(
                        [model[0] for model in models],
                        observers,
                        observer_batch_size=chunk,
                    )[1]
                    bpm = run_bpm_batch(
                        [model[1] for model in models],
                        observers,
                        observer_batch_size=chunk,
                    )[1]
                    elapsed = time.perf_counter() - start
                    if iteration >= args.warmups:
                        samples.append(elapsed)
                actual = torch.stack((f1a, bpm)).cpu().numpy()
                if reference is None:
                    reference = actual
                # Compare physical pressure on the scale of each model's
                # loudest observer, allowing for float32 cancellation nulls.
                scale = reference.max(axis=-1, keepdims=True)
                np.testing.assert_allclose(
                    10 ** ((actual - scale) / 20),
                    10 ** ((reference - scale) / 20),
                    rtol=1e-5,
                    atol=1e-6,
                )
                result = {
                    "torch_threads": threads,
                    "aggregate_observer_batch_size": aggregate_size,
                    "samples_seconds": samples,
                    "median_seconds": statistics.median(samples),
                    "max_absolute_db_difference": float(
                        np.max(np.abs(actual - reference))
                    ),
                }
                report["samples"].append(result)
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(report, indent=2) + "\n")
                print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
