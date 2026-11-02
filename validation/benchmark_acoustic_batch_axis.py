"""Compare candidate-major and advance-ratio-major acoustic batching."""

from __future__ import annotations

import argparse
import copy
import statistics
import time
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import torch

from LFProp import Propeller
from LFProp.Analyze import BEMT, Environment, Simulation
from LFProp.Analyze.aeroacoustics.batch import run_bpm_batch, run_f1a_batch
from LFProp.Analyze.aeroacoustics.bpm import BPM
from LFProp.Analyze.aeroacoustics.f1a import F1A
from LFProp.Analyze.observers import fibonacci_downward_hemisphere
from LFProp.geometry import load_propeller_geometry

ModelIndex = tuple[int, int]


def _chunks(values: list[ModelIndex], size: int) -> Iterable[list[ModelIndex]]:
    for start in range(0, len(values), size):
        yield values[start : start + size]


def _groups(
    n_candidates: int,
    n_conditions: int,
    *,
    axis: str,
    batch_size: int,
) -> list[list[ModelIndex]]:
    if axis == "candidate":
        return [
            group
            for condition in range(n_conditions)
            for group in _chunks(
                [(candidate, condition) for candidate in range(n_candidates)],
                batch_size,
            )
        ]
    return [
        group
        for candidate in range(n_candidates)
        for group in _chunks(
            [(candidate, condition) for condition in range(n_conditions)],
            batch_size,
        )
    ]


def _run_groups(
    groups: list[list[ModelIndex]],
    models: list[list[tuple[F1A, BPM]]],
    observers: np.ndarray,
    observer_batch_size: int,
) -> float:
    checksum = 0.0
    for group in groups:
        chunk_size = max(1, observer_batch_size // len(group))
        f1a_models = [models[candidate][condition][0] for candidate, condition in group]
        bpm_models = [models[candidate][condition][1] for candidate, condition in group]
        _, f1a_oaspl = run_f1a_batch(
            f1a_models,
            observers,
            observer_batch_size=chunk_size,
        )
        _, bpm_oaspl = run_bpm_batch(
            bpm_models,
            observers,
            observer_batch_size=chunk_size,
        )
        checksum += float(f1a_oaspl.sum() + bpm_oaspl.sum())
    return checksum


def _timed_run(*args: object) -> tuple[float, float]:
    start = time.perf_counter()
    checksum = _run_groups(*args)
    return time.perf_counter() - start, checksum


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", type=int, default=6)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--observers", type=int, default=200)
    parser.add_argument("--observer-batch-size", type=int, default=1000)
    parser.add_argument("--timesteps", type=int, default=72)
    args = parser.parse_args()

    advance_ratios = np.asarray([0.0, 0.3, 0.6])
    geometry_path = Path(__file__).resolve().parents[1] / "Data" / "10x7E.pkl"
    geometry = load_propeller_geometry(geometry_path)
    environment = Environment()
    propellers: list[Propeller] = []
    bemts: list[BEMT] = []
    for _ in range(args.candidates):
        propeller = Propeller(
            copy.deepcopy(geometry),
            environment,
            Simulation(
                revolutions=1,
                timesteps_per_revolution=args.timesteps,
                device="cpu",
            ),
        )
        propellers.append(propeller)
        bemts.append(
            BEMT(
                propeller,
                rpm=7000.0,
                J=advance_ratios,
                polar_workers=4,
            )
        )

    model_start = time.perf_counter()
    models: list[list[tuple[F1A, BPM]]] = []
    for propeller, bemt in zip(propellers, bemts, strict=True):
        candidate_models = []
        for v_inf in bemt.v_inf:
            f1a = F1A(propeller, bemt, rpm=7000.0, v_inf=float(v_inf))
            bpm = BPM(
                propeller,
                bemt,
                rpm=7000.0,
                v_inf=float(v_inf),
                kinematics=f1a.kinematics,
                turbulence_length_scale=1.0,
                turbulence_intensity=1.0e-4,
            )
            candidate_models.append((f1a, bpm))
        models.append(candidate_models)
    print(f"Acoustic model construction: {time.perf_counter() - model_start:.4f} s")

    observers = fibonacci_downward_hemisphere(1.88, args.observers)
    cases = {
        "candidate-major, width 3": _groups(
            args.candidates, len(advance_ratios), axis="candidate", batch_size=3
        ),
        "J-major, width 3": _groups(
            args.candidates, len(advance_ratios), axis="J", batch_size=3
        ),
        "candidate-major, width 2": _groups(
            args.candidates, len(advance_ratios), axis="candidate", batch_size=2
        ),
        "J-major, width 2": _groups(
            args.candidates, len(advance_ratios), axis="J", batch_size=2
        ),
    }

    # Warm allocator and kernels with one complete traversal.
    _run_groups(
        cases["candidate-major, width 3"],
        models,
        observers,
        args.observer_batch_size,
    )

    timings = {name: [] for name in cases}
    checksums = {name: [] for name in cases}
    for repeat in range(args.repeats):
        order = list(cases) if repeat % 2 == 0 else list(reversed(cases))
        for name in order:
            elapsed, checksum = _timed_run(
                cases[name], models, observers, args.observer_batch_size
            )
            timings[name].append(elapsed)
            checksums[name].append(checksum)
            print(f"repeat {repeat + 1}: {name}: {elapsed:.4f} s", flush=True)

    reference_checksum = checksums["candidate-major, width 3"][0]
    print("\nMedians")
    for name, samples in timings.items():
        checksum_error = max(
            abs(value - reference_checksum) for value in checksums[name]
        )
        print(
            f"{name}: {statistics.median(samples):.4f} s "
            f"({len(cases[name])} F1A+BPM calls, checksum error {checksum_error:.6g})"
        )


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
