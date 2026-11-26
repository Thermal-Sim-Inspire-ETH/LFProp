"""Compare per-process and shared NeuralFoil inference, including pool startup."""

import argparse
import multiprocessing as mp
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from threading import Event, Thread

import numpy as np

from LFProp.Analyze._neuralfoil_service import (
    NeuralFoilService,
    connect_worker,
    remote_inference,
)
from LFProp.Analyze._neuralfoil_torch import _network


def evaluate(args):
    rows, repeats, bemt = args
    if bemt:
        from LFProp import Propeller
        from LFProp.Analyze import BEMT, BEMTAerodynamicCache

        start = time.perf_counter()
        result = BEMT(
            Propeller.from_file("Data/APC Dicts/10x7E.pkl"),
            rpm=7000,
            J=[0, 0.3, 0.6],
            aerodynamic_cache=BEMTAerodynamicCache("cuda:0"),
        )
        return time.perf_counter() - start, np.asarray(result.performance)
    inputs = np.random.default_rng(42).normal(size=(rows, 25))
    start = time.perf_counter()
    result = None
    for _ in range(repeats):
        result = remote_inference("large", "cuda:0", inputs)
        if result is None:
            result = _network("large", "cuda:0")(inputs)
    return time.perf_counter() - start, result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bemt", action="store_true")
    parser.add_argument("--workers", type=int, default=48)
    parser.add_argument("--rows", type=int, default=242)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--mode", choices=["shared", "direct"], required=True)
    args = parser.parse_args()
    from contextlib import nullcontext

    def gpu_memory():
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        return {
            int(pid): int(memory)
            for pid, memory in (line.split(",") for line in output.splitlines())
        }

    existing = set(gpu_memory())
    peak = [0]
    stop = Event()

    def monitor():
        while not stop.is_set():
            peak[0] = max(
                peak[0],
                sum(
                    memory
                    for pid, memory in gpu_memory().items()
                    if pid not in existing
                ),
            )
            stop.wait(0.1)

    monitor_thread = Thread(target=monitor, daemon=True)
    monitor_thread.start()
    start = time.perf_counter()
    with NeuralFoilService() if args.mode == "shared" else nullcontext() as service:
        with ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=mp.get_context("spawn"),
            initializer=connect_worker if service else None,
            initargs=(service.address, service.authkey) if service else (),
        ) as pool:
            results = list(
                pool.map(
                    evaluate, [(args.rows, args.repeats, args.bemt)] * args.workers
                )
            )
    elapsed = time.perf_counter() - start
    stop.set()
    monitor_thread.join()
    if args.bemt:
        print(
            dict(
                mode=args.mode,
                workers=args.workers,
                wall_seconds=elapsed,
                peak_added_gpu_mib=peak[0],
                max_worker_seconds=max(t for t, _ in results),
                performance=results[0][1].tolist(),
            ),
            flush=True,
        )
        return
    expected = _network("large", "cuda:0")(
        np.random.default_rng(42).normal(size=(args.rows, 25))
    )
    error = max(float(np.max(np.abs(result - expected))) for _, result in results)
    print(
        dict(
            mode=args.mode,
            workers=args.workers,
            rows=args.rows,
            repeats=args.repeats,
            wall_seconds=time.perf_counter() - start,
            max_worker_seconds=max(t for t, _ in results),
            max_absolute_error=error,
        ),
        flush=True,
    )
    np.testing.assert_allclose(results[0][1], expected, rtol=2e-4, atol=1e-4)


if __name__ == "__main__":
    main()
