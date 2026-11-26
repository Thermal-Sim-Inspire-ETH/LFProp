"""LHS-sample SDSC geometries and archive their evaluations.

Two sampling modes share one evaluator, worker pool and resume mechanism:

``single`` (v7 records) samples geometry, RPM and advance ratio jointly and
evaluates one operating point per blade.

``grid`` (v8 records) samples geometry only and evaluates every RPM x J grid
point (one shared stress batch). Each record also holds the NeuralFoil surface
pressure used as the structural load: ``surface_pressure`` with ``pressure_pa``
of shape [operating point, station, side (upper, lower), x/c] in Pa (gauge,
relative to freestream static pressure) and ``cp`` = 1 - (Ue/Vrel)^2.

The same seed, count, bounds, configuration, checkpoint and source files must
be used to resume. Only run against a trusted mounted destination and trusted
inputs.
"""

from __future__ import annotations

import argparse
import copy
import json
import multiprocessing as mp
import os
import sys
import tomllib
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.stats import qmc
from tqdm import tqdm

from evaluate_blade_dataset import (
    evaluate_blade,
    file_digest,
    snapshot,
    transfer_result,
    write_result,
)
from LFProp.Analyze import _structural_pressure
from LFProp.Analyze._neuralfoil_service import NeuralFoilService, connect_worker
from LFProp.Analyze._neuralfoil_torch import resolve_inference_device
from LFProp.Analyze._stress_service import StressRecoveryService, connect_stress_worker
from LFProp.Optimize.common.launcher import _build_configured_problem
from LFProp.Optimize.generative import airfoil_generator, thickness

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "Datasets/SDSC"))
from generate_blades import _blade, _bounds  # noqa: E402

NAS = Path(
    "/media/inspire-data/Teams/Groups/ThermalSim/Projects/Public/BAZL Propeller/SDSC"
)
THICKNESS_LAW = "bounded_bernstein_exponential"
MODES = {
    "single": {
        "version": "v7",
        "count": 100000,
        "sampling": "joint_latin_hypercube",
        "schema": "sdsc-v7-bounded-thickness-single-operating-point-1",
        "archive": (
            "one geometry and one operating point per blade file; "
            "no RPM search or optimizer objectives/constraints"
        ),
    },
    "grid": {
        "version": "v8",
        "count": 1000,
        "sampling": "latin_hypercube_geometry_full_operating_grid",
        "schema": "sdsc-v8-bounded-thickness-operating-grid-surface-pressure-1",
        "archive": (
            "one geometry per blade file evaluated at every RPM x J grid point; "
            "includes NeuralFoil surface pressure [point, station, side, x/c]; "
            "no RPM search or optimizer objectives/constraints"
        ),
    },
}

_WORKER = None


def initialize_worker(
    config,
    geometry_config,
    archive_config,
    stage,
    threads,
    grid=None,
    service=None,
    stress_service=None,
):
    """Each process owns its evaluator; evaluate_blade patches process-local state.

    ``grid`` is None in ``single`` mode and the list of (RPM, J) points otherwise.
    """
    global _WORKER
    if service is not None:
        connect_worker(*service)
    if stress_service is not None:
        connect_stress_worker(*stress_service)
    import torch
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(threads)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    threadpool_limits(limits=threads)
    problem = _build_configured_problem(config, ROOT)
    _WORKER = (problem, geometry_config, archive_config, Path(stage), threads, grid)


def capture_surface_pressure(
    target, original=_structural_pressure.surface_pressure_batch
):
    """Wrap the stress model's pressure input so the archive matches it exactly."""

    def capture(calculator, cases, pressure=None, pressure_x=None):
        values, x, confidence = original(calculator, cases, pressure, pressure_x)
        speed = np.array(
            [
                [
                    float(row.relative_velocity)
                    for _, row in source.solution_for(rpm, v).iterrows()
                ]
                for source, rpm, v in cases
            ]
        )
        q = 0.5 * calculator.propeller.environment.rho * speed**2
        with np.errstate(divide="ignore", invalid="ignore"):
            cp = np.where(q[:, :, None, None] > 0, values / q[:, :, None, None], np.nan)
        mask = np.asarray(calculator.propeller.aerodynamic_section_mask, dtype=bool)
        cp[:, ~mask] = np.nan
        target.append(
            {
                "rpm": np.array([rpm for _, rpm, _ in cases]),
                "v_inf": np.array([v for _, _, v in cases]),
                "r": np.asarray(calculator.geometry["r"], dtype=float).copy(),
                "x_over_c": np.asarray(x, dtype=float).copy(),
                "sides": ["upper", "lower"],
                "pressure_pa": np.asarray(values, dtype=float).copy(),
                "cp": cp,
                "dynamic_pressure_pa": q,
                "relative_velocity": speed,
                "aerodynamic_section_mask": mask,
                "analysis_confidence": np.asarray(confidence).copy(),
            }
        )
        return values, x, confidence

    return capture


def compact_stress(record):
    """Keep only the peak von Mises stress and its location for each case."""
    for item in record["stress"]:
        if item["result"] is None:
            continue
        state = item["result"]["state"]
        values = np.asarray(state["von_mises_stress"])
        if not np.isfinite(values).any():
            item["result"] = {
                "max_von_mises_stress_pa": float("nan"),
                "location": None,
                "point_index": None,
            }
            continue
        index = int(np.nanargmax(values))
        item["result"] = {
            "max_von_mises_stress_pa": float(values.flat[index]),
            "location": np.asarray(state["points"]).reshape(-1, 3)[index],
            "point_index": index,
        }


def evaluate_sample(task):
    """Write locally and return only the path, avoiding large IPC payloads."""
    index, design, seed = task
    problem, geometry_config, archive_config, stage, threads, grid = _WORKER
    mode = MODES["single" if grid is None else "grid"]
    # In single mode the last two LHS columns are the operating point.
    parameters = design[:-2] if grid is None else design
    blade = _blade(parameters, problem.gan, geometry_config)
    dataset = {
        "sample_index": index,
        "sampling": mode["sampling"],
        "seed": seed,
        "design_vector": parameters.tolist(),
    }
    if grid is None:
        blade["design_rpm"] = float(design[-2])
        dataset.update(rpm=float(design[-2]), advance_ratio=float(design[-1]))
    else:
        dataset["operating_points"] = [list(point) for point in grid]
    blade["metadata"] = {"dataset": dataset}
    if "thickness_distribution" in blade:
        blade["metadata"]["thickness"] = blade.pop("thickness_distribution")

    if grid is None:
        record = evaluate_blade(
            problem, blade, operating_point=(design[-2], design[-1])
        )
    else:
        pressures = []
        with patch.object(
            _structural_pressure,
            "surface_pressure_batch",
            capture_surface_pressure(pressures),
        ):
            record = evaluate_blade(problem, blade, operating_points=grid)
        record["operating_points"] = [
            {"rpm": rpm, "advance_ratio": j} for rpm, j in grid
        ]
        record["surface_pressure"] = pressures[-1] if pressures else None
        if record["surface_pressure"] is not None:
            record["surface_pressure"]["advance_ratio"] = np.array([j for _, j in grid])

    compact_stress(record)
    record.update(
        index=index,
        config=archive_config,
        environment=snapshot(problem.environment),
        simulation=snapshot(problem.simulation),
        observers=snapshot(problem.r_observers),
        execution={
            "pid": os.getpid(),
            "threads_per_worker": threads,
            "device": "cpu",
            "neuralfoil_device": problem.neuralfoil_device,
            "stress_recovery_device": problem.neuralfoil_device,
        },
    )
    staged = stage / f"blade_{index:06d}.pkl"
    write_result(record, staged)
    return staged


def completed_results(executor, tasks, worker_count, function=evaluate_sample):
    """Bound queued work to twice the worker count, regardless of dataset size."""
    tasks = iter(tasks)
    pending = set()
    for _ in range(2 * worker_count):
        task = next(tasks, None)
        if task is None:
            break
        pending.add(executor.submit(function, task))
    while pending:
        finished, pending = wait(pending, return_when=FIRST_COMPLETED)
        for future in finished:
            yield future.result()
            task = next(tasks, None)
            if task is not None:
                pending.add(executor.submit(function, task))


def digest(path):
    return file_digest(path).hex()


def manifest(directory, identity):
    path = directory / "manifest.json"
    if path.exists():
        if json.loads(path.read_text()) != identity:
            raise ValueError(f"Incompatible existing manifest: {path}")
    else:
        if any(directory.iterdir()):
            raise ValueError(
                f"Refusing nonempty directory without manifest: {directory}"
            )
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(identity, indent=2) + "\n")
        tmp.replace(path)


def build_parser():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--seed", type=int, default=0)
    common.add_argument("--start", type=int, default=0)
    common.add_argument("--limit", type=int)
    common.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Independent CPU blade-evaluation processes.",
    )
    common.add_argument(
        "--threads-per-worker",
        type=int,
        default=1,
        help="PyTorch/BLAS threads in each process.",
    )
    common.add_argument(
        "--allow-local-destination",
        action="store_true",
        help="Allow a non-NAS destination for testing.",
    )
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    modes = parser.add_subparsers(dest="mode", required=True)
    for name, settings in MODES.items():
        version = settings["version"]
        sub = modes.add_parser(name, parents=[common], help=settings["archive"])
        sub.add_argument("--count", type=int, default=settings["count"])
        sub.add_argument(
            "--stage",
            type=Path,
            default=ROOT / f"Datasets/SDSC/evaluations_{version}_staging",
        )
        sub.add_argument(
            "--destination", type=Path, default=NAS / f"evaluation_{version}"
        )
        if name == "single":
            sub.add_argument(
                "--rpm-bounds", type=float, nargs=2, default=[3000.0, 15000.0]
            )
            sub.add_argument("--j-bounds", type=float, nargs=2, default=[0.0, 0.6])
        else:
            sub.add_argument(
                "--rpms", type=float, nargs="+", default=[3000.0, 5000.0, 7000.0]
            )
            sub.add_argument(
                "--advance-ratios", type=float, nargs="+", default=[0.0, 0.3, 0.6]
            )
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    mode = MODES[args.mode]
    if args.workers < 1 or args.threads_per_worker < 1:
        parser.error("Workers and threads-per-worker must be positive")
    # Spawned processes inherit these before importing NumPy/PyTorch.
    for variable in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[variable] = str(args.threads_per_worker)
    if (
        args.count < 1
        or args.start < 0
        or args.start >= args.count
        or (args.limit is not None and args.limit < 1)
    ):
        parser.error("Invalid count, start or limit")
    if args.mode == "single":
        grid = None
        if not (
            0 < args.rpm_bounds[0] < args.rpm_bounds[1]
            and 0 <= args.j_bounds[0] < args.j_bounds[1]
        ):
            parser.error("Invalid RPM or J bounds")
    else:
        if min(args.rpms) <= 0 or min(args.advance_ratios) < 0:
            parser.error("RPMs must be positive and advance ratios nonnegative")
        grid = [
            (float(rpm), float(j)) for rpm in args.rpms for j in args.advance_ratios
        ]
    if not args.allow_local_destination and not Path("/media/inspire-data").is_mount():
        parser.error("/media/inspire-data is not mounted")
    geometry_path = ROOT / "Datasets/SDSC/optimization_config.toml"
    evaluation_path = ROOT / "sdsc_resume_config.toml"
    checkpoint = ROOT / "Datasets/SDSC/CST-GAN_50000.pth"
    geometry_config = tomllib.loads(geometry_path.read_text())
    config = tomllib.loads(evaluation_path.read_text())
    for settings in (geometry_config, config):
        options = settings["problem"].get("parametrization_kwargs", {})
        if options.get("thickness_parametrization") != THICKNESS_LAW:
            parser.error(f"SDSC sampling requires the {THICKNESS_LAW} thickness law")
    # The optimizer requires constraint references at initialization. The
    # placeholders below are never used or archived as constraints.
    problem_config = config["problem"]
    for key in ("reference_blade_path", "rpm_bounds", "advance_ratios"):
        problem_config.pop(key, None)
    archive_config = copy.deepcopy(config)
    problem_config.update(advance_ratios=[0.0], min_thrust=1.0, material_strength=1.0)
    # Workers keep geometry, acoustics and stress assembly on CPU; NeuralFoil
    # and surface stress recovery run in shared parent GPU services.
    neuralfoil_device = resolve_inference_device("auto")
    config["simulation"].update(
        device="cpu",
        neuralfoil_device=neuralfoil_device,
        torch_threads=args.threads_per_worker,
        blas_threads=args.threads_per_worker,
        bemt_workers=1,
        bemt_polar_workers=1,
        acoustic_batch_size=1,
    )
    bounds_setting = geometry_config["gan"].get("bounds", [-3.0, 3.0])
    config["gan"].update(
        device="cpu", bounds=bounds_setting, checkpoint=str(checkpoint)
    )
    archive_config["simulation"] = copy.deepcopy(config["simulation"])
    archive_config["gan"] = copy.deepcopy(config["gan"])
    generator = airfoil_generator.AirfoilGenerator.from_checkpoint(
        checkpoint, device="cpu", bounds=tuple(bounds_setting)
    )
    bounds = np.asarray(_bounds(geometry_config, generator.latent_dim), dtype=float)
    if grid is None:
        bounds = np.vstack([bounds, args.rpm_bounds, args.j_bounds])
    identity = {
        "schema": mode["schema"],
        "count": args.count,
        "seed": args.seed,
        "sampling": mode["sampling"],
        "bounds": bounds.tolist(),
        **(
            {"last_columns": ["rpm", "advance_ratio"]}
            if grid is None
            else {"operating_points": [list(point) for point in grid]}
        ),
        "geometry_config_sha256": digest(geometry_path),
        "evaluation_config_sha256": digest(evaluation_path),
        "checkpoint_sha256": digest(checkpoint),
        "generator_sha256": digest(Path(__file__)),
        "geometry_generator_sha256": digest(ROOT / "Datasets/SDSC/generate_blades.py"),
        "airfoil_generator_sha256": digest(Path(airfoil_generator.__file__)),
        "thickness_sha256": digest(Path(thickness.__file__)),
        "thickness_parametrization": THICKNESS_LAW,
        "evaluation_device": "cpu",
        "neuralfoil_device": neuralfoil_device,
        "stress_recovery_device": neuralfoil_device,
        "evaluator_sha256": digest(ROOT / "evaluate_blade_dataset.py"),
        "archive": mode["archive"],
    }
    stage, destination = args.stage.resolve(), args.destination.resolve()
    if stage == destination:
        parser.error("Stage and destination must differ")
    stage.mkdir(parents=True, exist_ok=True)
    destination.mkdir(parents=True, exist_ok=True)
    manifest(stage, identity)
    manifest(destination, identity)
    sampler = qmc.LatinHypercube(d=len(bounds), seed=args.seed)
    designs = qmc.scale(sampler.random(args.count), bounds[:, 0], bounds[:, 1])
    end = min(args.count, args.start + args.limit) if args.limit else args.count
    tasks = []
    for index in range(args.start, end):
        name = f"blade_{index:06d}.pkl"
        staged, final = stage / name, destination / name
        if staged.exists():
            transfer_result(staged, destination)
        if not final.exists():
            tasks.append((index, designs[index], args.seed))
    if not tasks:
        print("All requested samples are already complete.", flush=True)
        return
    workers = min(args.workers, len(tasks))
    print(
        f"Evaluating {len(tasks)} blades x {len(grid) if grid else 1} operating "
        f"point(s) with {workers} CPU processes, {args.threads_per_worker} "
        f"thread(s) per process; NeuralFoil: {neuralfoil_device}.",
        flush=True,
    )
    initializer_args = (
        config,
        geometry_config,
        archive_config,
        stage,
        args.threads_per_worker,
        grid,
    )
    shared_cuda = neuralfoil_device.startswith("cuda")
    with (
        NeuralFoilService() if shared_cuda else nullcontext() as service,
        StressRecoveryService() if shared_cuda else nullcontext() as stress_service,
    ):
        connection = (service.address, service.authkey) if service else None
        stress_connection = (
            (stress_service.address, stress_service.authkey, neuralfoil_device)
            if stress_service
            else None
        )
        worker_args = (*initializer_args, connection, stress_connection)
        with tqdm(
            total=len(tasks), desc=f"{mode['version']} blades", unit="sample"
        ) as progress:
            # Use a child even for one GPU worker so the parent never connects
            # its service client to itself and can shut down cleanly.
            if workers == 1 and not shared_cuda:
                initialize_worker(*worker_args)
                for staged in map(evaluate_sample, tasks):
                    transfer_result(staged, destination)
                    progress.update(1)
            else:
                with ProcessPoolExecutor(
                    max_workers=workers,
                    mp_context=mp.get_context("spawn"),
                    initializer=initialize_worker,
                    initargs=worker_args,
                ) as executor:
                    for staged in completed_results(executor, tasks, workers):
                        transfer_result(staged, destination)
                        progress.update(1)


if __name__ == "__main__":
    main()
