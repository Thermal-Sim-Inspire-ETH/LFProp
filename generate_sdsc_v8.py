"""LHS-sample SDSC geometries and evaluate each on a full RPM x J grid.

Every blade file holds one geometry evaluated at all grid operating points
(one shared stress batch), plus the NeuralFoil surface pressure distribution
used as the structural load: ``surface_pressure`` with ``pressure_pa`` of
shape [operating point, station, side (upper, lower), x/c] in Pa (gauge,
relative to freestream static pressure) and ``cp`` = 1 - (Ue/Vrel)^2.

The same seed, count, bounds, configuration and checkpoint must be used to
resume. Only run against a trusted mounted destination and trusted inputs.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import multiprocessing as mp
import os
import pickle
import sys
import tomllib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from contextlib import nullcontext

import numpy as np
from scipy.stats import qmc
from tqdm import tqdm

from unittest.mock import patch

from evaluate_blade_dataset import evaluate_blade, snapshot, transfer_result
from LFProp.Analyze import _structural_pressure
from LFProp.Optimize.common.launcher import _build_configured_problem
from LFProp.Analyze._neuralfoil_torch import resolve_inference_device
from LFProp.Analyze._neuralfoil_service import NeuralFoilService, connect_worker
from LFProp.Analyze._stress_service import StressRecoveryService, connect_stress_worker

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'Datasets/SDSC'))
from generate_blades import _blade, _bounds, AirfoilGenerator  # noqa: E402

_WORKER = None


def initialize_worker(config, geometry_config, archive_config, stage, threads, grid, service=None, stress_service=None):
    """Each process owns its evaluator; evaluate_blade patches process-local state."""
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


def capture_surface_pressure(target, original=_structural_pressure.surface_pressure_batch):
    """Wrap the stress model's pressure input so the archive matches it exactly."""
    def capture(calculator, cases, pressure=None, pressure_x=None):
        values, x, confidence = original(calculator, cases, pressure, pressure_x)
        speed = np.array([[float(row.relative_velocity) for _, row in source.solution_for(rpm, v).iterrows()]
                          for source, rpm, v in cases])
        q = 0.5*calculator.propeller.environment.rho*speed**2
        with np.errstate(divide='ignore', invalid='ignore'):
            cp = np.where(q[:, :, None, None] > 0, values/q[:, :, None, None], np.nan)
        mask = np.asarray(calculator.propeller.aerodynamic_section_mask, dtype=bool)
        cp[:, ~mask] = np.nan
        target.append({'rpm': np.array([rpm for _, rpm, _ in cases]),
                       'v_inf': np.array([v for _, _, v in cases]),
                       'r': np.asarray(calculator.geometry['r'], dtype=float).copy(),
                       'x_over_c': np.asarray(x, dtype=float).copy(), 'sides': ['upper', 'lower'],
                       'pressure_pa': np.asarray(values, dtype=float).copy(), 'cp': cp,
                       'dynamic_pressure_pa': q, 'relative_velocity': speed,
                       'aerodynamic_section_mask': mask, 'analysis_confidence': np.asarray(confidence).copy()})
        return values, x, confidence
    return capture


def evaluate_sample(task):
    """Write locally and return only the path, avoiding large IPC payloads."""
    i, design, seed = task
    problem, geometry_config, archive_config, stage, threads, grid = _WORKER
    blade = _blade(design, problem.gan, geometry_config)
    blade['metadata'] = {'dataset': {'sample_index': i, 'sampling': 'latin_hypercube_geometry_full_operating_grid',
                                  'seed': seed, 'design_vector': design.tolist(),
                                  'operating_points': [list(point) for point in grid]}}
    if 'thickness_distribution' in blade:
        blade['metadata']['thickness'] = blade.pop('thickness_distribution')
    pressures = []
    with patch.object(_structural_pressure, 'surface_pressure_batch', capture_surface_pressure(pressures)):
        record = evaluate_blade(problem, blade, operating_points=grid)
    record['operating_points'] = [{'rpm': rpm, 'advance_ratio': j} for rpm, j in grid]
    record['surface_pressure'] = pressures[-1] if pressures else None
    if record['surface_pressure'] is not None:
        record['surface_pressure']['advance_ratio'] = np.array([j for _, j in grid])
    for item in record['stress']:
        if item['result'] is not None:
            state = item['result']['state']
            values = np.asarray(state['von_mises_stress'])
            if not np.isfinite(values).any():
                item['result'] = {'max_von_mises_stress_pa': float('nan'), 'location': None, 'point_index': None}
                continue
            index = int(np.nanargmax(values))
            item['result'] = {'max_von_mises_stress_pa': float(values.flat[index]),
                              'location': np.asarray(state['points']).reshape(-1, 3)[index],
                              'point_index': index}
    record.update(index=i, config=archive_config, environment=snapshot(problem.environment),
                  simulation=snapshot(problem.simulation), observers=snapshot(problem.r_observers),
                  execution={'pid': os.getpid(), 'threads_per_worker': threads, 'device': 'cpu',
                             'neuralfoil_device': problem.neuralfoil_device,
                             'stress_recovery_device': problem.neuralfoil_device})
    staged = stage / f'blade_{i:06d}.pkl'
    temporary = staged.with_suffix('.pkl.tmp')
    with temporary.open('wb') as handle:
        pickle.dump(record, handle, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(staged)
    return staged


def completed_results(executor, tasks, worker_count, function=evaluate_sample):
    """Bound queued work to twice the worker count, regardless of dataset size."""
    tasks = iter(tasks)
    pending = set()
    for _ in range(2*worker_count):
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
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def manifest(directory, identity):
    path = directory / 'manifest.json'
    if path.exists():
        if json.loads(path.read_text()) != identity:
            raise ValueError(f'Incompatible existing manifest: {path}')
    else:
        if any(directory.iterdir()):
            raise ValueError(f'Refusing nonempty directory without manifest: {directory}')
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(identity, indent=2) + '\n')
        tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--count', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--rpms', type=float, nargs='+', default=[3000., 5000., 7000.])
    parser.add_argument('--advance-ratios', type=float, nargs='+', default=[0., .3, .6])
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--workers', type=int, default=1, help='Independent CPU blade-evaluation processes.')
    parser.add_argument('--threads-per-worker', type=int, default=1, help='PyTorch/BLAS threads in each process.')
    parser.add_argument('--stage', type=Path, default=ROOT / 'Datasets/SDSC/evaluations_v8_staging')
    parser.add_argument('--destination', type=Path, default=Path('/media/inspire-data/Teams/Groups/ThermalSim/Projects/Public/BAZL Propeller/SDSC/evaluation_v8'))
    parser.add_argument('--allow-local-destination', action='store_true', help='Allow a non-NAS destination for testing.')
    args = parser.parse_args()
    if args.workers < 1 or args.threads_per_worker < 1:
        parser.error('Workers and threads-per-worker must be positive')
    # Spawned processes inherit these before importing NumPy/PyTorch.
    for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[variable] = str(args.threads_per_worker)
    if args.count < 1 or args.start < 0 or args.start >= args.count or (args.limit is not None and args.limit < 1):
        parser.error('Invalid count, start or limit')
    if min(args.rpms) <= 0 or min(args.advance_ratios) < 0:
        parser.error('RPMs must be positive and advance ratios nonnegative')
    grid = [(float(rpm), float(j)) for rpm in args.rpms for j in args.advance_ratios]
    if not args.allow_local_destination and not Path('/media/inspire-data').is_mount():
        parser.error('/media/inspire-data is not mounted')
    geometry_path = ROOT / 'Datasets/SDSC/optimization_config.toml'
    evaluation_path = ROOT / 'sdsc_resume_config.toml'
    checkpoint = ROOT / 'Datasets/SDSC/CST-GAN_50000.pth'
    geometry_config = tomllib.loads(geometry_path.read_text())
    config = tomllib.loads(evaluation_path.read_text())
    for settings in (geometry_config, config):
        if settings['problem'].get('parametrization_kwargs', {}).get('thickness_parametrization') != 'bounded_bernstein_exponential':
            parser.error('SDSC v8 requires the bounded_bernstein_exponential thickness law')
    archive_config = copy.deepcopy(config)
    archive_config['problem'].pop('reference_blade_path', None)
    archive_config['problem'].pop('rpm_bounds', None)
    archive_config['problem'].pop('advance_ratios', None)
    # Workers keep geometry, acoustics and stress assembly on CPU; NeuralFoil
    # and surface stress recovery run in shared parent GPU services.
    neuralfoil_device = resolve_inference_device('auto')
    config['simulation'].update(device='cpu', neuralfoil_device=neuralfoil_device,
                                torch_threads=args.threads_per_worker,
                                blas_threads=args.threads_per_worker,
                                bemt_workers=1, bemt_polar_workers=1, acoustic_batch_size=1)
    config['gan']['device'] = 'cpu'
    config['gan']['bounds'] = geometry_config['gan'].get('bounds', [-3., 3.])
    archive_config['simulation'] = copy.deepcopy(config['simulation'])
    # The optimizer requires constraint references at initialization. These
    # placeholders are never used or archived as constraints in this dataset.
    problem_config = config['problem']
    problem_config.pop('reference_blade_path', None)
    problem_config.pop('rpm_bounds', None)
    problem_config['advance_ratios'] = [0.0]
    problem_config['min_thrust'] = 1.0
    problem_config['material_strength'] = 1.0
    config['gan']['checkpoint'] = str(checkpoint)
    archive_config['gan'] = copy.deepcopy(config['gan'])
    generator = AirfoilGenerator.from_checkpoint(
        checkpoint, device='cpu', bounds=tuple(geometry_config['gan'].get('bounds', (-3.0, 3.0)))
    )
    bounds = np.asarray(_bounds(geometry_config, generator.latent_dim), dtype=float)
    identity = {
        'schema': 'sdsc-v8-bounded-thickness-operating-grid-surface-pressure-1', 'count': args.count,
        'seed': args.seed, 'sampling': 'latin_hypercube_geometry_full_operating_grid',
        'bounds': bounds.tolist(), 'operating_points': [list(point) for point in grid],
        'geometry_config_sha256': digest(geometry_path),
        'evaluation_config_sha256': digest(evaluation_path),
        'checkpoint_sha256': digest(checkpoint),
        'generator_sha256': digest(Path(__file__)),
        'geometry_generator_sha256': digest(ROOT / 'Datasets/SDSC/generate_blades.py'),
        'airfoil_generator_sha256': digest(ROOT / 'Datasets/SDSC/airfoil_generator.py'),
        'thickness_sha256': digest(ROOT / 'Datasets/SDSC/thickness.py'),
        'thickness_parametrization': 'bounded_bernstein_exponential',
        'evaluation_device': 'cpu',
        'neuralfoil_device': neuralfoil_device,
        'stress_recovery_device': neuralfoil_device,
        'evaluator_sha256': digest(ROOT / 'evaluate_blade_dataset.py'),
        'archive': ('one geometry per blade file evaluated at every RPM x J grid point; '
                    'includes NeuralFoil surface pressure [point, station, side, x/c]; '
                    'no RPM search or optimizer objectives/constraints'),
    }
    stage, destination = args.stage.resolve(), args.destination.resolve()
    if stage == destination:
        parser.error('Stage and destination must differ')
    stage.mkdir(parents=True, exist_ok=True)
    destination.mkdir(parents=True, exist_ok=True)
    manifest(stage, identity)
    manifest(destination, identity)
    designs = qmc.scale(qmc.LatinHypercube(d=len(bounds), seed=args.seed).random(args.count), bounds[:, 0], bounds[:, 1])
    end = min(args.count, args.start + args.limit) if args.limit else args.count
    tasks = []
    for i in range(args.start, end):
        name = f'blade_{i:06d}.pkl'
        staged, final = stage / name, destination / name
        if staged.exists():
            transfer_result(staged, destination)
        if not final.exists():
            tasks.append((i, designs[i], args.seed))
    if not tasks:
        print('All requested samples are already complete.', flush=True)
        return
    workers = min(args.workers, len(tasks))
    print(f'Evaluating {len(tasks)} geometries x {len(grid)} operating points with {workers} CPU processes, '
          f'{args.threads_per_worker} thread(s) per process; NeuralFoil: {neuralfoil_device}.', flush=True)
    initializer_args = (config, geometry_config, archive_config, stage, args.threads_per_worker, grid)
    shared_cuda = neuralfoil_device.startswith('cuda')
    with (NeuralFoilService() if shared_cuda else nullcontext()) as service, \
         (StressRecoveryService() if shared_cuda else nullcontext()) as stress_service:
        connection = (service.address, service.authkey) if service else None
        stress_connection = (stress_service.address, stress_service.authkey, neuralfoil_device) if stress_service else None
        worker_args = (*initializer_args, connection, stress_connection)
        with tqdm(total=len(tasks), desc='v8 geometries', unit='sample') as progress:
            # Use a child even for one GPU worker so the parent never connects
            # its service client to itself and can shut down cleanly.
            if workers == 1 and not shared_cuda:
                initialize_worker(*worker_args)
                for staged in map(evaluate_sample, tasks):
                    transfer_result(staged, destination)
                    progress.update(1)
            else:
                with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn'),
                                         initializer=initialize_worker, initargs=worker_args) as executor:
                    for staged in completed_results(executor, tasks, workers):
                        transfer_result(staged, destination)
                        progress.update(1)




if __name__ == '__main__':
    main()
