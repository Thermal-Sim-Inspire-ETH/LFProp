"""Sample SDSC geometry, RPM and advance ratio jointly and archive evaluations.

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

from evaluate_blade_dataset import evaluate_blade, snapshot, transfer_result
from LFProp.Optimize.common.launcher import _build_configured_problem
from LFProp.Analyze._neuralfoil_torch import resolve_inference_device
from LFProp.Analyze._neuralfoil_service import NeuralFoilService, connect_worker
from LFProp.Analyze._stress_service import StressRecoveryService, connect_stress_worker

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'Datasets/SDSC'))
from generate_blades import _blade, _bounds, AirfoilGenerator  # noqa: E402

_WORKER = None


def initialize_worker(config, geometry_config, archive_config, stage, threads, service=None, stress_service=None):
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
    _WORKER = (problem, geometry_config, archive_config, Path(stage), threads)


def evaluate_sample(task):
    """Write locally and return only the path, avoiding large IPC payloads."""
    i, design, seed = task
    problem, geometry_config, archive_config, stage, threads = _WORKER
    blade = _blade(design[:-2], problem.gan, geometry_config)
    blade['design_rpm'] = float(design[-2])
    blade['metadata'] = {'dataset': {'sample_index': i, 'sampling': 'joint_latin_hypercube',
                                  'seed': seed, 'design_vector': design[:-2].tolist(),
                                  'rpm': float(design[-2]), 'advance_ratio': float(design[-1])}}
    if 'thickness_distribution' in blade:
        blade['metadata']['thickness'] = blade.pop('thickness_distribution')
    record = evaluate_blade(problem, blade, operating_point=(design[-2], design[-1]))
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
    parser.add_argument('--count', type=int, default=100000)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--rpm-bounds', type=float, nargs=2, default=[3000., 15000.])
    parser.add_argument('--j-bounds', type=float, nargs=2, default=[0., .6])
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--workers', type=int, default=1, help='Independent CPU blade-evaluation processes.')
    parser.add_argument('--threads-per-worker', type=int, default=1, help='PyTorch/BLAS threads in each process.')
    parser.add_argument('--stage', type=Path, default=ROOT / 'Datasets/SDSC/evaluations_v7_staging')
    parser.add_argument('--destination', type=Path, default=Path('/media/inspire-data/Teams/Groups/ThermalSim/Projects/Public/BAZL Propeller/SDSC/evaluation_v7'))
    parser.add_argument('--allow-local-destination', action='store_true', help='Allow a non-NAS destination for testing.')
    args = parser.parse_args()
    if args.workers < 1 or args.threads_per_worker < 1:
        parser.error('Workers and threads-per-worker must be positive')
    # Spawned processes inherit these before importing NumPy/PyTorch.
    for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[variable] = str(args.threads_per_worker)
    if args.count < 1 or args.start < 0 or args.start >= args.count or (args.limit is not None and args.limit < 1):
        parser.error('Invalid count, start or limit')
    if not (0 < args.rpm_bounds[0] < args.rpm_bounds[1] and 0 <= args.j_bounds[0] < args.j_bounds[1]):
        parser.error('Invalid RPM or J bounds')
    if not args.allow_local_destination and not Path('/media/inspire-data').is_mount():
        parser.error('/media/inspire-data is not mounted')
    geometry_path = ROOT / 'Datasets/SDSC/optimization_config.toml'
    evaluation_path = ROOT / 'sdsc_resume_config.toml'
    checkpoint = ROOT / 'Datasets/SDSC/CST-GAN_50000.pth'
    geometry_config = tomllib.loads(geometry_path.read_text())
    config = tomllib.loads(evaluation_path.read_text())
    for settings in (geometry_config, config):
        if settings['problem'].get('parametrization_kwargs', {}).get('thickness_parametrization') != 'bounded_bernstein_exponential':
            parser.error('SDSC v7 requires the bounded_bernstein_exponential thickness law')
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
    bounds = np.vstack([_bounds(geometry_config, generator.latent_dim), args.rpm_bounds, args.j_bounds])
    identity = {
        'schema': 'sdsc-v7-bounded-thickness-single-operating-point-1', 'count': args.count,
        'seed': args.seed, 'sampling': 'joint_latin_hypercube',
        'bounds': bounds.tolist(), 'last_columns': ['rpm', 'advance_ratio'],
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
        'archive': 'one geometry and one operating point per blade file; no RPM search or optimizer objectives/constraints',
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
    print(f'Evaluating {len(tasks)} blades with {workers} CPU processes, '
          f'{args.threads_per_worker} thread(s) per process; NeuralFoil: {neuralfoil_device}.', flush=True)
    initializer_args = (config, geometry_config, archive_config, stage, args.threads_per_worker)
    shared_cuda = neuralfoil_device.startswith('cuda')
    with (NeuralFoilService() if shared_cuda else nullcontext()) as service, \
         (StressRecoveryService() if shared_cuda else nullcontext()) as stress_service:
        connection = (service.address, service.authkey) if service else None
        stress_connection = (stress_service.address, stress_service.authkey, neuralfoil_device) if stress_service else None
        worker_args = (*initializer_args, connection, stress_connection)
        with tqdm(total=len(tasks), desc='v7 samples', unit='sample') as progress:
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
