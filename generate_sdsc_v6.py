"""Sample SDSC geometry, RPM and advance ratio jointly and archive evaluations.

The same seed, count, bounds, configuration and checkpoint must be used to
resume. Only run against a trusted mounted destination and trusted inputs.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import pickle
import sys
import tomllib
from pathlib import Path

import numpy as np
from scipy.stats import qmc
from tqdm import tqdm

from evaluate_blade_dataset import evaluate_blade, snapshot, transfer_result
from LFProp.Optimize.common.launcher import _build_configured_problem

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'Datasets/SDSC'))
from generate_blades import _blade, _bounds, AirfoilGenerator  # noqa: E402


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
    parser.add_argument('--stage', type=Path, default=ROOT / 'Datasets/SDSC/evaluations_v6_staging')
    parser.add_argument('--destination', type=Path, default=Path('/media/inspire-data/Teams/Groups/ThermalSim/Projects/Public/BAZL Propeller/SDSC/evaluation_v6'))
    parser.add_argument('--allow-local-destination', action='store_true', help='Allow a non-NAS destination for testing.')
    args = parser.parse_args()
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
    archive_config = copy.deepcopy(config)
    archive_config['problem'].pop('reference_blade_path', None)
    archive_config['problem'].pop('rpm_bounds', None)
    archive_config['problem'].pop('advance_ratios', None)
    # The optimizer requires constraint references at initialization. These
    # placeholders are never used or archived as constraints in this dataset.
    problem_config = config['problem']
    problem_config.pop('reference_blade_path', None)
    problem_config.pop('rpm_bounds', None)
    problem_config['advance_ratios'] = [0.0]
    problem_config['min_thrust'] = 1.0
    problem_config['material_strength'] = 1.0
    config['gan']['checkpoint'] = str(checkpoint)
    generator = AirfoilGenerator.from_checkpoint(
        checkpoint, device='cpu', bounds=tuple(geometry_config['gan'].get('bounds', (-3.0, 3.0)))
    )
    bounds = np.vstack([_bounds(geometry_config, generator.latent_dim), args.rpm_bounds, args.j_bounds])
    identity = {
        'schema': 'sdsc-v6-single-operating-point-1', 'count': args.count,
        'seed': args.seed, 'sampling': 'joint_latin_hypercube',
        'bounds': bounds.tolist(), 'last_columns': ['rpm', 'advance_ratio'],
        'geometry_config_sha256': digest(geometry_path),
        'evaluation_config_sha256': digest(evaluation_path),
        'checkpoint_sha256': digest(checkpoint),
        'generator_sha256': digest(Path(__file__)),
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
    problem = None
    for i in tqdm(range(args.start, end), desc='v6 samples', unit='sample'):
        name = f'blade_{i:06d}.pkl'
        staged, final = stage / name, destination / name
        if staged.exists():
            transfer_result(staged, destination)
        if final.exists():
            continue
        if problem is None:
            problem = _build_configured_problem(config, ROOT)
        design = designs[i]
        blade = _blade(design[:-2], generator, geometry_config)
        blade['design_rpm'] = float(design[-2])
        blade['metadata'] = {'dataset': {'sample_index': i, 'sampling': 'joint_latin_hypercube', 'seed': args.seed, 'design_vector': design[:-2].tolist(), 'rpm': float(design[-2]), 'advance_ratio': float(design[-1])}}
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
                item['result'] = {
                    'max_von_mises_stress_pa': float(values.flat[index]),
                    'location': np.asarray(state['points']).reshape(-1, 3)[index],
                    'point_index': index,
                }
        record.update(index=i, config=archive_config, environment=snapshot(problem.environment), simulation=snapshot(problem.simulation), observers=snapshot(problem.r_observers))
        temp = staged.with_suffix('.pkl.tmp')
        with temp.open('wb') as f:
            pickle.dump(record, f, protocol=pickle.HIGHEST_PROTOCOL)
        temp.replace(staged)
        transfer_result(staged, destination)


if __name__ == '__main__':
    main()
