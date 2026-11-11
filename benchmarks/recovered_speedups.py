"""Compare seeded full-population evaluations; run from repository root."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from LFProp.Optimize.common.launcher import build_problem_from_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    problem = build_problem_from_config(Path('optimization_ffd_parent_config.toml'))
    problem.bemt_workers = args.workers
    rng = np.random.default_rng(42)
    x = rng.uniform(-0.0002, 0.0002, size=(8, problem.dim))
    x[0] = 0
    x = torch.as_tensor(x, dtype=torch.float64)
    timings, outputs = [], []
    for repeat in range(3):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        y = problem(x, run_index=1, generation=repeat + 1, evaluation_start=1)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        timings.append(time.perf_counter() - start)
        outputs.append(y.detach().cpu().tolist())
        print(f'repeat={repeat} seconds={timings[-1]:.3f}', flush=True)
    Path(args.output).write_text(json.dumps(dict(workers=args.workers, seconds=timings, outputs=outputs, cuda=torch.cuda.is_available()), indent=2))


if __name__ == '__main__':
    main()
