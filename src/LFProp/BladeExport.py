from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Protocol
import pickle

import numpy as np
import torch

from PropGen.DictGenerator import generate_blade_dict


class ProblemLike(Protocol):
    """Protocol for problem objects exposing blade geometry inputs."""

    gan: Any
    r_hub: float
    r_tip: float
    parametrization: str
    parametrization_kwargs: dict[str, Any]
    n_sections: int
    n_blades: int


def export_blades_after_run(
    pkl_path: str | Path,
    problem: ProblemLike,
    checkpoint: Optional[Any] = None,
) -> Path:
    """Export blade dictionaries from an optimization run pickle.

    Blades are saved to a folder at the same level as the pickle file, using
    the pickle's stem (filename without extension) as the folder name.

    Args:
        pkl_path: Path to the run pickle produced by the optimizer.
        problem: Object exposing gan, r_hub, and r_tip attributes.
        checkpoint: Optional checkpoint to persist alongside the blades.

    Returns:
        Path to the folder containing the exported blades.
    """
    pkl_path = Path(pkl_path)
    if not pkl_path.is_file():
        raise FileNotFoundError(f'Run pickle not found: {pkl_path}')

    with pkl_path.open('rb') as handle:
        run_data = pickle.load(handle)

    # Support both RunResult objects and dict payloads.
    x_data = _extract_run_data(run_data, key='X')
    if x_data is None:
        raise ValueError('Run pickle does not contain an "X" array.')

    if checkpoint is None:
        checkpoint = _extract_run_data(run_data, key='checkpoint')

    # Create output folder at the same level as the pickle, named after it
    output_dir = pkl_path.parent / pkl_path.stem
    output_dir.mkdir(parents=True, exist_ok=True)

    if checkpoint is not None:
        torch.save(checkpoint, output_dir / 'checkpoint.pth')

    generated_blades = generate_blade_dict(
        x=_as_numpy(x_data),
        parametrization=problem.parametrization,
        gan=problem.gan,
        r_hub=problem.r_hub,
        r_tip=problem.r_tip,
        n_sections=problem.n_sections,
        n_blades=problem.n_blades,
        parametrization_kwargs=problem.parametrization_kwargs,
    )
    blade_dicts = (
        generated_blades
        if isinstance(generated_blades, list)
        else [generated_blades]
    )
    for idx, blade_dict in enumerate(blade_dicts):
        blade_path = output_dir / f'Pareto{idx + 1}.pkl'
        with blade_path.open('wb') as handle:
            pickle.dump(blade_dict, handle, protocol=pickle.HIGHEST_PROTOCOL)
    print(output_dir)
    return output_dir


def _extract_run_data(run_data: Any, key: str) -> Any:
    """Retrieve a field from a RunResult-like object or dict."""
    if isinstance(run_data, dict):
        return run_data.get(key)
    return getattr(run_data, key, None)


def _as_numpy(values: Any) -> np.ndarray:
    """Normalize candidate arrays to NumPy for downstream processing."""
    if torch.is_tensor(values):
        return values.detach().cpu().numpy()
    if isinstance(values, np.ndarray):
        return values
    return np.asarray(values)
