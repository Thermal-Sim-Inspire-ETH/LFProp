from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch


class ProblemLike(Protocol):
    """Protocol for problem objects exposing blade geometry inputs."""

    gan: Any
    r_hub: float
    r_tip: float | None
    parametrization: str
    parametrization_kwargs: dict[str, Any]
    n_airfoils: int
    airfoil_interpolation: str
    n_sections: int
    n_blades: int
    dim: int

    def generate_blade_dicts(self, x: Any) -> list[dict[str, Any]]:
        """Reconstruct blade dictionaries from full optimization vectors."""
        ...


def export_blades_after_run(
    pkl_path: str | Path,
    problem: ProblemLike,
    checkpoint: Any | None = None,
) -> Path:
    """Export blade dictionaries from an optimization run pickle.

    Blades are saved to a folder at the same level as the pickle file, using
    the pickle's stem (filename without extension) as the folder name.

    Args:
        pkl_path: Path to the run pickle produced by the optimizer.
        problem: Object that can reconstruct geometries from full design vectors.
        checkpoint: Optional checkpoint to persist alongside the blades.

    Returns:
        Path to the folder containing the exported blades.
    """
    pkl_path = Path(pkl_path)
    if not pkl_path.is_file():
        raise FileNotFoundError(f"Run pickle not found: {pkl_path}")

    with pkl_path.open("rb") as handle:
        run_data = pickle.load(handle)

    if not isinstance(run_data, dict):
        raise ValueError("Run pickle must contain a dictionary payload.")

    x_data = run_data.get("X")
    if x_data is None:
        raise ValueError('Run pickle does not contain an "X" array.')

    x_array = _as_numpy(x_data)
    if x_array.ndim != 2:
        raise ValueError(
            f'Run pickle "X" must be two-dimensional; got shape {x_array.shape}.'
        )
    expected_parameter_count = int(problem.dim)
    if x_array.shape[1] != expected_parameter_count:
        raise ValueError(
            "Run pickle parameter count does not match the reconstruction "
            f"problem: X has {x_array.shape[1]} columns, but the problem expects "
            f"{expected_parameter_count}. Check n_airfoils, GAN latent/noise "
            "dimensions, parametrization, parametrization_kwargs, and whether "
            "RPM/tip-radius bounds are enabled."
        )

    if checkpoint is None:
        checkpoint = run_data.get("checkpoint")

    # Create output folder at the same level as the pickle, named after it
    output_dir = pkl_path.parent / pkl_path.stem
    output_dir.mkdir(parents=True, exist_ok=True)

    if checkpoint is not None:
        torch.save(checkpoint, output_dir / "checkpoint.pth")

    blade_dicts = problem.generate_blade_dicts(x_array)
    for idx, blade_dict in enumerate(blade_dicts):
        # Keep the on-disk geometry contract self-contained.  Older/custom
        # reconstruction problems may return the section data without the
        # physical hub and tip radii, although downstream CAD exporters need
        # both values even for a parts-only export.
        blade_dict = _with_required_radii(blade_dict, problem)
        blade_path = output_dir / f"Pareto{idx + 1}.pkl"
        with blade_path.open("wb") as handle:
            pickle.dump(blade_dict, handle, protocol=pickle.HIGHEST_PROTOCOL)
    print(output_dir)
    return output_dir


def _as_numpy(values: Any) -> np.ndarray:
    """Normalize candidate arrays to NumPy for downstream processing."""
    if torch.is_tensor(values):
        return values.detach().cpu().numpy()
    if isinstance(values, np.ndarray):
        return values
    return np.asarray(values)


def _with_required_radii(
    blade_dict: dict[str, Any],
    problem: ProblemLike,
) -> dict[str, Any]:
    """Return an export-ready geometry with explicit hub and tip radii."""
    exported = dict(blade_dict)

    if "hub_radius" not in exported:
        exported["hub_radius"] = float(exported.get("r_hub", problem.r_hub))

    if "tip_radius" not in exported:
        legacy_tip = exported.get("r_tip")
        if legacy_tip is not None:
            exported["tip_radius"] = float(legacy_tip)
        elif problem.r_tip is not None:
            exported["tip_radius"] = float(problem.r_tip)
        elif "r" in exported:
            radii = np.asarray(exported["r"], dtype=float)
            if radii.size == 0:
                raise ValueError("Cannot infer tip_radius from an empty 'r' array.")
            exported["tip_radius"] = float(np.max(radii))
        else:
            raise KeyError(
                "Generated blade dictionary is missing 'tip_radius'; it cannot "
                "be inferred because the problem has no fixed tip radius and "
                "the dictionary contains no radial stations."
            )

    return exported
