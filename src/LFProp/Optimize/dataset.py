"""Generate reproducible, externally shareable blade-dictionary datasets."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import qmc

from ..propeller import Propeller
from .launcher import build_problem_from_config


def sample_design_vectors(problem: Any, count: int, seed: int) -> np.ndarray:
    """Latin-hypercube sample a problem's complete bounded design space."""
    if count < 1:
        raise ValueError("count must be positive.")
    bounds = problem.bounds.detach().cpu().numpy()
    sampler = qmc.LatinHypercube(d=problem.dim, seed=seed)
    return qmc.scale(sampler.random(count), bounds[0], bounds[1])


def generate_blade_dataset(
    config_path: str | Path,
    output_dir: str | Path,
    *,
    checkpoint_path: str | Path | None = None,
    gan_overrides: dict[str, Any] | None = None,
    count: int = 10_000,
    seed: int = 0,
    shard_size: int = 100,
    validate: bool = True,
) -> Path:
    """Generate blade dictionaries in bounded pickle shards plus a JSON manifest."""
    if shard_size < 1:
        raise ValueError("shard_size must be positive.")
    config_path = Path(config_path).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output_dir}")

    problem = build_problem_from_config(
        config_path,
        checkpoint_path=checkpoint_path,
        gan_overrides=gan_overrides,
    )
    designs = sample_design_vectors(problem, count, seed)
    shard_records: list[dict[str, Any]] = []

    for shard_start in range(0, count, shard_size):
        shard_designs = designs[shard_start : shard_start + shard_size]
        shapes, rpms, tip_radii = problem.decode_design_variables(shard_designs)
        blades = []
        for local_index, (shape, rpm, tip_radius) in enumerate(
            zip(shapes, rpms, tip_radii, strict=True)
        ):
            sample_index = shard_start + local_index
            blade = problem._generate_blade_dict(shape, rpm, float(tip_radius))
            blade["metadata"]["dataset"] = {
                "sample_index": sample_index,
                "sampling": "latin_hypercube",
                "seed": seed,
                "design_vector": shard_designs[local_index].tolist(),
            }
            if validate:
                Propeller(
                    blade,
                    environment=problem.environment,
                    simulation=problem.simulation,
                )
            blades.append(blade)

        shard_name = f"blades_{shard_start:05d}_{shard_start + len(blades) - 1:05d}.pkl"
        with (output_dir / shard_name).open("wb") as handle:
            pickle.dump(blades, handle, protocol=pickle.HIGHEST_PROTOCOL)
        shard_records.append(
            {"file": shard_name, "start": shard_start, "count": len(blades)}
        )

    manifest = {
        "schema_version": 2,
        "count": count,
        "seed": seed,
        "sampling": "latin_hypercube",
        "config": config_path.name,
        "checkpoint": (
            None if checkpoint_path is None else Path(checkpoint_path).name
        ),
        "gan_overrides": dict(gan_overrides or {}),
        "validated_with_propeller_constructor": validate,
        "shards": shard_records,
    }
    with (output_dir / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")
    return output_dir
