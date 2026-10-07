"""Generate a shareable dataset of Propeller-compatible blade dictionaries."""

from __future__ import annotations

import argparse
from pathlib import Path

from LFProp.Optimize.dataset import generate_blade_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--config", type=Path, default=Path("optimization_config.toml"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--latent-dim", type=int)
    parser.add_argument("--noise-dim", type=int)
    parser.add_argument("--bezier-degree", type=int)
    parser.add_argument("--airfoil-points", type=int)
    parser.add_argument("--count", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--shard-size", type=int, default=100)
    parser.add_argument("--no-validate", action="store_true")
    args = parser.parse_args()
    gan_overrides = {
        name: value
        for name, value in {
            "latent_dim": args.latent_dim,
            "noise_dim": args.noise_dim,
            "bezier_degree": args.bezier_degree,
            "n_points": args.airfoil_points,
        }.items()
        if value is not None
    }

    output_dir = generate_blade_dataset(
        args.config,
        args.output_dir,
        checkpoint_path=args.checkpoint,
        gan_overrides=gan_overrides,
        count=args.count,
        seed=args.seed,
        shard_size=args.shard_size,
        validate=not args.no_validate,
    )
    print(output_dir)


if __name__ == "__main__":
    main()
