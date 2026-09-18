"""Command-line entry point for LFProp optimization."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from .OptimizationLauncher import run_optimization_from_config


def build_parser() -> argparse.ArgumentParser:
    """Build the ``lfprop-optimize`` argument parser."""
    parser = argparse.ArgumentParser(
        description="Run a configured LFProp multi-objective optimization.",
    )
    parser.add_argument(
        "config",
        type=Path,
        nargs="?",
        default=Path("optimization_config.toml"),
        help="Optimization TOML file (default: optimization_config.toml).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Run optimization from the selected TOML configuration."""
    args = build_parser().parse_args(argv)
    run_optimization_from_config(args.config)


if __name__ == "__main__":
    main()
