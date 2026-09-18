"""Command-line entry point for aerodynamic propeller analysis."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from .Aerodynamics import BEMT
from .Propeller import Propeller
from .Utils import Environment, Simulation, load_propeller_geometry


def build_parser() -> argparse.ArgumentParser:
    """Build the ``lfprop-analyze`` argument parser."""
    parser = argparse.ArgumentParser(
        description="Run a FastBEMT aerodynamic analysis from a geometry pickle.",
    )
    parser.add_argument(
        "geometry",
        type=Path,
        help="PropGen-compatible propeller geometry pickle.",
    )
    parser.add_argument(
        "--rpm",
        type=float,
        nargs="+",
        required=True,
        help="One or more rotational speeds in revolutions per minute.",
    )
    parser.add_argument(
        "--v-inf",
        type=float,
        nargs="+",
        default=[0.0],
        help="One or more freestream velocities in m/s (default: 0).",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="PyTorch device used to construct the propeller (default: cpu).",
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        help="Optional directory for performance.csv and sections.csv.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Analyze a propeller and print its integrated BEMT performance."""
    args = build_parser().parse_args(argv)
    geometry = load_propeller_geometry(args.geometry)
    propeller = Propeller(
        geometry,
        Environment(),
        Simulation(
            revolutions=1,
            timesteps_per_revolution=100,
            device=args.device,
        ),
    )
    bemt = BEMT(propeller, rpm=args.rpm, v_inf=args.v_inf)

    print(bemt.performance.to_string())

    if args.output_directory is not None:
        output_directory = args.output_directory.resolve()
        output_directory.mkdir(parents=True, exist_ok=True)
        bemt.performance.to_csv(output_directory / "performance.csv")
        bemt.solution_data.to_csv(output_directory / "sections.csv")
        print(f"Wrote analysis tables to {output_directory}")


if __name__ == "__main__":
    main()
