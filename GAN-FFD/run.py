"""Run from the LFProp environment; PropGen is loaded from its sibling checkout."""

import argparse
import pickle
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).with_name("config.toml")
    )
    parser.add_argument(
        "--mode",
        choices=["gan_only", "ffd_only", "gan_then_ffd", "alternating"],
        default="alternating",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    path = args.config.resolve()
    with path.open("rb") as stream:
        config = tomllib.load(stream)
    propgen = (path.parent / config["model"]["propgen"]).resolve()
    sys.path.insert(0, str(propgen / "src"))
    from adapters import BladeGAN, PhysicalEvaluator, build_problem
    from optimization import run

    output = args.output or path.parent / "results" / args.mode
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Refusing to overwrite existing results: {output}")
    with (path.parent / config["problem"]["reference_blade_path"]).open("rb") as stream:
        reference = pickle.load(stream)
    gan = BladeGAN(propgen / config["model"]["checkpoint"], reference)
    plotter = None
    try:
        problem = build_problem(path)
        try:
            from live_plot import build_live_plotter

            plotter = build_live_plotter(config, output)
        except Exception as error:
            print(f"Live plotting could not be initialized: {error}", flush=True)
        evaluator = PhysicalEvaluator(
            problem,
            output,
            config,
            on_candidate=None if plotter is None else plotter.update_candidate,
        )
        run(gan, evaluator, reference, config, output, mode=args.mode)
    finally:
        if plotter is not None:
            plotter.close()
        gan.close()


if __name__ == "__main__":
    main()
