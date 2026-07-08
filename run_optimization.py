from pathlib import Path

from LFProp.OptimizationLauncher import run_optimization_from_config


CONFIG_PATH = Path(__file__).resolve().with_name("optimization_config.toml")


def main() -> None:
    run_optimization_from_config(CONFIG_PATH)


if __name__ == "__main__":
    main()
