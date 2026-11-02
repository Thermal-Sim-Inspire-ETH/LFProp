"""Backward-compatible wrapper for the ``lfprop-optimize`` command."""

from pathlib import Path

from LFProp.Optimize.cli import main

if __name__ == "__main__":
    main(
        [str(Path(__file__).resolve().with_name("optimization_ffd_parent_config.toml"))]
    )
