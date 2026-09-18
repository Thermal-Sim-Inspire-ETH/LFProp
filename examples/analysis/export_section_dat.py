"""Export propeller airfoil sections with their steady BEMT operating state."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from FastBEMT import (
    BEMT,
    Environment,
    Propeller,
    Simulation,
    load_propeller_geometry,
)


def export_sections(
    geometry_path: Path,
    output_directory: Path,
    *,
    rpm: float,
    v_inf: float,
) -> int:
    """Write one ``sectionXX.dat`` file per active aerodynamic section."""
    geometry = load_propeller_geometry(geometry_path)
    propeller = Propeller(
        geometry,
        Environment(),
        Simulation(revolutions=1, timesteps_per_revolution=1, device="cpu"),
    )
    solution = BEMT(propeller, rpm=rpm, v_inf=v_inf).solution_for()

    active_indices = np.flatnonzero(propeller.aerodynamic_section_mask)
    output_directory.mkdir(parents=True, exist_ok=True)
    file_digits = max(2, len(str(len(active_indices) - 1)))

    for exported_index, geometry_index in enumerate(active_indices):
        row = solution.loc[geometry_index]
        coordinates = propeller.geometry["airfoils"][geometry_index]
        output_path = output_directory / (
            f"section{exported_index:0{file_digits}d}.dat"
        )

        header = (
            f"# inflow_velocity: {row['relative_velocity']:.8g} m/s\n"
            f"# angle_of_attack: {row['angle_of_attack_deg']:.8g} deg\n"
            f"# chord: {row['chord']:.8g} m\n"
            f"# span: {row['dr']:.8g} m\n"
        )
        coordinate_rows = "".join(f"{x:.8f}     {y:.8f}\n" for x, y in coordinates)
        output_path.write_text(header + coordinate_rows, encoding="utf-8")

    return len(active_indices)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geometry", type=Path)
    parser.add_argument("output_directory", type=Path)
    parser.add_argument("--rpm", type=float, required=True)
    parser.add_argument("--v-inf", type=float, required=True)
    args = parser.parse_args()

    count = export_sections(
        args.geometry,
        args.output_directory,
        rpm=args.rpm,
        v_inf=args.v_inf,
    )
    print(f"Wrote {count} section files to {args.output_directory}")


if __name__ == "__main__":
    main()
