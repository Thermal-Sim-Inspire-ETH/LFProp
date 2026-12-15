"""Run and plot a BEMT radial-section independence study for APC 10x7E."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # noqa: F401  # Registers the SciencePlots style sheets.
from cycler import cycler
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from LFProp import Propeller
from LFProp.Analyze import BEMT, Environment, Simulation
from LFProp.geometry import load_propeller_geometry

GEOMETRY_PATH = Path("Data/APC Dicts/10x7E.pkl")
OUTPUT_STEM = Path("Figures/apc_10x7e_section_independence")
SECTION_COUNTS = (6, 8, 12, 16, 24, 32, 48, 64, 96)
RPM = 7000.0
V_INF = 0.0
LINE_WIDTH = 2.4


def resample_geometry(geometry: dict, n_sections: int) -> dict:
    """Interpolate geometry onto ``n_sections`` equal-width blade elements.

    The active stations are cell centres. One inactive ghost station is added
    beyond each integration boundary so that LFProp's midpoint-based ``dr``
    calculation assigns exactly ``(R - R_hub) / n_sections`` to every active
    element.
    """
    if n_sections < 2:
        raise ValueError("At least two aerodynamic sections are required.")

    source_radius = np.asarray(geometry["r"], dtype=float)
    hub_radius = float(geometry["hub_radius"])
    tip_radius = float(geometry["tip_radius"])
    width = (tip_radius - hub_radius) / n_sections
    active_radius = hub_radius + (np.arange(n_sections) + 0.5) * width
    radius = np.concatenate(
        ([hub_radius - 0.5 * width], active_radius, [tip_radius + 0.5 * width])
    )

    result = {
        key: value
        for key, value in geometry.items()
        if key not in {"r", "chord", "twist", "sweep", "rake", "airfoils"}
    }
    result["r"] = radius
    for key in ("chord", "twist", "sweep", "rake"):
        result[key] = np.interp(radius, source_radius, np.asarray(geometry[key]))

    source_airfoils = np.asarray(geometry["airfoils"], dtype=float)
    result["airfoils"] = np.stack(
        [
            np.interp(radius, source_radius, source_airfoils[:, point, coordinate])
            for point in range(source_airfoils.shape[1])
            for coordinate in range(source_airfoils.shape[2])
        ],
        axis=-1,
    ).reshape(radius.size, source_airfoils.shape[1], source_airfoils.shape[2])
    return result


def run_study() -> list[dict[str, float]]:
    """Solve all section counts and return integrated performance records."""
    source_geometry = load_propeller_geometry(GEOMETRY_PATH)
    environment = Environment()
    simulation = Simulation(
        revolutions=1,
        timesteps_per_revolution=100,
        device="cpu",
    )
    records = []
    for n_sections in SECTION_COUNTS:
        propeller = Propeller(
            resample_geometry(source_geometry, n_sections),
            environment,
            simulation,
        )
        if int(propeller.aerodynamic_section_mask.sum()) != n_sections:
            raise RuntimeError("Resampled aerodynamic section count is inconsistent.")
        performance = BEMT(propeller, rpm=RPM, v_inf=V_INF).performance_for()
        records.append(
            {
                "sections": n_sections,
                "thrust_N": performance.thrust,
                "torque_Nm": performance.torque,
                "thrust_coefficient": performance.thrust_coefficient,
                "torque_coefficient": performance.torque_coefficient,
                "figure_of_merit": performance.figure_of_merit,
            }
        )
        print(
            f"{n_sections:3d} sections: "
            f"T={performance.thrust:.6f} N, "
            f"Q={performance.torque:.6f} N m, "
            f"FM={performance.figure_of_merit:.6f}"
        )
    return records


def relative_errors(records: list[dict[str, float]]) -> np.ndarray:
    """Return percent errors in thrust, torque, and figure of merit."""
    keys = ("thrust_N", "torque_Nm", "figure_of_merit")
    values = np.asarray([[record[key] for key in keys] for record in records])
    return 100.0 * np.abs(values / values[-1] - 1.0)


def write_csv(records: list[dict[str, float]], errors: np.ndarray) -> None:
    """Write numerical results and reference-relative errors."""
    path = OUTPUT_STEM.with_suffix(".csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    error_names = ("thrust_error_percent", "torque_error_percent", "fm_error_percent")
    fieldnames = [*records[0], *error_names]
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        for record, row_errors in zip(records, errors, strict=True):
            writer.writerow(record | dict(zip(error_names, row_errors, strict=True)))


def plot_study(records: list[dict[str, float]]) -> None:
    """Plot thrust and torque convergence with German labels."""
    sections = np.asarray([record["sections"] for record in records])
    positions = np.arange(sections.size)

    set1_colors = plt.get_cmap("Set1").colors
    style_overrides = {
        "axes.labelsize": 12,
        "axes.prop_cycle": cycler(color=set1_colors),
        "font.size": 12,
        "legend.fontsize": 12,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
    }
    with plt.style.context(["science", "no-latex"]), plt.rc_context(style_overrides):
        figure = Figure(figsize=(7.2, 2.8), facecolor="white")
        FigureCanvasAgg(figure)
        axes = figure.subplots(1, 2)
        series = (
            ("thrust_N", "Schub [N]", set1_colors[0]),
            ("torque_Nm", "Drehmoment [N m]", set1_colors[1]),
        )
        for axis, (key, label, color) in zip(axes, series, strict=True):
            values = np.asarray([record[key] for record in records])
            axis.plot(
                positions,
                values,
                "o-",
                color=color,
                linewidth=LINE_WIDTH,
                markersize=6.0,
            )
            reference = values[-1]
            axis.axhline(
                reference,
                color="0.25",
                linestyle="--",
                linewidth=1.5,
                label="Referenz",
            )
            axis.axhline(
                0.99 * reference,
                color="0.5",
                linestyle="-.",
                linewidth=1.5,
                label=r"$\pm 1\,\%$",
            )
            axis.axhline(
                1.01 * reference,
                color="0.5",
                linestyle="-.",
                linewidth=1.5,
            )
            axis.set_xlabel("Anzahl aerodynamischer Sektionen")
            axis.set_ylabel(label)
            axis.set_xticks(positions, labels=sections)
            axis.grid(True, linestyle=":", linewidth=0.5, alpha=0.45)
            axis.legend(frameon=False, loc="best")

        figure.tight_layout(pad=0.5)
        for suffix in (".png", ".svg", ".pdf"):
            path = OUTPUT_STEM.with_suffix(suffix)
            path.parent.mkdir(parents=True, exist_ok=True)
            figure.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.03)
        figure.clear()


def main() -> None:
    records = run_study()
    errors = relative_errors(records)
    write_csv(records, errors)
    plot_study(records)


if __name__ == "__main__":
    main()
