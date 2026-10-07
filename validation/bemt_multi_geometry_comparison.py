"""Compare LFProp and pyBEMT with three UIUC Thin Electric propellers.

UIUC provides digitized chord and twist, but not section-airfoil coordinates.
The 9x4.5 and 10x5 models therefore reuse the normalized spanwise section
family from the repository's 10x7E reconstruction. This makes the comparison
useful as a BEMT/planform study, but not as an exact reconstruction of those
two physical blades.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # noqa: F401 - registers the Matplotlib styles
from bemt_external_comparison import (
    build_shared_polars,
    check_external_solvers,
    run_lfprop,
    run_pybemt,
)
from cycler import cycler
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from LFProp import Propeller
from LFProp.Analyze import Environment, Simulation
from LFProp.geometry import load_propeller_geometry

REPO_ROOT = Path(__file__).resolve().parents[1]
FIGURE_STEM = REPO_ROOT / "Figures" / "bemt_multi_geometry"


@dataclass(frozen=True)
class UIUCCase:
    name: str
    diameter_in: float
    rpm: float
    geometry: np.ndarray
    measurements: np.ndarray
    geometry_url: str
    measurement_url: str


CASES = (
    UIUCCase(
        name="APC Thin Electric 9×4.5",
        diameter_in=9.0,
        rpm=4002.0,
        geometry=np.asarray(
            (
                (0.15, 0.157, 34.80),
                (0.20, 0.163, 36.50),
                (0.25, 0.187, 34.26),
                (0.30, 0.206, 29.64),
                (0.35, 0.217, 25.62),
                (0.40, 0.222, 22.53),
                (0.45, 0.222, 20.25),
                (0.50, 0.217, 18.37),
                (0.55, 0.209, 16.83),
                (0.60, 0.197, 15.51),
                (0.65, 0.183, 14.38),
                (0.70, 0.167, 13.45),
                (0.75, 0.150, 12.56),
                (0.80, 0.133, 12.09),
                (0.85, 0.116, 11.25),
                (0.90, 0.099, 10.46),
                (0.95, 0.074, 9.68),
                (1.00, 0.049, 8.90),
            )
        ),
        measurements=np.asarray(
            (
                (0.160, 0.0792, 0.0386),
                (0.195, 0.0729, 0.0375),
                (0.234, 0.0656, 0.0356),
                (0.278, 0.0578, 0.0333),
                (0.315, 0.0524, 0.0316),
                (0.369, 0.0445, 0.0292),
                (0.397, 0.0405, 0.0277),
                (0.443, 0.0337, 0.0251),
                (0.487, 0.0262, 0.0218),
                (0.527, 0.0196, 0.0189),
                (0.564, 0.0128, 0.0156),
                (0.602, 0.0057, 0.0121),
                (0.654, -0.0038, 0.0075),
            )
        ),
        geometry_url="https://m-selig.ae.illinois.edu/props/volume-1/data/apce_9x4.5_geom.txt",
        measurement_url="https://m-selig.ae.illinois.edu/props/volume-1/data/apce_9x4.5_rd0996_4002.txt",
    ),
    UIUCCase(
        name="APC Thin Electric 10×5",
        diameter_in=10.0,
        rpm=4005.0,
        geometry=np.asarray(
            (
                (0.15, 0.130, 32.76),
                (0.20, 0.149, 37.19),
                (0.25, 0.173, 33.54),
                (0.30, 0.189, 29.25),
                (0.35, 0.197, 25.64),
                (0.40, 0.201, 22.54),
                (0.45, 0.200, 20.27),
                (0.50, 0.194, 18.46),
                (0.55, 0.186, 17.05),
                (0.60, 0.174, 15.97),
                (0.65, 0.160, 14.87),
                (0.70, 0.145, 14.09),
                (0.75, 0.128, 13.39),
                (0.80, 0.112, 12.84),
                (0.85, 0.096, 12.25),
                (0.90, 0.081, 11.37),
                (0.95, 0.061, 10.19),
                (1.00, 0.041, 8.99),
            )
        ),
        measurements=np.asarray(
            (
                (0.146, 0.0867, 0.0385),
                (0.181, 0.0823, 0.0385),
                (0.213, 0.0768, 0.0378),
                (0.256, 0.0669, 0.0357),
                (0.288, 0.0601, 0.0337),
                (0.329, 0.0528, 0.0314),
                (0.358, 0.0486, 0.0300),
                (0.397, 0.0430, 0.0281),
                (0.427, 0.0386, 0.0265),
                (0.469, 0.0324, 0.0242),
                (0.510, 0.0259, 0.0213),
                (0.549, 0.0190, 0.0183),
                (0.584, 0.0126, 0.0154),
                (0.617, 0.0069, 0.0125),
                (0.650, 0.0011, 0.0096),
                (0.684, -0.0052, 0.0064),
            )
        ),
        geometry_url="https://m-selig.ae.illinois.edu/props/volume-1/data/apce_10x5_geom.txt",
        measurement_url="https://m-selig.ae.illinois.edu/props/volume-1/data/apce_10x5_pg0820_4005.txt",
    ),
    UIUCCase(
        name="APC Thin Electric 10×7",
        diameter_in=10.0,
        rpm=4007.0,
        geometry=np.asarray(
            (
                (0.15, 0.138, 37.86),
                (0.20, 0.154, 45.82),
                (0.25, 0.175, 44.19),
                (0.30, 0.190, 38.35),
                (0.35, 0.198, 33.64),
                (0.40, 0.202, 29.90),
                (0.45, 0.200, 27.02),
                (0.50, 0.195, 24.67),
                (0.55, 0.186, 22.62),
                (0.60, 0.174, 20.88),
                (0.65, 0.161, 19.36),
                (0.70, 0.145, 17.98),
                (0.75, 0.129, 16.74),
                (0.80, 0.112, 15.79),
                (0.85, 0.096, 14.64),
                (0.90, 0.081, 13.86),
                (0.95, 0.061, 12.72),
                (1.00, 0.040, 11.53),
            )
        ),
        measurements=np.asarray(
            (
                (0.144, 0.1041, 0.0521),
                (0.178, 0.1019, 0.0520),
                (0.217, 0.0993, 0.0521),
                (0.255, 0.0965, 0.0523),
                (0.290, 0.0934, 0.0524),
                (0.327, 0.0899, 0.0525),
                (0.363, 0.0852, 0.0522),
                (0.394, 0.0793, 0.0509),
                (0.432, 0.0711, 0.0484),
                (0.465, 0.0646, 0.0462),
                (0.503, 0.0551, 0.0420),
                (0.540, 0.0479, 0.0385),
                (0.575, 0.0418, 0.0354),
                (0.613, 0.0357, 0.0322),
                (0.647, 0.0299, 0.0291),
                (0.685, 0.0239, 0.0257),
                (0.721, 0.0172, 0.0219),
            )
        ),
        geometry_url="https://m-selig.ae.illinois.edu/props/volume-1/data/apce_10x7_geom.txt",
        measurement_url="https://m-selig.ae.illinois.edu/props/volume-1/data/apce_10x7_pg0812_4007.txt",
    ),
)


def _interpolate_airfoils(r_over_R: np.ndarray) -> np.ndarray:
    source = load_propeller_geometry(REPO_ROOT / "Data" / "10x7E.pkl")
    source_radius = np.asarray(source["r"], dtype=float) / float(source["tip_radius"])
    profiles = np.asarray(source["airfoils"], dtype=float)
    output = np.empty((len(r_over_R), profiles.shape[1], 2), dtype=float)
    for coordinate in range(profiles.shape[1]):
        for axis in range(2):
            output[:, coordinate, axis] = np.interp(
                r_over_R,
                source_radius,
                profiles[:, coordinate, axis],
            )
    return output


def make_case_propeller(case: UIUCCase) -> Propeller:
    """Build an LFProp geometry from the published UIUC chord/twist table."""
    radius = 0.5 * case.diameter_in * 0.0254
    r_over_R = case.geometry[:, 0]
    geometry = {
        "r": r_over_R * radius,
        "chord": case.geometry[:, 1] * radius,
        "twist": case.geometry[:, 2],
        "sweep": np.zeros_like(r_over_R),
        "rake": np.zeros_like(r_over_R),
        "airfoils": _interpolate_airfoils(r_over_R),
        "n_blades": 2,
        "hub_radius": 0.125 * radius,
        "tip_radius": radius,
        "hub_geometry_key": "UIUC Thin Electric reconstruction",
    }
    return Propeller(
        geometry,
        Environment(),
        Simulation(revolutions=1, timesteps_per_revolution=12, device="cpu"),
    )


def run_cases() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for case in CASES:
        propeller = make_case_propeller(case)
        print(f"{case.name}: {len(case.measurements)} operating points")
        for advance_ratio, measured_ct, measured_cp in case.measurements:
            tables = build_shared_polars(propeller, case.rpm, float(advance_ratio))
            results = {
                "LFProp": run_lfprop(
                    propeller, tables, float(advance_ratio), rpm=case.rpm
                ),
                "pyBEMT": run_pybemt(
                    propeller, tables, float(advance_ratio), rpm=case.rpm
                ),
            }
            rows.append(
                {
                    "geometry": case.name,
                    "rpm": case.rpm,
                    "solver": "UIUC",
                    "J": advance_ratio,
                    "CT": measured_ct,
                    "CQ": measured_cp / (2.0 * np.pi),
                    "geometry_url": case.geometry_url,
                    "measurement_url": case.measurement_url,
                }
            )
            for solver, result in results.items():
                rows.append(
                    {
                        "geometry": case.name,
                        "rpm": case.rpm,
                        "solver": solver,
                        "J": advance_ratio,
                        "CT": result.thrust_coefficient,
                        "CQ": result.power_coefficient / (2.0 * np.pi),
                        "geometry_url": case.geometry_url,
                        "measurement_url": case.measurement_url,
                    }
                )
    return rows


def write_csv(rows: list[dict[str, object]]) -> None:
    path = FIGURE_STEM.with_suffix(".csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_metrics(rows: list[dict[str, object]]) -> None:
    """Write absolute errors and propulsive-range percentage errors."""
    metrics: list[dict[str, object]] = []
    for case in CASES:
        measured = [
            row
            for row in rows
            if row["geometry"] == case.name and row["solver"] == "UIUC"
        ]
        for solver in ("LFProp", "pyBEMT"):
            predicted = [
                row
                for row in rows
                if row["geometry"] == case.name and row["solver"] == solver
            ]
            for coefficient in ("CT", "CQ"):
                errors = np.asarray(
                    [
                        float(model[coefficient]) - float(reference[coefficient])
                        for model, reference in zip(predicted, measured, strict=True)
                    ]
                )
                propulsive = np.asarray(
                    [float(reference["CT"]) > 0.01 for reference in measured]
                )
                percentage_errors = np.asarray(
                    [
                        100.0
                        * abs(float(model[coefficient]) - float(reference[coefficient]))
                        / abs(float(reference[coefficient]))
                        for model, reference in zip(predicted, measured, strict=True)
                    ]
                )
                metrics.append(
                    {
                        "geometry": case.name,
                        "solver": solver,
                        "coefficient": coefficient,
                        "mae_all_J": float(np.mean(np.abs(errors))),
                        "rmse_all_J": float(np.sqrt(np.mean(errors**2))),
                        "mape_where_CT_gt_0.01": float(
                            np.mean(percentage_errors[propulsive])
                        ),
                    }
                )
    path = FIGURE_STEM.with_name(f"{FIGURE_STEM.name}_metrics.csv")
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)


def plot(rows: list[dict[str, object]]) -> None:
    style = {
        "axes.labelsize": 12,
        "axes.prop_cycle": cycler(color=plt.get_cmap("Set1").colors),
        "font.size": 12,
        "legend.fontsize": 10,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
    }
    with plt.style.context(["science", "no-latex"]), plt.rc_context(style):
        figure = Figure(figsize=(8.0, 9.0), facecolor="white")
        FigureCanvasAgg(figure)
        axes = figure.subplots(len(CASES), 2, sharex=False)
        for row_index, case in enumerate(CASES):
            selected = [row for row in rows if row["geometry"] == case.name]
            for column, coefficient in enumerate(("CT", "CQ")):
                axis = axes[row_index, column]
                for solver, marker, line_style in (
                    ("UIUC", "o", "none"),
                    ("LFProp", None, "-"),
                    ("pyBEMT", None, "--"),
                ):
                    solver_rows = [row for row in selected if row["solver"] == solver]
                    axis.plot(
                        [float(row["J"]) for row in solver_rows],
                        [float(row[coefficient]) for row in solver_rows],
                        marker=marker,
                        linestyle=line_style,
                        linewidth=2.0,
                        markersize=5.5,
                        markerfacecolor="none" if solver == "UIUC" else None,
                        label=solver,
                    )
                axis.text(
                    0.03,
                    0.08,
                    f"{case.name}, {case.rpm:.0f} min$^{{-1}}$",
                    transform=axis.transAxes,
                    fontsize=10,
                )
                axis.set_xlabel(r"Fortschrittsgrad $J$ [-]")
                axis.set_ylabel(
                    r"Schubbeiwert $C_T$ [-]"
                    if coefficient == "CT"
                    else r"Drehmomentbeiwert $C_Q$ [-]"
                )
                axis.grid(True, linestyle=":", linewidth=0.5, alpha=0.45)
                if row_index == 0:
                    axis.legend(frameon=False)
        figure.tight_layout(pad=0.6)
        for suffix in (".pdf", ".svg"):
            figure.savefig(
                FIGURE_STEM.with_suffix(suffix),
                bbox_inches="tight",
                pad_inches=0.03,
                dpi=240,
            )
        figure.clear()


def main() -> None:
    check_external_solvers()
    rows = run_cases()
    write_csv(rows)
    write_metrics(rows)
    plot(rows)


if __name__ == "__main__":
    main()
