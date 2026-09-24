"""Diagnose why zBEMT predicts more load than LFProp for the APC 10x7E."""

from __future__ import annotations

import csv
from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # noqa: F401 - registers the Matplotlib styles
from bemt_external_comparison import (
    RPM,
    UIUC_4007,
    SolverResult,
    build_shared_polars,
    check_external_solvers,
    make_propeller,
    run_lfprop,
    run_zbemt,
)
from cycler import cycler
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from LFProp.Analyze.section import SectionForces

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_STEM = REPO_ROOT / "Figures" / "zbemt_difference_ablation"


def _section_parameters_without_swirl(
    self: SectionForces,
    phi: float,
) -> tuple[float, ...]:
    """LFProp section equations with tangential induced velocity disabled."""
    alpha = np.degrees(self.theta - phi)
    c_l, c_d, _ = self.airfoil_coefficients(alpha, self.re, self.ma)
    cos_phi = np.cos(phi)
    sin_phi = np.sin(phi)
    normal = c_l * cos_phi - c_d * sin_phi
    tangential = c_l * sin_phi + c_d * cos_phi
    loss = self.prandtl_loss(phi)
    axial_term = self.sigma * normal / (4.0 * loss * sin_phi * cos_phi)

    # zBEMT solves only axial induced inflow. Its tangential velocity remains
    # Omega*r, so the wake-rotation/tangential-induction feedback is absent.
    induced_velocity = self.omega * self.r * axial_term
    tangential_induction_factor = 0.0
    axial_velocity = self.v_inf + induced_velocity
    tangential_velocity = self.omega * self.r
    relative_velocity = np.hypot(axial_velocity, tangential_velocity)
    return (
        alpha,
        c_l,
        c_d,
        loss,
        induced_velocity,
        tangential_induction_factor,
        relative_velocity,
        normal,
        tangential,
        axial_velocity,
        tangential_velocity,
    )


def run_lfprop_without_swirl(
    propeller,
    tables,
    advance_ratio: float,
) -> SolverResult:
    with patch.object(
        SectionForces,
        "section_parameters",
        _section_parameters_without_swirl,
    ):
        return run_lfprop(propeller, tables, advance_ratio)


def tangential_induction_profile(propeller, result: SolverResult) -> np.ndarray:
    """Reconstruct LFProp's converged tangential induction factor."""
    geometry = propeller.geometry
    radius = result.radius * float(geometry["tip_radius"])
    chord = np.interp(radius, geometry["r"], geometry["chord"])
    phi = np.radians(result.inflow_angle_deg)
    normal_tangential = (
        result.lift_coefficient * np.sin(phi)
        + result.drag_coefficient * np.cos(phi)
    )
    sigma = propeller.n_blades * chord / (2.0 * np.pi * radius)
    denominator = 2.0 * radius * np.maximum(np.abs(np.sin(phi)), 1.0e-12)
    f_tip = propeller.n_blades * (geometry["tip_radius"] - radius) / denominator
    f_hub = propeller.n_blades * (radius - geometry["hub_radius"]) / denominator
    loss = (
        2.0 * np.arccos(np.exp(-np.clip(f_tip, 0.0, 500.0))) / np.pi
        * 2.0
        * np.arccos(np.exp(-np.clip(f_hub, 0.0, 500.0)))
        / np.pi
    )
    term = sigma * normal_tangential / (
        4.0 * loss * np.sin(phi) * np.cos(phi)
    )
    return term / (1.0 + term)


def run_diagnosis() -> tuple[list[dict[str, object]], dict[str, SolverResult], object]:
    propeller = make_propeller()
    rows: list[dict[str, object]] = []
    representative: dict[str, SolverResult] = {}
    for index, (advance_ratio, measured_ct, measured_cp, _) in enumerate(UIUC_4007):
        print(f"[{index + 1}/{len(UIUC_4007)}] J={advance_ratio:.3f}")
        tables = build_shared_polars(propeller, RPM, float(advance_ratio))
        results = {
            "LFProp": run_lfprop(propeller, tables, float(advance_ratio)),
            "LFProp ohne Drall": run_lfprop_without_swirl(
                propeller, tables, float(advance_ratio)
            ),
            "zBEMT": run_zbemt(propeller, tables, float(advance_ratio)),
        }
        if np.isclose(advance_ratio, 0.394):
            representative = results
        rows.append(
            {
                "solver": "UIUC",
                "J": advance_ratio,
                "CT": measured_ct,
                "CQ": measured_cp / (2.0 * np.pi),
            }
        )
        for solver, result in results.items():
            rows.append(
                {
                    "solver": solver,
                    "J": advance_ratio,
                    "CT": result.thrust_coefficient,
                    "CQ": result.power_coefficient / (2.0 * np.pi),
                }
            )
    return rows, representative, propeller


def write_csv(rows: list[dict[str, object]]) -> None:
    path = OUTPUT_STEM.with_suffix(".csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _interpolated_delta(
    reference: SolverResult,
    comparison: SolverResult,
    field: str,
) -> np.ndarray:
    comparison_values = np.interp(
        reference.radius,
        comparison.radius,
        getattr(comparison, field),
    )
    return comparison_values - getattr(reference, field)


def plot(
    rows: list[dict[str, object]],
    representative: dict[str, SolverResult],
    propeller,
) -> None:
    style = {
        "axes.labelsize": 12,
        "axes.prop_cycle": cycler(color=plt.get_cmap("Set1").colors),
        "font.size": 12,
        "legend.fontsize": 9,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
    }
    line_styles = {
        "LFProp": "-",
        "LFProp ohne Drall": "--",
        "zBEMT": "-.",
    }
    with plt.style.context(["science", "no-latex"]), plt.rc_context(style):
        figure = Figure(figsize=(8.0, 6.0), facecolor="white")
        FigureCanvasAgg(figure)
        axes = figure.subplots(2, 2)
        for axis, coefficient, ylabel in (
            (axes[0, 0], "CT", r"Schubbeiwert $C_T$ [-]"),
            (axes[0, 1], "CQ", r"Drehmomentbeiwert $C_Q$ [-]"),
        ):
            measured = [row for row in rows if row["solver"] == "UIUC"]
            axis.plot(
                [float(row["J"]) for row in measured],
                [float(row[coefficient]) for row in measured],
                "o",
                markerfacecolor="none",
                label="UIUC",
            )
            for solver in line_styles:
                selected = [row for row in rows if row["solver"] == solver]
                axis.plot(
                    [float(row["J"]) for row in selected],
                    [float(row[coefficient]) for row in selected],
                    linestyle=line_styles[solver],
                    linewidth=2.0,
                    label=solver,
                )
            axis.set_xlabel(r"Fortschrittsgrad $J$ [-]")
            axis.set_ylabel(ylabel)
            axis.grid(True, linestyle=":", linewidth=0.5, alpha=0.45)
            axis.legend(frameon=False)

        baseline = representative["LFProp"]
        induction = tangential_induction_profile(propeller, baseline)
        axes[1, 0].plot(baseline.radius, induction, linewidth=2.0)
        axes[1, 0].set_xlabel(r"Radialkoordinate $r/R$ [-]")
        axes[1, 0].set_ylabel(r"Tangentialer Induktionsfaktor $a'$ [-]")
        axes[1, 0].grid(True, linestyle=":", linewidth=0.5, alpha=0.45)

        for solver in ("LFProp ohne Drall", "zBEMT"):
            delta = _interpolated_delta(
                baseline,
                representative[solver],
                "inflow_angle_deg",
            )
            axes[1, 1].plot(
                baseline.radius,
                delta,
                linestyle=line_styles[solver],
                linewidth=2.0,
                label=solver,
            )
        axes[1, 1].axhline(0.0, color="0.3", linewidth=0.8)
        axes[1, 1].set_xlabel(r"Radialkoordinate $r/R$ [-]")
        axes[1, 1].set_ylabel(r"Differenz $\Delta\phi$ zu LFProp [$^\circ$]")
        axes[1, 1].grid(True, linestyle=":", linewidth=0.5, alpha=0.45)
        axes[1, 1].legend(frameon=False)

        figure.tight_layout(pad=0.5)
        for suffix in (".pdf", ".svg"):
            figure.savefig(
                OUTPUT_STEM.with_suffix(suffix),
                bbox_inches="tight",
                pad_inches=0.03,
                dpi=240,
            )
        figure.clear()


def main() -> None:
    check_external_solvers()
    rows, representative, propeller = run_diagnosis()
    write_csv(rows)
    plot(rows, representative, propeller)

    baseline = representative["LFProp"]
    z_result = representative["zBEMT"]
    no_swirl = representative["LFProp ohne Drall"]
    print(
        "J=0.394 CT: "
        f"LFProp={baseline.thrust_coefficient:.6f}, "
        f"LFProp-no-swirl={no_swirl.thrust_coefficient:.6f}, "
        f"zBEMT={z_result.thrust_coefficient:.6f}"
    )
    print(
        "Maximum LFProp tangential induction: "
        f"{np.max(tangential_induction_profile(propeller, baseline)):.4f}"
    )


if __name__ == "__main__":
    main()
