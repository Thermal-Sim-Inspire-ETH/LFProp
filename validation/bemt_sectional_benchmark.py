"""Validate LFProp BEMT section states against an independent reference solve.

The benchmark uses a simple three-bladed propeller and a prescribed analytical
airfoil polar.  This removes airfoil-model uncertainty and gives a transparent
reference problem for the BEMT coupling itself.  The reference implementation
solves the scalar momentum equation directly and does not call LFProp's section
solver.
"""

from __future__ import annotations

import csv
from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # noqa: F401 - registers the Matplotlib styles
import scipy.optimize
from cycler import cycler
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from LFProp import Propeller
from LFProp.Analyze import BEMT, Environment, Simulation
from LFProp.Analyze.section import (
    BoundaryLayerSideState,
    BoundaryLayerState,
    SectionForces,
)

OUTPUT_STEM = Path("Figures/bemt_sectional_benchmark")
RPM = 900.0
V_INF = 15.0
CD_ZERO = 0.01
CD_QUADRATIC = 0.02
CM_REFERENCE = -0.03


def benchmark_geometry() -> dict:
    """Return a rectangular-blade geometry with five active radial stations."""
    profile = np.asarray(
        (
            (1.0, 0.0),
            (0.97, 0.01),
            (0.5, 0.06),
            (0.0, 0.0),
            (0.5, -0.06),
            (0.97, -0.01),
            (1.0, 0.0),
        ),
        dtype=float,
    )
    radius = np.asarray((0.15, 0.30, 0.45, 0.60, 0.75, 0.90, 1.05))
    twist = np.asarray((46.0, 42.0, 32.0, 26.0, 22.0, 19.0, 16.0))
    return {
        "r": radius,
        "chord": np.full(radius.size, 0.10),
        "twist": twist,
        "sweep": np.zeros(radius.size),
        "rake": np.zeros(radius.size),
        "airfoils": np.repeat(profile[None, :, :], radius.size, axis=0),
        "n_blades": 3,
        "hub_radius": 0.20,
        "tip_radius": 1.00,
    }


def _analytical_coefficients(
    self: SectionForces,
    alpha: float,
    reynolds_number: float,
    mach_number: float,
    model_size: str | None = None,
) -> tuple[float, float, float]:
    del self, reynolds_number, mach_number, model_size
    lift, drag = analytical_polar(alpha)
    return lift, drag, CM_REFERENCE


def analytical_polar(alpha_deg: float) -> tuple[float, float]:
    """Return a thin-airfoil lift curve with a simple parabolic drag polar."""
    lift = 2.0 * np.pi * np.radians(alpha_deg)
    drag = CD_ZERO + CD_QUADRATIC * lift**2
    return float(lift), float(drag)


def _constant_confidence(self: SectionForces, phi: float) -> float:
    del self, phi
    return 1.0


def _empty_boundary_layer(
    self: SectionForces,
    alpha: float,
    reynolds_number: float,
    mach_number: float,
) -> BoundaryLayerState:
    del alpha, reynolds_number, mach_number
    self.pitching_moment_coefficient = CM_REFERENCE
    side = BoundaryLayerSideState(*(0.0,) * 6)
    return BoundaryLayerState(upper=side, lower=side, analysis_confidence=1.0)


def run_lfprop() -> tuple[Propeller, object]:
    """Run LFProp through its public BEMT API with the prescribed polar."""
    propeller = Propeller(
        benchmark_geometry(),
        Environment(),
        Simulation(revolutions=1, timesteps_per_revolution=12, device="cpu"),
    )
    with (
        patch.object(SectionForces, "airfoil_coefficients", _analytical_coefficients),
        patch.object(SectionForces, "_inflow_root_confidence", _constant_confidence),
        patch.object(
            SectionForces,
            "boundary_layer_characteristics",
            _empty_boundary_layer,
        ),
    ):
        solution = BEMT(propeller, rpm=RPM, v_inf=V_INF).solution_for()
    return propeller, solution


def prandtl_loss(
    phi: float,
    radius: float,
    hub_radius: float,
    tip_radius: float,
    blade_count: int,
) -> float:
    """Return the analytical combined Prandtl hub and tip loss factor."""
    denominator = 2.0 * radius * abs(np.sin(phi))
    f_tip = blade_count * (tip_radius - radius) / denominator
    f_hub = blade_count * (radius - hub_radius) / denominator
    return float(
        (2.0 / np.pi)
        * np.arccos(np.exp(-f_tip))
        * (2.0 / np.pi)
        * np.arccos(np.exp(-f_hub))
    )


def reference_inflow_angle(
    radius: float,
    chord: float,
    twist_deg: float,
    hub_radius: float,
    tip_radius: float,
    blade_count: int,
) -> float:
    """Solve the reference momentum equation for one radial station."""
    omega = 2.0 * np.pi * RPM / 60.0
    solidity = blade_count * chord / (2.0 * np.pi * radius)
    speed_ratio = V_INF / (omega * radius)

    def residual(phi: float) -> float:
        lift, drag = analytical_polar(twist_deg - np.degrees(phi))
        loss = prandtl_loss(phi, radius, hub_radius, tip_radius, blade_count)
        normal = lift * np.cos(phi) - drag * np.sin(phi)
        tangential = lift * np.sin(phi) + drag * np.cos(phi)
        axial_term = solidity * normal / (4.0 * loss * np.sin(phi) * np.cos(phi))
        tangential_term = (
            solidity * tangential / (4.0 * loss * np.sin(phi) * np.cos(phi))
        )
        return float(np.tan(phi) - axial_term - speed_ratio * (1 + tangential_term))

    result = scipy.optimize.root_scalar(
        residual,
        method="brentq",
        bracket=np.radians((0.1, 89.9)),
        xtol=1.0e-12,
    )
    if not result.converged:
        raise RuntimeError("Independent reference solve did not converge.")
    return float(result.root)


def comparison_records(
    propeller: Propeller, solution: object
) -> list[dict[str, float]]:
    """Return LFProp/reference section values and signed errors."""
    geometry = propeller.geometry
    records = []
    for index in np.flatnonzero(propeller.aerodynamic_section_mask):
        row = solution.loc[index]
        phi_reference = reference_inflow_angle(
            radius=float(geometry["r"][index]),
            chord=float(geometry["chord"][index]),
            twist_deg=float(geometry["twist"][index]),
            hub_radius=float(geometry["hub_radius"]),
            tip_radius=float(geometry["tip_radius"]),
            blade_count=propeller.n_blades,
        )
        phi_reference_deg = float(np.degrees(phi_reference))
        alpha_reference_deg = float(geometry["twist"][index] - phi_reference_deg)
        lift_reference, drag_reference = analytical_polar(alpha_reference_deg)
        record = {
            "r_over_R": float(geometry["r"][index] / geometry["tip_radius"]),
            "phi_reference_deg": phi_reference_deg,
            "phi_lfprop_deg": float(row["inflow_angle_deg"]),
            "alpha_reference_deg": alpha_reference_deg,
            "alpha_lfprop_deg": float(row["angle_of_attack_deg"]),
            "cl_reference": lift_reference,
            "cl_lfprop": float(row["lift_coefficient"]),
            "cd_reference": drag_reference,
            "cd_lfprop": float(row["drag_coefficient"]),
        }
        for name in ("phi", "alpha", "cl", "cd"):
            reference_key = f"{name}_reference"
            lfprop_key = f"{name}_lfprop"
            if name in {"phi", "alpha"}:
                reference_key += "_deg"
                lfprop_key += "_deg"
            record[f"{name}_error"] = record[lfprop_key] - record[reference_key]
        records.append(record)
    return records


def validate(records: list[dict[str, float]]) -> None:
    """Fail when LFProp differs materially from the independent reference."""
    angular_error = max(
        abs(record[key]) for record in records for key in ("phi_error", "alpha_error")
    )
    coefficient_error = max(
        abs(record[key]) for record in records for key in ("cl_error", "cd_error")
    )
    if angular_error > 2.0e-4 or coefficient_error > 2.0e-5:
        raise AssertionError(
            "Sectional BEMT benchmark failed: "
            f"angle error={angular_error:.3e} deg, "
            f"coefficient error={coefficient_error:.3e}."
        )


def write_csv(records: list[dict[str, float]]) -> None:
    """Write the numerical comparison."""
    path = OUTPUT_STEM.with_suffix(".csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def plot_comparison(records: list[dict[str, float]]) -> None:
    """Plot all four requested section quantities with German labels."""
    radius = np.asarray([record["r_over_R"] for record in records])
    set1 = plt.get_cmap("Set1").colors
    style_overrides = {
        "axes.labelsize": 12,
        "axes.prop_cycle": cycler(color=set1),
        "font.size": 12,
        "legend.fontsize": 10,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
    }
    panels = (
        ("phi", r"Anströmwinkel $\phi$ [$^\circ$]"),
        ("alpha", r"Anstellwinkel $\alpha$ [$^\circ$]"),
        ("cl", r"Auftriebsbeiwert $C_l$ [-]"),
        ("cd", r"Widerstandsbeiwert $C_d$ [-]"),
    )
    with plt.style.context(["science", "no-latex"]), plt.rc_context(style_overrides):
        figure = Figure(figsize=(8.0, 5.8), facecolor="white")
        FigureCanvasAgg(figure)
        axes = figure.subplots(2, 2)
        for axis, (name, ylabel) in zip(axes.flat, panels, strict=True):
            suffix = "_deg" if name in {"phi", "alpha"} else ""
            reference = np.asarray(
                [record[f"{name}_reference{suffix}"] for record in records]
            )
            predicted = np.asarray(
                [record[f"{name}_lfprop{suffix}"] for record in records]
            )
            axis.plot(radius, reference, "-", linewidth=2.0, label="Referenz")
            axis.plot(
                radius,
                predicted,
                "o",
                markerfacecolor="none",
                markersize=6.0,
                label="LFProp",
            )
            axis.set_xlabel(r"Radialkoordinate $r/R$ [-]")
            axis.set_ylabel(ylabel)
            axis.grid(True, linestyle=":", linewidth=0.5, alpha=0.45)
            axis.legend(frameon=False)
        figure.tight_layout(pad=0.5)
        for suffix in (".png", ".svg", ".pdf"):
            figure.savefig(
                OUTPUT_STEM.with_suffix(suffix),
                bbox_inches="tight",
                pad_inches=0.03,
            )
        figure.clear()


def main() -> None:
    propeller, solution = run_lfprop()
    records = comparison_records(propeller, solution)
    validate(records)
    write_csv(records)
    plot_comparison(records)
    angle_error = max(
        abs(record[key]) for record in records for key in ("phi_error", "alpha_error")
    )
    print(f"PASS: maximum angle error = {angle_error:.3e} deg")


if __name__ == "__main__":
    main()
