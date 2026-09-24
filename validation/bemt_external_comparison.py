"""Compare LFProp with independent BEMT codes and UIUC measurements.

The benchmark uses the bundled APC 10x7E geometry at the 4007 RPM operating
condition measured in the UIUC Propeller Database. LFProp, pyBEMT, and zBEMT
all receive the same radial NeuralFoil polar tables, so differences between
the computed curves primarily expose their BEMT discretization and inflow
solution rather than different airfoil models.

External sources are pinned in ``validation/README.md``. Generated tables and
figures are written below ``Figures/``.
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import aerosandbox as asb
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
    _CoefficientTable,
)
from LFProp.geometry import load_propeller_geometry

REPO_ROOT = Path(__file__).resolve().parents[1]
GEOMETRY_PATH = REPO_ROOT / "Data" / "10x7E.pkl"
PYBEMT_ROOT = REPO_ROOT / "tmp" / "external" / "pyBEMT"
ZBEMT_ROOT = REPO_ROOT / "tmp" / "external" / "zBEMT"
OUTPUT_STEM = REPO_ROOT / "Figures" / "bemt_external"

PYBEMT_COMMIT = "c5c7b6bb990f26e7fddafb8dca1199f1b5649bde"
ZBEMT_COMMIT = "9cc41b255384a8644eb58c5a9a30f83994ffeae7"
UIUC_SOURCE = (
    "https://m-selig.ae.illinois.edu/props/volume-1/data/"
    "apce_10x7_pg0812_4007.txt"
)

RPM = 4007.0
ALPHA_GRID_DEG = np.linspace(-20.0, 40.0, 121)

# Brandt and Selig, UIUC Propeller Database, Volume 1, APC Thin Electric
# 10x7, dynamic test at 4007 RPM. Columns: J, C_T, C_P, eta.
UIUC_4007 = np.asarray(
    (
        (0.144, 0.1041, 0.0521, 0.287),
        (0.178, 0.1019, 0.0520, 0.348),
        (0.217, 0.0993, 0.0521, 0.413),
        (0.255, 0.0965, 0.0523, 0.470),
        (0.290, 0.0934, 0.0524, 0.516),
        (0.327, 0.0899, 0.0525, 0.559),
        (0.363, 0.0852, 0.0522, 0.592),
        (0.394, 0.0793, 0.0509, 0.614),
        (0.432, 0.0711, 0.0484, 0.635),
        (0.465, 0.0646, 0.0462, 0.651),
        (0.503, 0.0551, 0.0420, 0.660),
        (0.540, 0.0479, 0.0385, 0.672),
        (0.575, 0.0418, 0.0354, 0.680),
        (0.613, 0.0357, 0.0322, 0.679),
        (0.647, 0.0299, 0.0291, 0.665),
        (0.685, 0.0239, 0.0257, 0.636),
        (0.721, 0.0172, 0.0219, 0.566),
    ),
    dtype=float,
)


@dataclass(frozen=True)
class PolarTable:
    """One radial section's shared aerodynamic table."""

    r_over_R: float
    alpha_deg: np.ndarray
    lift: np.ndarray
    drag: np.ndarray
    analysis_confidence: np.ndarray | None = None


@dataclass(frozen=True)
class SolverResult:
    """Integrated and sectional result from one BEMT implementation."""

    thrust_coefficient: float
    power_coefficient: float
    radius: np.ndarray
    inflow_angle_deg: np.ndarray
    angle_of_attack_deg: np.ndarray
    lift_coefficient: np.ndarray
    drag_coefficient: np.ndarray


def _git_commit(path: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def check_external_solvers() -> None:
    """Require the independently maintained solvers at the audited commits."""
    expected = ((PYBEMT_ROOT, PYBEMT_COMMIT), (ZBEMT_ROOT, ZBEMT_COMMIT))
    for path, commit in expected:
        if not path.is_dir():
            raise FileNotFoundError(
                f"Missing external solver at {path}. Follow validation/README.md."
            )
        actual = _git_commit(path)
        if actual != commit:
            raise RuntimeError(
                f"{path.name} is at {actual}; benchmark expects pinned commit {commit}."
            )


def make_propeller() -> Propeller:
    """Load the repository's APC 10x7E geometry."""
    return Propeller(
        load_propeller_geometry(GEOMETRY_PATH),
        Environment(),
        Simulation(revolutions=1, timesteps_per_revolution=12, device="cpu"),
    )


def build_shared_polars(
    propeller: Propeller,
    rpm: float,
    advance_ratio: float,
) -> list[PolarTable]:
    """Evaluate the same NeuralFoil tables used by LFProp's inflow solve."""
    geometry = propeller.geometry
    radius = float(geometry["tip_radius"])
    diameter = 2.0 * radius
    omega = 2.0 * np.pi * rpm / 60.0
    v_inf = advance_ratio * (rpm / 60.0) * diameter
    environment = propeller.environment
    tables: list[PolarTable] = []

    for index in np.flatnonzero(propeller.aerodynamic_section_mask):
        section_radius = float(geometry["r"][index])
        chord = float(geometry["chord"][index])
        local_velocity = np.hypot(v_inf, omega * section_radius)
        reynolds = round(
            environment.rho * local_velocity * chord / environment.mu,
            -3,
        )
        mach = round(local_velocity / environment.a_inf, 0)
        airfoil = asb.Airfoil(coordinates=geometry["airfoils"][index])
        output = airfoil.get_aero_from_neuralfoil(
            alpha=ALPHA_GRID_DEG,
            Re=reynolds,
            mach=mach,
            n_crit=9.0,
            xtr_upper=1.0,
            xtr_lower=1.0,
            model_size="xxxlarge",
        )
        tables.append(
            PolarTable(
                r_over_R=section_radius / radius,
                alpha_deg=ALPHA_GRID_DEG.copy(),
                lift=np.asarray(output["CL"], dtype=float),
                drag=np.asarray(output["CD"], dtype=float),
                analysis_confidence=np.asarray(
                    output["analysis_confidence"], dtype=float
                ),
            )
        )
    return tables


def _table_for_radius(tables: list[PolarTable], r_over_R: float) -> PolarTable:
    return min(tables, key=lambda table: abs(table.r_over_R - r_over_R))


def _empty_boundary_layer(
    self: SectionForces,
    alpha: float,
    reynolds_number: float,
    mach_number: float,
) -> BoundaryLayerState:
    del alpha, reynolds_number, mach_number
    self.pitching_moment_coefficient = 0.0
    side = BoundaryLayerSideState(*(0.0,) * 6)
    return BoundaryLayerState(upper=side, lower=side, analysis_confidence=1.0)


def run_lfprop(
    propeller: Propeller,
    tables: list[PolarTable],
    advance_ratio: float,
    rpm: float = RPM,
    *,
    use_polar_confidence: bool = False,
) -> SolverResult:
    """Run LFProp with the shared, precomputed section polars."""

    def coefficient_table(
        section: SectionForces,
        reynolds_number: float,
        mach_number: float,
        *,
        model_size: str | None = None,
    ) -> _CoefficientTable:
        del reynolds_number, mach_number, model_size
        table = _table_for_radius(tables, section.r / section.tip_radius)
        return _CoefficientTable(
            alpha=table.alpha_deg,
            lift_coefficient=table.lift,
            drag_coefficient=table.drag,
            pitching_moment_coefficient=np.zeros_like(table.alpha_deg),
            analysis_confidence=(
                np.ones_like(table.alpha_deg)
                if table.analysis_confidence is None
                else table.analysis_confidence
            ),
        )

    def confidence(section: SectionForces, phi: float) -> float:
        if not use_polar_confidence:
            return 1.0
        table = _table_for_radius(tables, section.r / section.tip_radius)
        alpha = np.degrees(section.theta - phi)
        if table.analysis_confidence is None:
            return 1.0
        return float(np.interp(alpha, table.alpha_deg, table.analysis_confidence))

    with (
        patch.object(SectionForces, "_coefficient_table", coefficient_table),
        patch.object(SectionForces, "_inflow_root_confidence", confidence),
        patch.object(
            SectionForces,
            "boundary_layer_characteristics",
            _empty_boundary_layer,
        ),
    ):
        analysis = BEMT(propeller, rpm=rpm, J=advance_ratio)

    performance = analysis.performance_for()
    sections = analysis.solution_for()
    finite = np.isfinite(sections["inflow_angle_deg"].to_numpy())
    return SolverResult(
        thrust_coefficient=performance.thrust_coefficient,
        power_coefficient=2.0 * np.pi * performance.torque_coefficient,
        radius=(sections.loc[finite, "r"] / propeller.geometry["tip_radius"]).to_numpy(),
        inflow_angle_deg=sections.loc[finite, "inflow_angle_deg"].to_numpy(),
        angle_of_attack_deg=sections.loc[finite, "angle_of_attack_deg"].to_numpy(),
        lift_coefficient=sections.loc[finite, "lift_coefficient"].to_numpy(),
        drag_coefficient=sections.loc[finite, "drag_coefficient"].to_numpy(),
    )


class _PyBEMTAirfoil:
    def __init__(self, table: PolarTable) -> None:
        self.table = table

    def Cl(self, alpha_rad: float) -> float:  # noqa: N802 - pyBEMT interface
        return float(
            np.interp(np.degrees(alpha_rad), self.table.alpha_deg, self.table.lift)
        )

    def Cd(self, alpha_rad: float) -> float:  # noqa: N802 - pyBEMT interface
        return float(
            np.interp(np.degrees(alpha_rad), self.table.alpha_deg, self.table.drag)
        )


def run_pybemt(
    propeller: Propeller,
    tables: list[PolarTable],
    advance_ratio: float,
    rpm: float = RPM,
) -> SolverResult:
    """Run pyBEMT's public section equations on the same radial elements."""
    if str(PYBEMT_ROOT) not in sys.path:
        sys.path.insert(0, str(PYBEMT_ROOT))
    from pybemt.rotor import Section  # noqa: PLC0415

    geometry = propeller.geometry
    radius = float(geometry["tip_radius"])
    diameter = 2.0 * radius
    omega = 2.0 * np.pi * rpm / 60.0
    v_inf = advance_ratio * (rpm / 60.0) * diameter
    rotor = SimpleNamespace(
        n_blades=propeller.n_blades,
        blade_radius=radius,
        radius_hub=float(geometry["hub_radius"]),
    )
    fluid = SimpleNamespace(rho=propeller.environment.rho, mu=propeller.environment.mu)
    sections = []
    thrust = 0.0
    torque = 0.0

    for index, table in zip(
        np.flatnonzero(propeller.aerodynamic_section_mask), tables, strict=True
    ):
        section = Section(
            _PyBEMTAirfoil(table),
            float(geometry["r"][index]),
            float(geometry["dr"][index]),
            np.radians(float(geometry["twist"][index])),
            float(geometry["chord"][index]),
            rotor,
            "rotor",
        )
        phi = scipy.optimize.bisect(
            section.func,
            0.01 * np.pi,
            0.9 * np.pi,
            args=(v_inf, omega),
            xtol=1.0e-8,
        )
        d_thrust, d_torque = section.forces(phi, v_inf, omega, fluid)
        thrust += d_thrust
        torque += d_torque
        sections.append((table.r_over_R, phi, section.AoA, section.Cl, section.Cd))

    values = np.asarray(sections, dtype=float)
    n_rps = rpm / 60.0
    return SolverResult(
        thrust_coefficient=thrust / (fluid.rho * n_rps**2 * diameter**4),
        power_coefficient=(torque * omega) / (fluid.rho * n_rps**3 * diameter**5),
        radius=values[:, 0],
        inflow_angle_deg=np.degrees(values[:, 1]),
        angle_of_attack_deg=values[:, 2],
        lift_coefficient=values[:, 3],
        drag_coefficient=values[:, 4],
    )


def run_zbemt(
    propeller: Propeller,
    tables: list[PolarTable],
    advance_ratio: float,
    rpm: float = RPM,
) -> SolverResult:
    """Run zBEMT's vectorized local-Glauert model with matching options."""
    if str(ZBEMT_ROOT) not in sys.path:
        sys.path.insert(0, str(ZBEMT_ROOT))
    from zbemt.bemt import (  # noqa: PLC0415
        BEMTConfig,
        MultiSectionTableAirfoil,
        Rotor,
        aggregate_results,
        solve_bemt,
    )

    geometry = propeller.geometry
    radius = float(geometry["tip_radius"])
    diameter = 2.0 * radius
    v_inf = advance_ratio * (rpm / 60.0) * diameter
    airfoil = MultiSectionTableAirfoil(
        {
            table.r_over_R: (table.alpha_deg, table.lift, table.drag)
            for table in tables
        }
    )
    rotor = Rotor(
        R=radius,
        Nb=propeller.n_blades,
        Omega_rpm=rpm,
        r_root_norm_geom=float(geometry["hub_radius"]) / radius,
        r_tip_norm_geom=1.0,
        r_geom=np.asarray(geometry["r"], dtype=float) / radius,
        chord_geom=np.asarray(geometry["chord"], dtype=float),
        theta_geom_deg=np.asarray(geometry["twist"], dtype=float),
    )
    config = BEMTConfig(
        Ne=100,
        Npsi=4,
        rho=propeller.environment.rho,
        a_sound=propeller.environment.a_inf,
        nu_air=propeller.environment.mu / propeller.environment.rho,
        is_propeller=True,
        inflow_field_model="glauert_local",
        prandtl_loss_mode="both",
        use_compressibility=False,
        reverse_flow_model="simple_flip",
        use_rotational_augmentation=False,
        use_radial_flow_correction=False,
        solver="bisection",
        max_iter=400,
        tol=1.0e-8,
    )
    maps = solve_bemt(rotor, airfoil, config, mu_x=0.0, Vz=v_inf)
    if not np.all(maps["converged"]):
        raise RuntimeError("zBEMT did not converge at every radial station.")
    integrated = aggregate_results(rotor, config, maps, export_settings=False)
    return SolverResult(
        thrust_coefficient=float(integrated["CT_prop"]),
        power_coefficient=float(integrated["CP_prop"]),
        radius=np.asarray(maps["r_norm_nodes"], dtype=float),
        inflow_angle_deg=np.degrees(np.mean(maps["phi"], axis=1)),
        angle_of_attack_deg=np.degrees(np.mean(maps["alpha_eff"], axis=1)),
        lift_coefficient=np.mean(maps["Cl"], axis=1),
        drag_coefficient=np.mean(maps["Cd"], axis=1),
    )


def _write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _plot_style() -> dict[str, object]:
    return {
        "axes.labelsize": 12,
        "axes.prop_cycle": cycler(color=plt.get_cmap("Set1").colors),
        "font.size": 12,
        "legend.fontsize": 9,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
    }


def plot_performance(rows: list[dict[str, object]]) -> None:
    """Plot measured and predicted thrust/power coefficient curves."""
    with plt.style.context(["science", "no-latex"]), plt.rc_context(_plot_style()):
        figure = Figure(figsize=(8.0, 3.8), facecolor="white")
        FigureCanvasAgg(figure)
        axes = figure.subplots(1, 2, sharex=True)
        axes[0].plot(UIUC_4007[:, 0], UIUC_4007[:, 1], "o", label="UIUC-Messung")
        axes[1].plot(UIUC_4007[:, 0], UIUC_4007[:, 2], "o", label="UIUC-Messung")
        line_styles = {"LFProp": "-", "pyBEMT": "--", "zBEMT": "-."}
        for solver in ("LFProp", "pyBEMT", "zBEMT"):
            selected = [row for row in rows if row["solver"] == solver]
            advance = [float(row["J"]) for row in selected]
            axes[0].plot(
                advance,
                [float(row["CT"]) for row in selected],
                linestyle=line_styles[solver],
                linewidth=2.0,
                label=solver,
            )
            axes[1].plot(
                advance,
                [float(row["CP"]) for row in selected],
                linestyle=line_styles[solver],
                linewidth=2.0,
                label=solver,
            )
        for axis in axes:
            axis.set_xlabel(r"Fortschrittsgrad $J$ [-]")
            axis.grid(True, linestyle=":", linewidth=0.5, alpha=0.45)
            axis.legend(frameon=False)
        axes[0].set_ylabel(r"Schubbeiwert $C_T$ [-]")
        axes[1].set_ylabel(r"Leistungsbeiwert $C_P$ [-]")
        figure.tight_layout(pad=0.5)
        for suffix in (".pdf", ".svg"):
            figure.savefig(
                Path(f"{OUTPUT_STEM}_performance{suffix}"),
                bbox_inches="tight",
                pad_inches=0.03,
                dpi=240,
            )
        figure.clear()


def plot_sectional(results: dict[str, SolverResult]) -> None:
    """Plot radial section states at the measured J=0.394 condition."""
    panels = (
        ("inflow_angle_deg", r"Anströmwinkel $\phi$ [$^\circ$]"),
        ("angle_of_attack_deg", r"Anstellwinkel $\alpha$ [$^\circ$]"),
        ("lift_coefficient", r"Auftriebsbeiwert $C_l$ [-]"),
        ("drag_coefficient", r"Widerstandsbeiwert $C_d$ [-]"),
    )
    with plt.style.context(["science", "no-latex"]), plt.rc_context(_plot_style()):
        figure = Figure(figsize=(8.0, 5.8), facecolor="white")
        FigureCanvasAgg(figure)
        axes = figure.subplots(2, 2)
        line_styles = {"LFProp": "-", "pyBEMT": "--", "zBEMT": "-."}
        for axis, (field, ylabel) in zip(axes.flat, panels, strict=True):
            for solver, result in results.items():
                axis.plot(
                    result.radius,
                    getattr(result, field),
                    linestyle=line_styles[solver],
                    linewidth=2.0,
                    label=solver,
                )
            axis.set_xlabel(r"Radialkoordinate $r/R$ [-]")
            axis.set_ylabel(ylabel)
            axis.grid(True, linestyle=":", linewidth=0.5, alpha=0.45)
            axis.legend(frameon=False)
        figure.tight_layout(pad=0.5)
        for suffix in (".pdf", ".svg"):
            figure.savefig(
                Path(f"{OUTPUT_STEM}_sectional{suffix}"),
                bbox_inches="tight",
                pad_inches=0.03,
                dpi=240,
            )
        figure.clear()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Evaluate every second UIUC point, while retaining J=0.394.",
    )
    args = parser.parse_args()

    check_external_solvers()
    propeller = make_propeller()
    indices = list(range(0, len(UIUC_4007), 2)) if args.quick else list(range(len(UIUC_4007)))
    if 7 not in indices:
        indices.append(7)
        indices.sort()

    performance_rows: list[dict[str, object]] = []
    sectional_results: dict[str, SolverResult] = {}
    for count, index in enumerate(indices, start=1):
        advance_ratio, measured_ct, measured_cp, _ = UIUC_4007[index]
        print(f"[{count}/{len(indices)}] J={advance_ratio:.3f}: building shared polars")
        tables = build_shared_polars(propeller, RPM, float(advance_ratio))
        results = {
            "LFProp": run_lfprop(propeller, tables, float(advance_ratio)),
            "pyBEMT": run_pybemt(propeller, tables, float(advance_ratio)),
            "zBEMT": run_zbemt(propeller, tables, float(advance_ratio)),
        }
        if index == 7:
            sectional_results = results
        for solver, result in results.items():
            performance_rows.append(
                {
                    "solver": solver,
                    "rpm": RPM,
                    "J": advance_ratio,
                    "CT": result.thrust_coefficient,
                    "CP": result.power_coefficient,
                    "CT_uiuc": measured_ct,
                    "CP_uiuc": measured_cp,
                    "CT_error_percent": 100.0
                    * (result.thrust_coefficient - measured_ct)
                    / measured_ct,
                    "CP_error_percent": 100.0
                    * (result.power_coefficient - measured_cp)
                    / measured_cp,
                }
            )

    metrics_rows: list[dict[str, object]] = []
    for solver in ("LFProp", "pyBEMT", "zBEMT"):
        solver_rows = [row for row in performance_rows if row["solver"] == solver]
        scopes = {
            "all J": solver_rows,
            "J <= 0.575": [row for row in solver_rows if float(row["J"]) <= 0.575],
        }
        for scope, selected in scopes.items():
            for coefficient in ("CT", "CP"):
                errors = np.asarray(
                    [
                        float(row[coefficient])
                        - float(row[f"{coefficient}_uiuc"])
                        for row in selected
                    ]
                )
                relative = np.asarray(
                    [
                        100.0
                        * (
                            float(row[coefficient])
                            - float(row[f"{coefficient}_uiuc"])
                        )
                        / float(row[f"{coefficient}_uiuc"])
                        for row in selected
                    ]
                )
                metrics_rows.append(
                    {
                        "solver": solver,
                        "scope": scope,
                        "coefficient": coefficient,
                        "sample_count": len(selected),
                        "mean_bias": float(np.mean(errors)),
                        "mae": float(np.mean(np.abs(errors))),
                        "rmse": float(np.sqrt(np.mean(errors**2))),
                        "mean_absolute_percent_error": float(
                            np.mean(np.abs(relative))
                        ),
                    }
                )

    sectional_rows: list[dict[str, object]] = []
    for solver, result in sectional_results.items():
        for values in zip(
            result.radius,
            result.inflow_angle_deg,
            result.angle_of_attack_deg,
            result.lift_coefficient,
            result.drag_coefficient,
            strict=True,
        ):
            sectional_rows.append(
                {
                    "solver": solver,
                    "J": 0.394,
                    "r_over_R": values[0],
                    "phi_deg": values[1],
                    "alpha_deg": values[2],
                    "cl": values[3],
                    "cd": values[4],
                }
            )

    _write_rows(Path(f"{OUTPUT_STEM}_performance.csv"), performance_rows)
    _write_rows(Path(f"{OUTPUT_STEM}_metrics.csv"), metrics_rows)
    _write_rows(Path(f"{OUTPUT_STEM}_sectional.csv"), sectional_rows)
    plot_performance(performance_rows)
    plot_sectional(sectional_results)
    print(f"UIUC source: {UIUC_SOURCE}")
    for row in metrics_rows:
        if row["scope"] != "all J":
            continue
        print(
            f"{row['solver']:7s} {row['coefficient']}: "
            f"MAPE={row['mean_absolute_percent_error']:.2f}%"
        )


if __name__ == "__main__":
    main()
