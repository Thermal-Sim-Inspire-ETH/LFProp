"""Compare APC 10x7E at 7000 RPM using matched section polar tables.

Requires the audited checkouts of pyBEMT and zBEMT documented in
validation/bemt_crosscheck/README.md. pyBEMT is adapted for hover and uses
a diagnostic root scan; zBEMT is its native axial-only solver.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "results"
sys.path.insert(0, str(ROOT / "validation/bemt_crosscheck"))
sys.path.insert(0, str(ROOT / "validation"))
sys.path.insert(0, "/tmp/lfprop-pybemt-reference")
sys.path.insert(0, "/home/dpusino/zBEMT")

import external_bemt as ext  # noqa: E402
from bemt_external_comparison import PolarTable, run_lfprop  # noqa: E402
from pybemt.rotor import Section  # noqa: E402
from zbemt.bemt import (  # noqa: E402
    BEMTConfig,
    MultiSectionTableAirfoil,
    Rotor,
    aggregate_results,
    solve_bemt,
)
from zbemt_difference_diagnosis import _section_parameters_without_swirl  # noqa: E402

from LFProp import Propeller  # noqa: E402
from LFProp.Analyze import BEMT, BEMTAerodynamicCache  # noqa: E402
from LFProp.Analyze.section import SectionForces  # noqa: E402


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ext.OUT = OUT
    with threadpool_limits(1, user_api="blas"):
        propeller = Propeller.from_file(ROOT / "Data/10x7E.pkl")
        geometry = propeller.geometry
        rpm, j = 7000.0, 0.0
        bemt = BEMT(
            propeller,
            rpm=rpm,
            J=j,
            calculate_boundary_layer=False,
            aerodynamic_cache=BEMTAerodynamicCache("cpu"),
        )
        frame = bemt.solution_for().copy()
        frame["section"] = frame.index.to_numpy()
        frame.to_csv(OUT / "lfprop.csv", index=False)
        scalar = BEMT(
            propeller,
            rpm=rpm,
            J=j,
            calculate_boundary_layer=False,
            vectorized_root=False,
            aerodynamic_cache=BEMTAerodynamicCache("cpu"),
        )
        scalar.solution_for().to_csv(OUT / "lfprop_scalar.csv")
        blade = dict(geometry, design_rpm=rpm, n_blades=propeller.n_blades)
        sections = bemt._section_cache[rpm]
        if any(
            not np.isfinite(frame.loc[index, "inflow_angle_deg"])
            for index, _ in sections
        ):
            raise RuntimeError("LFProp did not solve every active section")
        polars = {}
        for index, section in sections:
            velocity = np.hypot(0.0, section.omega * section.r)
            reynolds = (
                section.environment.rho
                * velocity
                * section.chord
                / section.environment.mu
            )
            mach = velocity / section.environment.a_inf
            table = section._coefficient_table(reynolds, mach)
            polars[index] = ext.Polar(
                table.alpha, table.lift_coefficient, table.drag_coefficient
            )
        pyperf, root_rows = ext.pybemt_case(j, frame, polars, blade, Section, "pybemt")
        pd.DataFrame(root_rows).to_csv(OUT / "pybemt_roots.csv", index=False)
        if pyperf["solved_sections"] != len(sections):
            raise RuntimeError(f"pyBEMT did not solve all sections: {pyperf}")
        # Isolate equation differences from branch choice: supply the LFProp
        # root only as an oracle for selecting among pyBEMT's scanned roots.
        original_scan = ext.scan_roots
        reference_angles = iter(
            frame.loc[frame.inflow_angle_deg.notna(), "inflow_angle_deg"].to_numpy()
        )

        def match_reference_branch(residual):
            reference = np.radians(next(reference_angles))
            roots = original_scan(residual)
            return [min(roots, key=lambda phi: abs(phi - reference))] if roots else []

        with patch.object(ext, "scan_roots", match_reference_branch):
            matched, _ = ext.pybemt_case(
                j, frame, polars, blade, Section, "pybemt_matched_branch"
            )
        diagnostic_polars = [
            PolarTable(
                float(frame.loc[index, "r"] / geometry["tip_radius"]),
                polar.alpha,
                polar.cl,
                polar.cd,
            )
            for index, polar in polars.items()
        ]
        with patch.object(
            SectionForces, "section_parameters", _section_parameters_without_swirl
        ):
            no_swirl = run_lfprop(
                propeller, diagnostic_polars, j, rpm=rpm, use_polar_confidence=False
            )
        diameter = 2 * geometry["tip_radius"]
        no_swirl_thrust = (
            no_swirl.thrust_coefficient
            * propeller.environment.rho
            * (rpm / 60) ** 2
            * diameter**4
        )
        airfoil = MultiSectionTableAirfoil(
            {
                float(frame.loc[index, "r"] / geometry["tip_radius"]): (
                    polar.alpha,
                    polar.cl,
                    polar.cd,
                )
                for index, polar in polars.items()
            }
        )
        rotor = Rotor(
            R=geometry["tip_radius"],
            Nb=propeller.n_blades,
            Omega_rpm=rpm,
            r_root_norm_geom=geometry["hub_radius"] / geometry["tip_radius"],
            r_tip_norm_geom=1.0,
            r_geom=geometry["r"] / geometry["tip_radius"],
            chord_geom=geometry["chord"],
            theta_geom_deg=geometry["twist"],
        )
        zs = []
        for count in (60, 120, 240, 480, 960):
            cfg = BEMTConfig(
                Ne=count,
                Npsi=4,
                rho=propeller.environment.rho,
                a_sound=propeller.environment.a_inf,
                nu_air=propeller.environment.mu / propeller.environment.rho,
                is_propeller=True,
                use_compressibility=False,
                use_rotational_augmentation=False,
                use_radial_flow_correction=False,
                prandtl_loss_mode="both",
                solver="bisection",
                max_iter=400,
                reverse_flow_model="simple_flip",
                inflow_field_model="glauert_local",
                tol=1e-9,
            )
            maps = solve_bemt(rotor, airfoil, cfg, mu_x=0.0, Vz=0.0)
            perf = aggregate_results(rotor, cfg, maps, export_settings=False)
            zs.append(
                {
                    "nodes": count,
                    "thrust_N": float(perf["Thrust"]),
                    "torque_Nm": float(perf["Torque"]),
                    "convergence_pct": float(perf["convergence_pct"]),
                }
            )
            ztable = pd.DataFrame(
                {
                    "r": maps["r_norm_nodes"] * geometry["tip_radius"],
                    "inflow_angle_deg": np.degrees(maps["phi"][:, 0]),
                    "angle_of_attack_deg": np.degrees(maps["alpha_eff"][:, 0]),
                    "lift_coefficient": maps["Cl"][:, 0],
                    "drag_coefficient": maps["Cd"][:, 0],
                    "thrust_per_radius": propeller.n_blades * maps["Fn"][:, 0],
                    "converged": maps["converged"][:, 0],
                }
            )
            ztable.to_csv(OUT / f"zbemt_{count}.csv", index=False)
            print("zBEMT", zs[-1], flush=True)
        performance = bemt.performance_for()
        report = {
            "rpm": rpm,
            "advance_ratio": j,
            "density_kg_m3": propeller.environment.rho,
            "neuralfoil_model": "xxxlarge",
            "polar_mach_rounding": 2,
            "active_sections": len(sections),
            "lfprop": {"thrust_N": performance.thrust, "torque_Nm": performance.torque},
            "lfprop_scalar": {
                "thrust_N": scalar.performance_for().thrust,
                "torque_Nm": scalar.performance_for().torque,
            },
            "pybemt": pyperf,
            "pybemt_matched_branch": matched,
            "lfprop_without_swirl_diagnostic": {
                "thrust_N": no_swirl_thrust,
                "note": "Uses an axial-only section equation and disables confidence filtering for root selection.",
            },
            "zbemt": zs,
            "notes": "pyBEMT uses dimensional hover residual and independent multi-root scan, zBEMT has axial induction only and interpolates radial polars.",
        }
        (OUT / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
