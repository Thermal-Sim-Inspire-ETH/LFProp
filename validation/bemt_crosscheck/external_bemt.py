"""Independent BEMT comparisons with frozen section-specific polar tables.

pyBEMT's unmodified Section class supplies forces, Prandtl losses and
momentum residual. A bracket scan plus stable radial continuation replaces
its single broad bisection bracket, so all branches can be diagnosed.
At hover only, use a dimensional residual with pyBEMT's coefficients and
losses and reconstruct velocity using ap and phi, avoiding a*Vinf=inf*0.
zBEMT is also run natively; unlike LFProp/pyBEMT it omits induced swirl.
"""

import argparse
import json
import pickle
import sys
from types import SimpleNamespace

import aerosandbox as asb
import numpy as np
import pandas as pd
from baseline import BLADE, OUT
from scipy.optimize import brentq


class Polar:
    def __init__(self, alpha, cl, cd, max_gap=None):
        self.alpha, self.cl, self.cd = map(np.asarray, (alpha, cl, cd))
        self.max_gap = max_gap

    def _interp(self, angle, values):
        alpha = np.degrees(angle)
        if self.max_gap is not None:
            if len(self.alpha) < 2 or alpha < self.alpha[0] or alpha > self.alpha[-1]:
                return np.nan
            pos = int(
                np.clip(np.searchsorted(self.alpha, alpha), 1, len(self.alpha) - 1)
            )
            if self.alpha[pos] - self.alpha[pos - 1] > self.max_gap:
                return np.nan
        return float(np.interp(alpha, self.alpha, values))

    def Cl(self, alpha):
        return self._interp(alpha, self.cl)

    def Cd(self, alpha):
        return self._interp(alpha, self.cd)


def scan_roots(function):
    angles = np.radians(np.linspace(0.05, 89.9, 1801))
    values = []
    for phi in angles:
        try:
            values.append(function(phi))
        except (ValueError, ZeroDivisionError, OverflowError):
            values.append(np.nan)
    roots = []
    for a, b, fa, fb in zip(angles[:-1], angles[1:], values[:-1], values[1:]):
        if not np.isfinite(fa * fb) or fa * fb > 0:
            continue
        try:
            phi = brentq(function, a, b, xtol=1e-12)
            if abs(function(phi)) < 1e-7 and all(abs(phi - v) > 1e-6 for v in roots):
                roots.append(phi)
        except (ValueError, ZeroDivisionError, OverflowError):
            pass
    return roots


def pybemt_case(j, frame, polars, blade, section_class, label):
    rotor = SimpleNamespace(
        n_blades=blade["n_blades"],
        blade_radius=blade["tip_radius"],
        radius_hub=blade["hub_radius"],
    )
    omega = blade["design_rpm"] * np.pi / 30
    v_inf = j * blade["design_rpm"] / 60 * 2 * blade["tip_radius"]
    fluid = SimpleNamespace(rho=1.225, mu=1.81e-5)
    previous_phi = None
    rows, all_roots = [], []
    for row in frame.itertuples():
        if not np.isfinite(row.inflow_angle_deg):
            continue
        sec = section_class(
            polars[row.section],
            row.r,
            row.dr,
            np.radians(row.twist),
            row.chord,
            rotor,
            "propeller",
        )

        def state(phi):
            f = sec.tip_loss(phi)
            cn, ct = sec.airfoil_forces(phi)
            t = sec.sigma * ct / (4 * f * np.sin(phi) * np.cos(phi))
            ap = t / (1 + t)
            va = v_inf + omega * row.r * sec.sigma * cn / (
                4 * f * np.sin(phi) * np.cos(phi) * (1 + t)
            )
            vt = omega * row.r * (1 - ap)
            return va, vt

        def residual(phi):
            if j > 0:
                return sec.func(phi, v_inf, omega)
            va, vt = state(phi)
            return np.tan(phi) - va / vt

        roots = scan_roots(residual)
        stable = []
        for phi in roots:
            h = np.radians(0.01)
            va1, vt1 = state(phi + h)
            va0, vt0 = state(phi - h)
            slope = (np.arctan2(va1, vt1) - np.arctan2(va0, vt0)) / (2 * h)
            all_roots.append(
                dict(
                    J=j,
                    model=label,
                    section=row.section,
                    r=row.r,
                    phi_deg=np.degrees(phi),
                    alpha_deg=row.twist - np.degrees(phi),
                    slope=slope,
                    residual=residual(phi),
                )
            )
            if abs(slope) < 1:
                stable.append(phi)
        candidates = stable or roots
        if candidates:
            phi = (
                min(candidates, key=lambda p: abs(p - previous_phi))
                if previous_phi is not None
                else candidates[0]
            )
            previous_phi = phi
            if j > 0:
                thrust, torque = sec.forces(phi, v_inf, omega, fluid)
                a, ap = sec.induction_factors(phi)
                va, vt = (1 + a) * v_inf, (1 - ap) * omega * row.r
            else:
                f = sec.tip_loss(phi)
                _, ct = sec.airfoil_forces(phi)
                t = sec.sigma * ct / (4 * f * np.sin(phi) * np.cos(phi))
                ap = t / (1 + t)
                vt = (1 - ap) * omega * row.r
                va = vt * np.tan(phi)
                cn, ct = sec.airfoil_forces(phi)
                dynamic = (
                    0.5
                    * fluid.rho
                    * (va * va + vt * vt)
                    * rotor.n_blades
                    * row.chord
                    * row.dr
                )
                thrust, torque = dynamic * cn, dynamic * ct * row.r
            cl, cd = (
                sec.airfoil.Cl(np.radians(row.twist) - phi),
                sec.airfoil.Cd(np.radians(row.twist) - phi),
            )
            # Reject residual roots at a singularity or inconsistent branches.
            if abs(np.tan(phi) - va / vt) > 1e-5:
                thrust, torque = np.nan, np.nan
            result = dict(
                section=row.section,
                r=row.r,
                dr=row.dr,
                inflow_angle_deg=np.degrees(phi),
                angle_of_attack_deg=row.twist - np.degrees(phi),
                lift_coefficient=cl,
                drag_coefficient=cd,
                section_thrust=thrust,
                section_torque=torque,
                induced_velocity=va - v_inf,
                relative_velocity=np.hypot(va, vt),
                root_count=len(roots),
            )
        else:
            result = dict(section=row.section, r=row.r, dr=row.dr, root_count=0)
        rows.append(result)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / f"{label}_J{j:.1f}.csv", index=False)
    complete = "section_thrust" in table and table.section_thrust.notna().all()
    return dict(
        J=j,
        model=label,
        thrust=table.section_thrust.sum() if complete else None,
        torque=table.section_torque.sum() if complete else None,
        solved_sections=int(
            table.get("section_thrust", pd.Series(dtype=float)).notna().sum()
        ),
        total_sections=len(table),
    ), all_roots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pybemt", default="/tmp/lfprop-pybemt-reference")
    parser.add_argument("--zbemt", default="/home/dpusino/zBEMT")
    parser.add_argument("--xfoil", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, args.pybemt)
    from pybemt.rotor import Section

    sys.path.insert(0, args.zbemt)
    from zbemt.bemt import (
        BEMTConfig,
        MultiSectionTableAirfoil,
        Rotor,
        aggregate_results,
        solve_bemt,
    )

    blade = pickle.loads(BLADE.read_bytes())
    summaries, root_rows = [], []
    for j in (0.0, 0.3, 0.6):
        frame = pd.read_csv(OUT / f"lfprop_vectorized_J{j:.1f}.csv")
        v_inf = j * blade["design_rpm"] / 60 * 2 * blade["tip_radius"]
        polars = {}
        for row in frame.itertuples():
            if not np.isfinite(row.inflow_angle_deg):
                continue
            alpha = np.linspace(-20, 40, 121)
            re = round(
                1.225
                * np.hypot(v_inf, blade["design_rpm"] * np.pi / 30 * row.r)
                * row.chord
                / 1.81e-5,
                -3,
            )
            cached = OUT / f"neuralfoil_J{j:.1f}_section{row.section:02d}.csv"
            if cached.exists():
                data = pd.read_csv(cached)
            else:
                aero = asb.Airfoil(
                    coordinates=blade["airfoils"][row.section]
                ).get_aero_from_neuralfoil(
                    alpha=alpha,
                    Re=re,
                    mach=0,
                    n_crit=9,
                    xtr_upper=1,
                    xtr_lower=1,
                    model_size="xxxlarge",
                )
                data = pd.DataFrame(
                    dict(
                        alpha=alpha,
                        CL=np.asarray(aero["CL"]).ravel(),
                        CD=np.asarray(aero["CD"]).ravel(),
                        confidence=np.asarray(aero["analysis_confidence"]).ravel(),
                    )
                )
                data.to_csv(cached, index=False)
            polars[row.section] = Polar(data.alpha, data.CL, data.CD)
        summary, roots = pybemt_case(
            j, frame, polars, blade, Section, "pybemt_neuralfoil"
        )
        summaries.append(summary)
        root_rows.extend(roots)
        print(summary, flush=True)
        sections = {
            float(frame.loc[frame.section == idx, "r"].iloc[0] / blade["tip_radius"]): (
                p.alpha,
                p.cl,
                p.cd,
            )
            for idx, p in polars.items()
        }
        airfoil = MultiSectionTableAirfoil(sections)
        rotor = Rotor(
            R=blade["tip_radius"],
            Nb=blade["n_blades"],
            Omega_rpm=blade["design_rpm"],
            r_root_norm_geom=blade["hub_radius"] / blade["tip_radius"],
            r_tip_norm_geom=1.0,
            r_geom=blade["r"] / blade["tip_radius"],
            chord_geom=blade["chord"],
            theta_geom_deg=blade["twist"],
        )
        cfg = BEMTConfig(
            Ne=120,
            Npsi=4,
            rho=1.225,
            a_sound=343,
            nu_air=1.81e-5 / 1.225,
            is_propeller=True,
            use_compressibility=False,
            solver="bisection",
            max_iter=400,
            reverse_flow_model="simple_flip",
            inflow_field_model="glauert_local",
            tol=1e-9,
        )
        maps = solve_bemt(rotor, airfoil, cfg, mu_x=0.0, Vz=v_inf)
        performance = aggregate_results(rotor, cfg, maps, export_settings=False)
        summary = dict(
            J=j,
            model="zbemt_neuralfoil_no_swirl",
            thrust=performance["Thrust"],
            torque=performance["Torque"],
            convergence_pct=performance["convergence_pct"],
        )
        summaries.append(summary)
        print(summary, flush=True)
        ztable = pd.DataFrame(
            dict(
                r=maps["r_norm_nodes"] * blade["tip_radius"],
                inflow_angle_deg=np.degrees(maps["phi"][:, 0]),
                angle_of_attack_deg=np.degrees(maps["alpha_eff"][:, 0]),
                lift_coefficient=maps["Cl"][:, 0],
                drag_coefficient=maps["Cd"][:, 0],
                thrust_per_radius=blade["n_blades"] * maps["Fn"][:, 0],
                torque_per_radius=blade["n_blades"]
                * maps["Ft"][:, 0]
                * maps["r_norm_nodes"]
                * blade["tip_radius"],
                converged=maps["converged"][:, 0],
            )
        )
        ztable.to_csv(OUT / f"zbemt_neuralfoil_J{j:.1f}.csv", index=False)
        if args.xfoil:
            xfpolars = {}
            for idx in polars:
                data = pd.read_csv(
                    OUT / "xfoil" / f"J{j:.1f}_section{idx:02d}" / "polar.csv"
                )
                # Never interpolate across more than one missing 0.5-degree row.
                xfpolars[idx] = Polar(data.alpha, data.CL, data.CD, max_gap=1.01)
            summary, roots = pybemt_case(
                j, frame, xfpolars, blade, Section, "pybemt_xfoil"
            )
            summaries.append(summary)
            root_rows.extend(roots)
            print(summary, flush=True)
    pd.DataFrame(summaries).to_csv(OUT / "external_performance.csv", index=False)
    pd.DataFrame(root_rows).to_csv(OUT / "external_root_candidates.csv", index=False)
    (OUT / "external_settings.json").write_text(
        json.dumps(
            dict(
                pybemt=args.pybemt,
                zbemt=args.zbemt,
                pybemt_selection="stable roots then nearest previous radius; no NeuralFoil confidence filter",
                pybemt_hover="dimensional residual with native coefficients/losses; ap algebraic limit; Va=Vt*tan(phi)",
                zbemt_settings="native solve_bemt with bisection; 120 radial nodes; 4 azimuthal nodes; no induced swirl",
                polars="frozen uninduced Re rounded to 1000, Mach=0, Ncrit=9; matches LFProp",
                xfoil_max_interpolation_gap_deg=1.01,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
