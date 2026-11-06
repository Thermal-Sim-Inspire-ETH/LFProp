"""Map hover BEMT branches around the APC 10x7E midspan transition.

The generated loft uses pointwise linear interpolation of stored normalized
section coordinates and linear interpolation of chord and twist; all original
stations in the interval are included exactly. This is a refinement of that
interpolated geometry, not new measured blade geometry.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from LFProp import Propeller
from LFProp.Analyze._aerodynamic_cache import SectionAerodynamicCache
from LFProp.Analyze.section import SectionForces

OUT = Path(__file__).resolve().parent / "results"
ROOT = Path(__file__).resolve().parents[3]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    propeller = Propeller.from_file(ROOT / "Data/10x7E.pkl")
    g = propeller.geometry
    R = float(g["tip_radius"])
    radii = np.unique(
        np.r_[
            np.linspace(0.42, 0.56, 169) * R,
            g["r"][(g["r"] >= 0.42 * R) & (g["r"] <= 0.56 * R)],
        ]
    )
    angle_grid = np.radians(np.linspace(0.01, 89.9, 4496))
    all_roots, station_data = [], []
    with threadpool_limits(1, user_api="blas"):
        for index, radius in enumerate(radii):
            i = int(
                np.clip(
                    np.searchsorted(g["r"], radius, side="right") - 1,
                    0,
                    len(g["r"]) - 2,
                )
            )
            t = (radius - g["r"][i]) / (g["r"][i + 1] - g["r"][i])
            coords = (1 - t) * g["airfoils"][i] + t * g["airfoils"][i + 1]
            chord = float((1 - t) * g["chord"][i] + t * g["chord"][i + 1])
            twist = float((1 - t) * g["twist"][i] + t * g["twist"][i + 1])
            cache = SectionAerodynamicCache(coords, "auto")
            section = SectionForces(
                cache.airfoil,
                r=float(radius),
                dr=1.0,
                chord=chord,
                theta=np.radians(twist),
                environment=propeller.environment,
                omega=7000 * np.pi / 30,
                tip_radius=R,
                hub_radius=g["hub_radius"],
                n_blades=propeller.n_blades,
                aerodynamic_cache=cache,
            )
            section.v_inf = 0.0
            speed = section.omega * radius
            section.re = (
                section.environment.rho * speed * chord / section.environment.mu
            )
            section.ma = speed / section.environment.a_inf
            # Add all interpolation knots to the fine scan to capture short branches.
            polar = section._coefficient_table(section.re, section.ma)
            knots = section.theta - np.radians(polar.alpha)
            grid = np.unique(
                np.r_[
                    angle_grid,
                    knots[(knots > angle_grid[0]) & (knots < angle_grid[-1])],
                ]
            )
            roots = section._scan_inflow_grid(grid)
            if not roots:
                raise RuntimeError(f"No root at r/R={radius / R}")
            section_rows = []
            for phi in roots:
                alpha, cl, cd, loss, u, ap, w, cn, ct, va, vt = (
                    section.section_parameters(phi)
                )
                slope = section._fixed_point_slope(phi)
                row = dict(
                    index=index,
                    r=float(radius),
                    r_over_R=float(radius / R),
                    phi_deg=float(np.degrees(phi)),
                    alpha_deg=float(alpha),
                    cl=float(cl),
                    cd=float(cd),
                    confidence=float(section._inflow_root_confidence(phi)),
                    slope=float(slope),
                    stable_iteration=bool(np.isfinite(slope) and abs(slope) < 1),
                    residual=float(section.residual_function(phi)),
                    thrust_per_radius=float(
                        0.5
                        * section.environment.rho
                        * w**2
                        * section.n_blades
                        * chord
                        * cn
                    ),
                )
                all_roots.append(row)
                section_rows.append(row)
            station_data.append(
                dict(
                    index=index,
                    r=float(radius),
                    r_over_R=float(radius / R),
                    chord=chord,
                    twist=twist,
                    reynolds=float(section.re),
                    mach=float(section.ma),
                    re_bin=round(section.re, -3),
                    mach_bin=round(section.ma, 2),
                    roots=len(roots),
                )
            )
            if (index + 1) % 25 == 0:
                print(f"{index + 1}/{len(radii)} stations", flush=True)
    roots_df = pd.DataFrame(all_roots)
    stations = pd.DataFrame(station_data)
    roots_df.to_csv(OUT / "roots.csv", index=False)
    stations.to_csv(OUT / "stations.csv", index=False)

    def follow(indices):
        previous = None
        rows = []
        for idx in indices:
            subset = roots_df[roots_df["index"] == idx]
            stable = subset[subset.stable_iteration]
            choices = stable if len(stable) else subset
            if previous is None:
                chosen = choices.iloc[0] if indices.step > 0 else choices.iloc[-1]
            else:
                chosen = choices.iloc[
                    np.argmin(np.abs(choices.phi_deg.to_numpy() - previous))
                ]
            previous = float(chosen.phi_deg)
            rows.append(chosen)
        return pd.DataFrame(rows).sort_values("index")

    outward = follow(range(len(radii)))
    inward = follow(range(len(radii) - 1, -1, -1))
    outward.to_csv(OUT / "outward.csv", index=False)
    inward.to_csv(OUT / "inward.csv", index=False)
    delta = np.abs(outward.phi_deg.to_numpy() - inward.phi_deg.to_numpy())
    multi = stations[stations.roots > 1]
    overlap = stations[delta > 0.05]
    report = dict(
        stations=len(stations),
        total_roots=len(roots_df),
        multiple_root_stations=len(multi),
        multi_root_range=[float(multi.r_over_R.min()), float(multi.r_over_R.max())]
        if len(multi)
        else None,
        continuation_disagreement_stations=len(overlap),
        disagreement_range=[
            float(overlap.r_over_R.min()),
            float(overlap.r_over_R.max()),
        ]
        if len(overlap)
        else None,
        maximum_phi_difference_deg=float(delta.max()),
        integrated_thrust_over_sweep_outward_N=float(
            np.trapezoid(outward.thrust_per_radius, outward.r)
        ),
        integrated_thrust_over_sweep_inward_N=float(
            np.trapezoid(inward.thrust_per_radius, inward.r)
        ),
        note="Linear loft between provided section coordinates; finite grid and knot scan; continuation is diagnostic, not a physical hysteresis model.",
    )
    (OUT / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
