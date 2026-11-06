"""Find local BEMT roots using only converged XFOIL polar points."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from LFProp import Propeller
from LFProp.Analyze._aerodynamic_cache import SectionAerodynamicCache
from LFProp.Analyze.section import SectionForces, _CoefficientTable

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "results"


def main():
    propeller = Propeller.from_file(ROOT / "Data/10x7E.pkl")
    g = propeller.geometry
    metadata = json.loads((OUT / "xfoil/summary.json").read_text())
    rows = []
    with threadpool_limits(1, user_api="blas"):
        for meta in metadata:
            ratio = meta["r_over_R"]
            r = ratio * g["tip_radius"]
            i = int(
                np.clip(
                    np.searchsorted(g["r"], r, side="right") - 1, 0, len(g["r"]) - 2
                )
            )
            t = (r - g["r"][i]) / (g["r"][i + 1] - g["r"][i])
            coords = (1 - t) * g["airfoils"][i] + t * g["airfoils"][i + 1]
            chord = float((1 - t) * g["chord"][i] + t * g["chord"][i + 1])
            twist = float((1 - t) * g["twist"][i] + t * g["twist"][i + 1])
            cache = SectionAerodynamicCache(coords, "cpu")
            sec = SectionForces(
                cache.airfoil,
                r=float(r),
                dr=1.0,
                chord=chord,
                theta=np.radians(twist),
                environment=propeller.environment,
                omega=7000 * np.pi / 30,
                tip_radius=g["tip_radius"],
                hub_radius=g["hub_radius"],
                n_blades=propeller.n_blades,
                aerodynamic_cache=cache,
            )
            sec.v_inf = 0.0
            speed = sec.omega * r
            sec.re = sec.environment.rho * speed * chord / sec.environment.mu
            sec.ma = speed / sec.environment.a_inf
            data = (
                pd.read_csv(OUT / "xfoil" / f"rR_{ratio:.6f}" / "polar.csv")
                .sort_values("alpha")
                .drop_duplicates("alpha")
            )
            if len(data) < 2:
                continue
            a = data.alpha.to_numpy()
            key = sec._coefficient_table_key(sec.re, sec.ma)
            sec._tables[key] = _CoefficientTable(
                a,
                data.CL.to_numpy(),
                data.CD.to_numpy(),
                data.CM.to_numpy(),
                np.ones(len(a)),
            )
            lower = max(0.01, twist - a[-1])
            upper = min(89.9, twist - a[0])
            roots = sec._scan_inflow_grid(np.radians(np.linspace(lower, upper, 6000)))
            for phi in roots:
                alpha, cl, cd, *_ = sec.section_parameters(phi)
                idx = int(np.clip(np.searchsorted(a, alpha), 1, len(a) - 1))
                gap = a[idx] - a[idx - 1]
                if gap > 0.500001:
                    continue
                slope = sec._fixed_point_slope(phi)
                rows.append(
                    dict(
                        r_over_R=ratio,
                        phi_deg=np.degrees(phi),
                        alpha_deg=alpha,
                        cl=cl,
                        cd=cd,
                        slope=slope,
                        stable_iteration=abs(slope) < 1,
                        polar_gap_deg=gap,
                        residual=sec.residual_function(phi),
                    )
                )
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "xfoil_roots.csv", index=False)
    print(result.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
