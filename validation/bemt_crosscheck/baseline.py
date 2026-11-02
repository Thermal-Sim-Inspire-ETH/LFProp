"""Record LFProp scalar/vectorized BEMT and per-section root diagnostics."""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from LFProp.Analyze import BEMT
from LFProp.propeller import Propeller

ROOT = Path(__file__).resolve().parent
BLADE = (
    ROOT.parents[1]
    / "Datasets/Optimization Results/NSGAII/newStress/multiJrelativestress/plotted_blades/pareto_blade_01.pkl"
)
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)


def main():
    blade = pickle.loads(BLADE.read_bytes())
    propeller = Propeller(blade)
    summaries, roots = [], []
    for j in (0.0, 0.3, 0.6):
        for vectorized in (True, False):
            mode = "vectorized" if vectorized else "scalar"
            solver = BEMT(
                propeller,
                rpm=blade["design_rpm"],
                J=j,
                vectorized_root=vectorized,
                calculate_boundary_layer=False,
                polar_workers=4,
            )
            frame = solver.solution_for()
            frame.to_csv(OUT / f"lfprop_{mode}_J{j:.1f}.csv")
            perf = solver.performance.iloc[0].to_dict()
            perf.update(J=j, mode=mode)
            summaries.append(perf)
            print(perf, flush=True)
            if vectorized:
                for index, section in solver._section_cache[blade["design_rpm"]]:
                    # solve() updates Re/Mach after finding phi. Restore the
                    # uninduced conditions actually used by the root solver.
                    velocity = np.hypot(section.v_inf, section.omega * section.r)
                    section.re = (
                        section.environment.rho
                        * velocity
                        * section.chord
                        / section.environment.mu
                    )
                    section.ma = velocity / section.environment.a_inf
                    for phi in section._candidate_inflow_roots():
                        roots.append(
                            dict(
                                J=j,
                                section=index,
                                r=section.r,
                                phi_deg=np.degrees(phi),
                                alpha_deg=np.degrees(section.theta - phi),
                                slope=section._fixed_point_slope(phi),
                                confidence=section._inflow_root_confidence(phi),
                                residual=section.residual_function(phi),
                            )
                        )
    pd.DataFrame(summaries).to_csv(OUT / "lfprop_performance.csv", index=False)
    pd.DataFrame(roots).to_csv(OUT / "root_candidates.csv", index=False)
    (OUT / "case.json").write_text(
        json.dumps(
            dict(
                blade=str(BLADE),
                rpm=blade["design_rpm"],
                rho=propeller.environment.rho,
                mu=propeller.environment.mu,
                a_inf=propeller.environment.a_inf,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
