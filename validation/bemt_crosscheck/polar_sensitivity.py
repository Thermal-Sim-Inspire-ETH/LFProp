"""Isolate Reynolds/Mach binning without changing production solver files."""

import pickle

import numpy as np
import pandas as pd
from baseline import BLADE, OUT

from LFProp.Analyze import BEMT
from LFProp.Analyze.section import SectionForces, _CoefficientTable
from LFProp.propeller import Propeller


def main():
    blade = pickle.loads(BLADE.read_bytes())
    original = SectionForces._coefficient_table
    summaries = []
    for physical_mach in (False, True):
        label = "exact_Re_Mach" if physical_mach else "exact_Re_M0"

        def table(self, reynolds_number, mach_number, *, model_size=None):
            mach = mach_number if physical_mach else 0.0
            key = (
                float(reynolds_number),
                float(mach),
                model_size or self.neuralfoil_config.model_size,
            )
            if key not in self._tables:
                alpha = np.linspace(-20, 40, 121)
                aero = self._query_neuralfoil(
                    alpha=alpha, Re=reynolds_number, mach=mach, model_size=model_size
                )
                self._tables[key] = _CoefficientTable(
                    alpha,
                    np.asarray(aero["CL"]),
                    np.asarray(aero["CD"]),
                    np.asarray(aero["CM"]),
                    np.asarray(aero["analysis_confidence"]),
                )
            return self._tables[key]

        try:
            SectionForces._coefficient_table = table
            for j in (0.0, 0.3, 0.6):
                solver = BEMT(
                    Propeller(blade),
                    rpm=blade["design_rpm"],
                    J=j,
                    calculate_boundary_layer=False,
                    polar_workers=4,
                )
                solver.solution_for().to_csv(OUT / f"lfprop_{label}_J{j:.1f}.csv")
                result = solver.performance.iloc[0].to_dict()
                result.update(J=j, mode=label)
                summaries.append(result)
                print(result, flush=True)
        finally:
            SectionForces._coefficient_table = original
    pd.DataFrame(summaries).to_csv(OUT / "polar_sensitivity.csv", index=False)


if __name__ == "__main__":
    main()
