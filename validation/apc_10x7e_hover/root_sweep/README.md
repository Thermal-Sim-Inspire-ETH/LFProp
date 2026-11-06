# APC 10×7E hover root sweep at 7000 RPM

This study resolves the multi-root region found in the adjacent 10×7E
three-solver comparison. It uses the bundled geometry, 7000 RPM, J = 0,
rho = 1.225 kg/m³, mu = 1.81e-5 Pa s and a = 343 m/s. At 175 radii between
r/R = 0.42 and 0.56, including every original section in that interval, the
section coordinates, chord and twist are linearly interpolated between the
stored stations. This is a refinement of the available geometry, not new
measured geometry. The current xxxlarge NeuralFoil polar, Reynolds and Mach
rounding, and LFProp section equations are used. The GPU float32 backend
is used when available. At each section, the complete positive-angle interval
from 0.01° to 89.9° is scanned at about 0.02° with polar interpolation knots
included; candidates are refined and checked against the scalar residual.
Root pairs closer than the scan resolution or tangential roots without a sign
change can still escape detection.

Three roots are found at 17 of the 175 samples, from r/R = 0.480833 to
0.493333. The finite radial sampling does not establish exact branch bounds.
At the original section 21 (r/R = 0.48614):

| Phi [°] | Alpha [°] | CL | NeuralFoil confidence | Fixed-point slope | dT/dr [N/m] |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 9.6206 | 15.0033 | 0.8865 | 0.202 | −0.487 | 48.657 |
| 11.2002 | 13.4237 | 1.1764 | 0.505 | 2.428 | 66.897 |
| 12.2315 | 12.3924 | 1.3860 | 0.632 | 0.229 | 79.861 |

The outer two roots satisfy the numerical fixed-point slope criterion;
this does not establish physical dynamic stability. A diagnostic continuation
selecting the nearest numerically stable root moves outward on the lower-phi
branch until between r/R 0.493333 and 0.494167, whereas the same procedure
moving inward remains on the upper-phi branch until between 0.480000 and
0.480833. Its maximum discrepancy is 2.704°. These are root-tracking
choices, not a simulated physical hysteresis loop. They change the trapezoidal
integral of dT/dr over **only r/R = 0.42–0.56** from 1.23899 to 1.29154 N,
a 0.05255 N difference. This is not a recalculated full-rotor thrust.
Reynolds and Mach rounding introduce discrete polar changes in this sweep,
including the Re-bin change at the original section; the branch bounds should
not be treated as high-precision physical bifurcation locations.

## XFOIL section-polar check

XFOIL 6.99 was run on five interpolated sections at r/R = 0.478, 0.482,
0.48614, 0.490 and 0.498. The actual polar-query conditions are used:
Re rounded to 1000, Mach to 0.01, Ncrit 9, free transition, 160 panels,
160 iterations per angle, VACC 0, and one increasing alpha sweep from 0° to
22° in 0.25° steps. Only rows written to the XFOIL polar file are used. The
BEMT residual is evaluated with XFOIL CL/CD; extrapolation outside the saved
polar and interpolation across gaps greater than 0.5° are rejected.

One accepted root was found at each of the five tested radii. At the original
station, XFOIL gives phi = 11.6666°, alpha = 12.9573°, CL = 1.2672, between
the two numerically stable NeuralFoil-based roots. XFOIL did not save the
14.75° and 15.0° points at this station: the resulting 0.75° gap covers the
low-phi NeuralFoil solution, so this check cannot exclude an XFOIL root there.
The displayed XFOIL polar uses markers to expose missing points.

XFOIL is an independent execution of a related 2-D airfoil model, not
independent experimental confirmation: NeuralFoil was trained on XFOIL data.
Neither resolves rotating 3-D separated flow. No matched sectional measurements
or ready-to-run 3-D flow solution for this case were found in the workspace,
and no 3-D CFD calculation was performed. The results do not establish which
root is physically correct.

`results/root_branches.png` and PDF show all roots, directional continuations,
NeuralFoil confidence and the section-21 polar comparison. `roots.csv`,
`outward.csv`, `inward.csv`, `stations.csv`, `xfoil_roots.csv` and the raw
XFOIL inputs, logs and polars retain the data. XFOIL paths in `xfoil_check.py`
point to the locally available binary and floating-point trap compatibility
library documented in `validation/bemt_crosscheck/README.md`.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python validation/apc_10x7e_hover/root_sweep/sweep.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python validation/apc_10x7e_hover/root_sweep/xfoil_check.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python validation/apc_10x7e_hover/root_sweep/xfoil_roots.py
MPLCONFIGDIR=/tmp/lfprop-mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python validation/apc_10x7e_hover/root_sweep/plot.py
```
