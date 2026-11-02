# BEMT / XFOIL cross-check: plotted Pareto blade 1

The comparison reproduces a stall-related radial jump at hover and a separate
root-selection discrepancy at J = 0.3. No production solver changes were made.

## Case and scope

- Geometry: `Datasets/Optimization Results/NSGAII/newStress/multiJrelativestress/plotted_blades/pareto_blade_01.pkl`.
- RPM: 5429.6875; two blades; radius 0.126984811856227 m.
- Conditions: J = 0, 0.3, 0.6; axial inflow; rho = 1.225 kg/m³;
  dynamic viscosity = 1.81e-5 Pa s; sound speed = 343 m/s.
- 29 aerodynamic sections; hub-construction sections are excluded.
- Prandtl tip and hub losses enabled; optional rotational, radial-flow and
  compressibility corrections disabled, matching the LFProp defaults.

Results and raw section polars are in `results/`. Figures are PNG and PDF in
`results/plots/`:

- [Radial solver comparison](results/plots/radial_comparison.png)
- [Hover polars around the stall transition](results/plots/hover_stall_polars.png)
- [Multiple-root residual at J = 0.3](results/plots/multiple_roots_J03.png)

## Findings

### The hover jump is reproduced with XFOIL polars

LFProp's scalar and vectorized paths agree at hover. Between sections 17 and 18
(r/R = 0.5203 and 0.5518), the operating state changes sharply:

| Quantity | Section 17 | Section 18 |
|---|---:|---:|
| Inflow angle [deg] | 10.509 | 12.620 |
| Angle of attack [deg] | 16.330 | 12.896 |
| CL | 0.792 | 1.153 |
| CD | 0.199 | 0.0651 |

The inner station is on the stalled, high-drag portion of the polar; the next
station is on its higher-lift, lower-drag side. XFOIL predicts the same strong
polar change around 14–16 degrees. A BEMT calculation using the XFOIL polars
also jumps between these same two sampled radial stations (alpha approximately
16.068 to 13.104 degrees). Thus this feature is not solely a NeuralFoil
prediction or a vectorization error.

This establishes consistency between section models, not a physical
discontinuity of a real rotating blade. BEMT treats annuli independently and
does not resolve radial flow or separated three-dimensional structures. The
sampled calculation also does not determine whether a radially refined branch
would turn sharply or terminate between these stations. XFOIL itself has
limited separated-flow capability; a converged deep-stall point is not
experimental validation. NeuralFoil is trained on XFOIL data, so agreement is
not independent validation of the underlying aerodynamic assumptions
([NeuralFoil author documentation](https://github.com/peterdsharpe/NeuralFoil)).

### A distinct branch-selection discrepancy exists at J = 0.3

At section 11, r = 0.0421117 m (r/R approximately 0.3316), the LFProp residual
has three roots:

| Inflow angle [deg] | Alpha [deg] | Fixed-point slope | NeuralFoil confidence |
|---|---:|---:|---:|
| 23.897806 | 14.101434 | -0.096982 | 0.691535 |
| 25.810912 | 12.188328 | 3.161665 | 0.879944 |
| 26.837949 | 11.161291 | -0.371307 | 0.942124 |

The outer two roots meet the code's absolute-slope-below-one criterion.
This is a numerical fixed-point stability criterion, not a demonstrated
physical stability result.

The vectorized path accepts the 23.898-degree root from its independently
initialized iteration. The scalar path selects the higher-confidence
26.838-degree root. This is a 2.940-degree inflow-angle discrepancy and changes
the full-propeller thrust by 0.534% (6.988715 versus 7.026027 N).

The pyBEMT section model with a diagnostic root scan and radial continuation
selects the same branch as LFProp's scalar path for this case. The XFOIL-polar
calculation also selects an attached-flow root at this station, with alpha
approximately 11.148 degrees. These comparisons support investigating the
inconsistent branch-selection policies; they do not establish a universally
correct branch-selection rule.

### Independent momentum implementation agrees when polar inputs match

The unmodified pyBEMT `Section` implementation supplies its own force
coefficients, analytic Prandtl losses, induction factors, and forward-flight
momentum residual. The adapter supplies the same section-specific NeuralFoil
polar tables as LFProp, scans brackets, classifies roots by the fixed-point
slope, and applies radial continuation among the accepted candidates. This is
a comparison with the pyBEMT section implementation, not an unchanged run of
its top-level `Solver.run()`.

At hover, the usual axial induction factor a = vi/Vinf is singular. The
adapter instead evaluates the equivalent dimensional residual using pyBEMT's
coefficients and loss factors and obtains Va = Vt tan(phi). It does not use
a*Vinf at Vinf = 0. This adaptation is confined to the diagnostic script.

| J | LFProp vectorized thrust [N] | LFProp scalar thrust [N] | pyBEMT + matched NeuralFoil thrust [N] |
|---:|---:|---:|---:|
| 0.0 | 8.012023 | 8.012023 | 8.011940 |
| 0.3 | 6.988715 | 7.026027 | 7.025967 |
| 0.6 | 4.370904 | 4.370904 | 4.370870 |

The independent results differ from the scalar LFProp thrust by less than
0.002%, and inflow angles differ by less than 0.00061 degrees. LFProp's
interpolated loss table versus pyBEMT's analytic loss evaluation accounts for
small residual differences. `summarize.py` asserts the agreement thresholds.

### XFOIL comparison and convergence coverage

XFOIL 6.99 was run on each stored airfoil, re-paneled to 160 nodes, with Ncrit = 9,
free transition, VACC = 0, and 120 iterations per attempted angle. Independent
positive and negative angle sweeps start at zero and cover -40 to +40 degrees
at 0.5-degree spacing. These are single-direction sweeps, not a hysteresis study.

For an apples-to-apples comparison, XFOIL uses LFProp's actual polar query
conditions: the uninduced local Reynolds number rounded to 1000, and Mach = 0.
Polars are frozen during each BEMT section solve. This reproduces LFProp's
current policy rather than iterating polar Re/Mach to the induced velocity.
The stored coordinates are common input; NeuralFoil internally fits a Kulfan
representation, whereas XFOIL re-panels the coordinates directly.

Only rows saved by XFOIL are accepted as converged. No values are extrapolated
outside a converged polar, and interpolation is allowed only across gaps of at
most 1 degree. Some stalled, low-Re sections therefore have no usable BEMT root.

| J | Sections solved | LFProp thrust on these sections [N] | XFOIL-polar BEMT thrust on these sections [N] | Difference |
|---:|---:|---:|---:|---:|
| 0.0 | 25/29 | 7.843323 | 7.876924 | +0.428% |
| 0.3 | 28/29 | 6.960043 | 7.016169 | +0.806% |
| 0.6 | 29/29 | 4.370904 | 4.412760 | +0.958% |

At hover the missing sections are 8, 9, 10, and 12; at J = 0.3 section 8 is
missing. The solved sections account for 97.894% and 99.590% of LFProp's
predicted thrust, respectively. Those percentages describe LFProp's load
coverage, not a bound on the missing XFOIL loads. Full XFOIL-polar thrust is
reported only at J = 0.6; incomplete cases remain blank in
`results/external_performance.csv`.

The Ubuntu XFOIL binary initially aborted on an enabled Fortran floating-point
trap. `xfoil_no_traps.c` disables only that runtime trap setting, corresponding
to builds without `-ffpe-trap`. IEEE NaN/Inf arithmetic, the XFOIL equations, and
convergence criteria are unchanged. Raw commands' settings, saved polars,
return codes, and iteration logs are retained under `results/xfoil/`.

### A second BEMT implementation has different model assumptions

Native zBEMT `solve_bemt` was also run with matched NeuralFoil tables, no
compressibility or rotational corrections, and Prandtl tip/root losses. Its
native bisection solver converged at all 120 radial nodes and four azimuths
for each condition. It predicts thrusts of 8.976738, 7.735144, and 4.863276 N
at J = 0, 0.3, and 0.6.

This zBEMT model does not include induced tangential swirl: its tangential
velocity remains Omega*r. It also uses its own radial grid, quadrature,
regularization, and root-selection policy. It therefore is a comparison of
model behavior, not a matched-equation validation or an explanation of the
entire roughly 10–12% load difference. Its radial results show a similar
stall-region transition.

### Binning does not explain these jumps

Replacing rounded Re by exact uninduced Re at Mach = 0 changes total thrust
by less than 0.002% and individual inflow angles by less than 0.013 degrees.

All uninduced local Mach numbers are below 0.213. They all round to zero, so
there is no Mach-bin boundary crossing along this blade. Using exact Re and
physical uninduced Mach changes total thrust by approximately +0.904%, +0.689%,
and +0.745% at the three conditions, but does not remove the hover stall
transition. The earlier general suspicion of Mach-bin switching is therefore
not the cause for this case.

## Reproduction

Run from the LFProp repository root with its virtual environment. Baseline
dependencies are the repository dependencies plus SciencePlots. pyBEMT is
imported from a checkout and zBEMT from the existing local checkout; neither
external repository was modified.

```bash
git clone https://github.com/kegiljarhus/pyBEMT.git /tmp/lfprop-pybemt-reference
git -C /tmp/lfprop-pybemt-reference checkout c5c7b6bb990f26e7fddafb8dca1199f1b5649bde
# Download/extract the Ubuntu xfoil package into /tmp/lfprop-xfoil.
gcc -shared -fPIC -o /tmp/lfprop_xfoil_fpe.so validation/bemt_crosscheck/xfoil_no_traps.c
export MPLCONFIGDIR=/tmp/lfprop-matplotlib
export OPENBLAS_NUM_THREADS=1
.venv/bin/python validation/bemt_crosscheck/baseline.py
.venv/bin/python validation/bemt_crosscheck/xfoil_polars.py
.venv/bin/python validation/bemt_crosscheck/external_bemt.py --xfoil
.venv/bin/python validation/bemt_crosscheck/polar_sensitivity.py
.venv/bin/python validation/bemt_crosscheck/summarize.py
```

`xfoil_polars.py` accepts `--xfoil` and `--preload`; `external_bemt.py` accepts
`--pybemt` and `--zbemt`. Completed XFOIL jobs and NeuralFoil tables are cached
for this fixed case. Clear the case-specific caches before changing geometry,
polar settings, or the solver implementation.

External versions used:

- pyBEMT commit `c5c7b6bb990f26e7fddafb8dca1199f1b5649bde`.
- zBEMT local checkout HEAD `9cc41b255384a8644eb58c5a9a30f83994ffeae7`;
  SHA-256 of the actual imported source is recorded in `results/provenance.json`
  because a checkout may contain local edits.
- Ubuntu package `xfoil_6.99.dfsg+1-3build1_amd64.deb`.

Sources:

- [XFOIL author documentation and capabilities](https://web.mit.edu/drela/Public/web/xfoil/).
- [pyBEMT source](https://github.com/kegiljarhus/pyBEMT), especially `pybemt/rotor.py`.
- [pyBEMT documented formulation](https://pybemt.readthedocs.io/en/latest/theory.html).
- [zBEMT source](https://github.com/gitzambrano/zbemt), `zbemt/bemt.py`.
