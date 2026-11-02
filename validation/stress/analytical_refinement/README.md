# Analytical stress refinement and computation time

APC 10×7E, 7000 RPM, fixed saved NeuralFoil pressure, density 1700 kg/m³,
E = 21.37 GPa, nu = 0.35. This study uses the improved enriched solver
from commit `429e5a5`. Source and input hashes are recorded
in `results.json`.

![Analytische Verfeinerung und Rechenzeiten](plots/analytical_refinement.png)

**The sampled peak is not established as mesh-independent.** Order 8
changes from 102.90 to 109.11 MPa
when subdivisions increase from four to eight (+6.04%). At eight
subdivisions, order 6 gives 106.81 MPa.
The highest sampled peaks occur at the neck transition, r/R = 0.22.
Agreement of a particular setting with the saved solid-FEM peak does not
establish convergence. The highest-order displacement changes only from
11.7292 to 11.7307 mm
over the same span refinement; displacement stability does not certify a
local stress maximum.

## Discretization

The original **51 geometry/pressure sections** and
**201 contour points per section** remain unchanged.
Subdivisions refine the structural interpolation of that fixed polygonal
loft. They do not create a new aerodynamic solution or independent, finer
source geometry. Polynomial orders 2, 4 and 6 use subdivisions 1, 2, 4 and 8;
order 8 uses subdivisions 4 and 8. Four radial Gaussian points are used
throughout; this is not a quadrature- or contour-resolution study.

For s subdivisions and polynomial order p:

- Structural span elements: 50s.
- Structural section planes (element endpoints): 50s + 1.
- Quadratic radial nodes (including midpoints): 100s + 1.
- Displacement degrees of freedom: (100s + 1) × 3(p + 1)(p + 2)/2.

The total DOF count includes the clamped inner-section coefficients.
Free DOFs, radial nodes and exact surface sample counts are also in the CSV.
The 51/101/201/401 section planes therefore differ from the
101/201/401/801 quadratic radial nodes. Section count and subdivisions are
linked here, rather than independent refinement parameters.

## Recorded results

| Order | Subdivisions | Section planes | DOFs | Peak [MPa] | Preparation [s] | First call [s] | Repeated call [ms] |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 1 | 51 | 1,818 | 115.89 | 0.233 | 0.317 | 3.13 |
| 2 | 2 | 101 | 3,618 | 117.01 | 0.448 | 0.456 | 6.31 |
| 2 | 4 | 201 | 7,218 | 116.74 | 0.890 | 0.907 | 13.76 |
| 2 | 8 | 401 | 14,418 | 116.76 | 1.796 | 1.827 | 31.81 |
| 4 | 1 | 51 | 4,545 | 88.15 | 0.335 | 0.341 | 5.87 |
| 4 | 2 | 101 | 9,045 | 95.30 | 0.684 | 0.697 | 12.58 |
| 4 | 4 | 201 | 18,045 | 99.10 | 1.400 | 1.427 | 25.62 |
| 4 | 8 | 401 | 36,045 | 101.14 | 2.816 | 2.874 | 58.37 |
| 6 | 1 | 51 | 8,484 | 88.02 | 0.641 | 0.657 | 14.65 |
| 6 | 2 | 101 | 16,884 | 95.75 | 1.306 | 1.332 | 26.60 |
| 6 | 4 | 201 | 33,684 | 101.94 | 2.608 | 2.668 | 51.79 |
| 6 | 8 | 401 | 67,284 | 106.81 | 5.237 | 5.351 | 137.09 |
| 8 | 4 | 201 | 54,135 | 102.90 | 5.052 | 5.182 | 110.87 |
| 8 | 8 | 401 | 108,135 | 109.11 | 10.125 | 10.368 | 243.77 |

Timing values are medians of **3 fresh preparations**
and **11 repeated public API calls** per setting,
with OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1. Preparation includes
geometry assembly, pressure projection, stiffness factorization and
recovery operators. The first-call column includes preparation and one
complete stress evaluation. Repeated calls reuse the preparation but
include public API geometry fingerprinting, load assembly, the solve,
full native stress/displacement recovery and section resultants.
The repeated-call error bars show the 10th–90th percentiles.
Raw timing samples are retained in JSON. Aerodynamic computation and the
extra common-grid comparison recovery are excluded from these timings;
the latter is recorded separately as `common_recovery_s`.

The optimization default is order 4/two subdivisions; the existing surface
comparison uses order 4/four subdivisions. These are the same solver
settings as before, measured here through the public API with the actual
stored pressures. Earlier prepared-model-only timings have a narrower scope.

## Sampling and checks

The peak column and top panels use native boundary samples at each element's
endpoints and midpoint, retaining both unaveraged traces at shared knots.
To separate changes in sampling from changes in the field, every solution
is also recovered at the **same 801 radial planes
and 161,001 physical surface points**. At knots,
this common grid uses the outboard trace (inboard at the tip). Its sampled
peaks and the relative unweighted sample-vector RMS difference from the
order-8/eight-subdivision solution are recorded separately. That solution
is an internal comparison reference, not an exact solution.

![Radiale Spannungsverläufe auf einem gemeinsamen Raster](plots/radial_stress_refinement.png)

`samples/p*_s*.npz` stores the common-grid von Mises fields in MPa and radial
coordinates in m. The profiles above use the maximum over each common
contour. `results.csv` and `results.json` additionally record algebraic
residuals and independent stress/applied-load force and moment differences
at the cut nearest r/R = 0.24212. Small algebraic residuals do not establish
local stress convergence. `peak_converged` remains false.

## Reproduction

From the repository root:

```bash
MPLCONFIGDIR=/tmp/lfprop-mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python validation/stress/analytical_refinement/run_study.py
MPLCONFIGDIR=/tmp/lfprop-mpl .venv/bin/python validation/stress/analytical_refinement/run_study.py --plot-only
```

PNG (300 dpi) and PDF figures are saved in `plots/`, using SciencePlots
with LaTeX disabled, 12 pt text, Set1 colors, German labels and no titles.

*Analytische Verfeinerungsstudie für APC 10×7E bei 7000 min⁻¹ unter
unveränderten Drucklasten: Einfluss der radialen Unterteilung und der
Polynomordnung auf die maximale von-Mises-Spannung sowie Vorbereitungs-
und Berechnungszeiten. Die lokale Spannungsspitze ist noch nicht als
netzunabhängig nachgewiesen.*
