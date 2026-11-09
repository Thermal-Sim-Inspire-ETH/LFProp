# Validation

These notebooks retain the higher-cost BEMT and stress reference comparisons.
They use `LFProp.Propeller`, the models in `LFProp.Analyze`, and the bundled
`Data/10x7E.pkl` geometry. Run them from the repository root after
`uv sync --frozen --extra examples`.

For measured compact/panel F1A runtimes and a full optimization-sample timing
breakdown, see [the profiling report](f1a_panel_profile/README.md) and
[`profile_f1a_panel.py`](profile_f1a_panel.py).
The [CUDA rerun](f1a_panel_profile_gpu/README.md) includes CPU/GPU correctness
checks and synchronized timings with two observer-batch sizes.

`bemt.ipynb` compares integrated APC 10x7E static thrust with experimental
measurements. `bemt_sectional_benchmark.py` complements that experiment with a
deterministic sectional benchmark for inflow angle, angle of attack, lift
coefficient, and drag coefficient. It prescribes an analytical thin-airfoil
lift curve with a parabolic drag polar and
compares the full LFProp BEMT path with an independent scalar momentum-equation
solve at five radial stations:

```powershell
uv run --extra examples python validation/bemt_sectional_benchmark.py
```

The script fails if the maximum angular error exceeds `2e-4` degrees or the
coefficient error exceeds `2e-5`, and writes the comparison to
`Figures/bemt_sectional_benchmark.{csv,png,svg,pdf}`.

## External BEMT and experiment comparison

`bemt_external_comparison.py` compares LFProp with two independently
maintained, open-source implementations and with the UIUC wind-tunnel data for
the APC Thin Electric 10x7 at 4007 RPM:

- [pyBEMT](https://github.com/kegiljarhus/pyBEMT), commit
  `c5c7b6bb990f26e7fddafb8dca1199f1b5649bde`;
- [zBEMT](https://github.com/gitzambrano/zBEMT), commit
  `9cc41b255384a8644eb58c5a9a30f83994ffeae7`;
- [UIUC Propeller Database, Volume 1](https://m-selig.ae.illinois.edu/props/volume-1/propDB-volume-1.html),
  data file `apce_10x7_pg0812_4007.txt`.

Clone and pin the external solvers once:

```powershell
git clone https://github.com/kegiljarhus/pyBEMT tmp/external/pyBEMT
git -C tmp/external/pyBEMT checkout c5c7b6bb990f26e7fddafb8dca1199f1b5649bde
git clone https://github.com/gitzambrano/zBEMT tmp/external/zBEMT
git -C tmp/external/zBEMT checkout 9cc41b255384a8644eb58c5a9a30f83994ffeae7
```

Then run the complete 17-point comparison (or add `--quick` for a ten-point
development run):

```powershell
uv run --extra examples python validation/bemt_external_comparison.py
```

All three solvers receive the same APC geometry and the same radial NeuralFoil
polar tables. The script writes performance data, error metrics, and the
sectional `phi`, angle of attack, `Cl`, and `Cd` comparison at `J=0.394` to
`Figures/bemt_external_*`. Figure labels follow the repository's German plot
convention.

## Multiple UIUC geometries

For the current production BEMT comparison across all locally matched APC
propellers and all available Volume 1 RPM series, including static sweeps,
see [the CT/CQ report](uiuc_latest/README.md). Its cached source measurements,
geometry mappings, per-point results, and per-series error metrics are kept
in `uiuc_latest/`. Reproduce with `bemt_uiuc_latest.py` followed by
`summarize_uiuc_latest.py`.
The [Mach-rounding ablation](uiuc_mach_rounding/README.md) compares the same
points with the historical integer Mach polar bins, using
`bemt_uiuc_mach_rounding.py`.

`bemt_multi_geometry_comparison.py` produces a six-panel `CT`/`CQ` comparison
for the UIUC APC Thin Electric 9x4.5, 10x5, and 10x7 geometries:

```powershell
uv run --extra examples python validation/bemt_multi_geometry_comparison.py
```

UIUC publishes chord and twist for all three blades, but not their section
airfoil coordinates. The two additional reconstructions therefore reuse the
normalized spanwise airfoil family from `Data/10x7E.pkl`. This limitation is
important: the figure is an independent BEMT/planform comparison, not a fully
geometry-exact validation of the 9x4.5 and 10x5 blades.

The exact UIUC inputs are embedded with their source URLs in the output CSV:
[9x4.5 geometry](https://m-selig.ae.illinois.edu/props/volume-1/data/apce_9x4.5_geom.txt)
and [4002 RPM data](https://m-selig.ae.illinois.edu/props/volume-1/data/apce_9x4.5_rd0996_4002.txt),
[10x5 geometry](https://m-selig.ae.illinois.edu/props/volume-1/data/apce_10x5_geom.txt)
and [4005 RPM data](https://m-selig.ae.illinois.edu/props/volume-1/data/apce_10x5_pg0820_4005.txt),
and [10x7 geometry](https://m-selig.ae.illinois.edu/props/volume-1/data/apce_10x7_geom.txt)
and [4007 RPM data](https://m-selig.ae.illinois.edu/props/volume-1/data/apce_10x7_pg0812_4007.txt).

`zbemt_difference_diagnosis.py` performs a controlled wake-swirl ablation and
writes `Figures/zbemt_difference_ablation.*`. Its findings and interpretation
are recorded in `zbemt_difference.md`.

`bemt_solver_machinery_comparison.py` isolates the inflow iteration methods on
the APC 10x7E at low, representative, and high advance ratio. LFProp is run
with tangential induction disabled, matching zBEMT's axial-only local solve;
all methods use shared NeuralFoil section tables. The script compares LFProp's
robust scan/Brent and warm-start Picard paths with zBEMT's Newton, relaxed
fixed-point, Aitken, and bisection methods, and writes timings, loads, iteration
counts, and residuals to `Figures/bemt_solver_machinery.csv`:

```powershell
uv run --extra examples python validation/bemt_solver_machinery_comparison.py
```

`bemt_vectorized_sections_prototype.py` is a no-swirl root-selection diagnostic
for the APC 10x7E case. It independently scans the section residual for all
roots, estimates each root's fixed-point slope, and checks LFProp's
stable-root/radial-continuation selection:

```powershell
uv run --extra examples python validation/bemt_vectorized_sections_prototype.py
```

`bemt_vectorized_root_validation.py` validates the production default with
swirl enabled against LFProp's forced scalar robust solver and scalar Picard
path. It covers 27 operating points across APC 10x7E, 9x4.5, and 10x5 blades,
at 2500, 4007, and 6000 RPM and three advance ratios. The two UIUC planforms
reuse the 10x7E airfoil-family reconstruction. Results and timings are written
to `Figures/bemt_vectorized_root_validation.csv`:

```powershell
uv run --extra examples python validation/bemt_vectorized_root_validation.py
```

## NACA 0012 turbulent-boundary-layer noise

`aeroacoustic_naca0012_validation.py` compares BPM and Amiet with the
zero-incidence, tripped-boundary-layer
NACA 0012 measurements from
[NASA RP-1218](https://ntrs.nasa.gov/citations/19890016302), distributed as the
[UCI Airfoil Self-Noise dataset](https://archive.ics.uci.edu/dataset/291/airfoil+self+noise).
The target is the NASA scaled one-third-octave sound-pressure level, so the
comparison applies exactly the report's
`M^5 delta* L / r_e^2` normalization.

Download and extract the UCI data, then run:

```powershell
Invoke-WebRequest -Uri "https://archive.ics.uci.edu/static/public/291/airfoil+self+noise.zip" -OutFile "tmp/airfoil_self_noise.zip"
Expand-Archive "tmp/airfoil_self_noise.zip" "tmp/airfoil_self_noise" -Force
uv run --extra examples python validation/aeroacoustic_naca0012_validation.py
```

BPM uses only measured dataset inputs at zero incidence. Amiet also requires
wall shear, which is absent from the dataset. The script explicitly uses a
turbulent flat-plate skin-friction correlation. Consequently, its reported
errors assess the complete LFProp closure plus acoustic model;
they are not model-only benchmarks like Fischer et al.'s BANC III comparison,
which used measured/RANS velocity, turbulent-energy, and dissipation profiles.
The generated artifacts are written to `Figures/acoustic_validation/`.

## Farassat Formulation 1A

`f1a_numerical_validation.py` checks temporal convergence and rotational
symmetry of the complete BEMT-to-F1A pipeline using the bundled APC 10x7E
geometry.  Independent equation-level and exact limiting-case checks live in
`tests/test_f1a_validation.py`.

```powershell
uv run python -m unittest tests.test_f1a_validation -v
uv run --extra examples python validation/f1a_numerical_validation.py
uv run --extra examples python validation/f1a_validation_figures.py
```

The methodology, current numerical results, external PSU-WOPWOP comparison
protocol, and recommended experimental datasets are documented in
[`f1a_validation.md`](f1a_validation.md).

## Structural stress

All structural work is collected in [stress/README.md](stress/README.md):
the analytical enriched model, solid FEM reference and mesh refinement,
OpenFOAM cases and explicitly labeled incomplete attempts, and presentation
figures generated by `stress/plot_results.py`.
