# LFProp

LFProp is a single Python package for propeller analysis and design optimization.
A propeller is represented by one `Propeller` object; analysis models live in
`LFProp.Analyze`, and geometry generation and optimization live in
`LFProp.Optimize`.

The repository includes:

- blade-element momentum theory (BEMT) at one or many operating points;
- Farassat 1A tonal noise and BPM and Amiet broadband noise;
- centrifugal and bending-stress evaluation;
- checkpoint-compatible learned-airfoil generation;
- parametric, PCA, NURBS, area-spline, and APC Bézier planforms;
- NSGA-II and SMS-EMOA multi-objective optimization; and
- a compact APC 10x7E reference geometry in `Data/APC Dicts/10x7E.pkl`.

The core package and `GAN-FFD/` need no sibling checkout. GAN–FFD includes its
PropGen compatibility code and APC-trained V9D checkpoint; install with
`uv sync --frozen --extra gan-ffd` and run
`uv run --frozen GAN-FFD/run.py --mode alternating`. The separate generative
`optimization_config.toml` still points to an external airfoil checkpoint.

## APC geometry export

The [APC pipeline tools](validation/apc_pipeline_export/README.txt) run from
LFProp's local `Data/` catalog with `uv sync --frozen --extra pipeline`.
Supply `--hub-heights-json` to the exporter to use measured hub thicknesses
in the first export. The height CSV mapper works directly from the local PE0
catalog; an earlier export is not required. PropKit is not needed for export
or hub regeneration. The historical geometry audit is outside this workflow.
The separate generative optimizer still uses the external PropGen airfoil
checkpoint configured in `optimization_config.toml`.

## Install with uv

LFProp requires Python 3.12 or newer. Install
[uv](https://docs.astral.sh/uv/), clone this repository, and create the exact
locked environment:

```powershell
git clone <repository-url> LFProp
cd LFProp
uv sync --frozen
```

For the notebooks and development tools:

```powershell
uv sync --frozen --extra examples --extra dev
```

The committed `uv.lock` makes the environment reproducible across machines.
PyTorch comes from its standard package index, so the base setup is not tied to
a particular CUDA release. Set a simulation device to `"cpu"`, `"cuda"`, or
use `"auto"` in the optimization configuration.

Run the core regression suite and source checks with:

```sh
uv run --frozen --extra dev pytest
uv run --frozen --extra dev ruff check src tests
```

Root test discovery is scoped to `tests/`. The standalone package under
`standalone/lfprop-lite` has its own environment and test suite; external FEM
validation studies under `validation/` require their documented solver setups.

## Analyze a propeller

The shortest analysis workflow is:

```python
from LFProp import Analyze, Propeller

propeller = Propeller.from_file("Data/APC Dicts/10x7E.pkl")
bemt = Analyze.BEMT(propeller, rpm=7000.0, v_inf=0.0)

print(bemt.performance_for())
print(bemt.solution_for())
```

Steady BEMT solves active radial sections together with a NumPy-vectorized
Picard iteration by default. Sections that do not converge use LFProp's scalar
root selector as a fallback. Set `vectorized_root=False` on `Analyze.BEMT` to
force the scalar solver.

Optional `SectionCorrectionConfig` settings enable Snel/Himmelskamp rotational
lift augmentation, radial-flow drag correction, and Prandtl–Glauert
compressibility. Radial-flow correction has no effect when spanwise velocity
is zero. Do not apply the compressibility correction to polars that already
include Mach-dependent effects.

For example, pass
`correction_config=Analyze.SectionCorrectionConfig(rotational_augmentation=True,
compressibility=True)` to `BEMT`. Pass `radial_velocity` as a scalar or one
spanwise-flow value per blade section when radial-flow drag correction is needed.

Pass custom conditions when constructing the propeller:

```python
from LFProp import Analyze, Propeller

propeller = Propeller.from_file(
    "Data/APC Dicts/10x7E.pkl",
    environment=Analyze.Environment(rho=1.225, a_inf=343.0),
    simulation=Analyze.Simulation(
        revolutions=1,
        timesteps_per_revolution=360,
        device="cpu",
    ),
)
```

The same object can be passed to all analysis models:

```python
bemt = Analyze.BEMT(propeller, rpm=7000.0, v_inf=0.0)
stress = Analyze.BladeStressCalculator(propeller)
bpm = Analyze.BPM(propeller, bemt)
f1a = Analyze.F1A(propeller, bemt)
```

Available public models and helpers include `BEMT`, `SectionCorrectionConfig`,
`BPM`, `F1A`, `Amiet`,
`BladeStressCalculator`, `Kinematics`, `Plotter`, and the observer-array
functions exposed by `LFProp.Analyze`.

The command-line equivalent is:

```powershell
uv run lfprop-analyze "Data/APC Dicts/10x7E.pkl" --rpm 7000 --v-inf 0
```

Add `--output-directory Results` to write integrated and section-level CSV
files. Multiple RPM and freestream values evaluate their Cartesian product.

## Optimize a propeller

Optimization is configured with TOML. The checked-in
`optimization_config.toml` documents the available parametrizations, bounds,
the selectable TBL noise model (`bpm` or `amiet`),
constraints, algorithms, observers, and output settings.

GAN latent coordinates default to `[-3, 3]` for all generative parametrizations
and SDSC generation. Set `[gan].bounds` to override this range. The current
CST GAN was trained with standard-normal latent codes. Dataset generation uses
uniform Latin-hypercube sampling over the configured bounds.

The current configuration also optimizes five thickness-to-chord controls under
`[problem.parametrization_kwargs]`: `thickness_parametrization =
"bounded_bernstein_exponential"`. Their order is root t/c, tip t/c, decay rate,
shape exponent, and shoulder t/c. They follow the existing chord/twist
variables and precede tip radius. At normalized hub-to-tip coordinate `s`,
the target is `tau_root*W^2 + 2*tau_shoulder*W*(1-W) + tau_tip*(1-W)^2`, where
`W=(exp(-k*g)-exp(-k))/(1-exp(-k))` and
`g=((s+0.01)^p-0.01^p)/(1.01^p-0.01^p)`. Positive root, shoulder, and tip ratios,
and `k,p > 0` ensure positive, smooth thickness. The five `_bounds` options
(`thickness_root_bounds`, `thickness_tip_bounds`, `thickness_rate_bounds`,
`thickness_power_bounds`, `thickness_shoulder_bounds`) set the search domain.
The Bernstein weights are nonnegative and sum to one, so the curve stays between
the minimum and maximum of the root, shoulder, and tip controls. Current bounds
therefore guarantee `0.03 <= t/c <= 0.55` everywhere for every LHS combination,
without clipping. The shoulder is a control value, not the attained peak value.

Airfoils are interpolated first, resampled at shared cosine-spaced chordwise
stations, and scaled about the resampled camber line to match target t/c exactly.
This uses 193 vertices for the current 192-vertex GAN output, with a single
leading-edge vertex. The APC inboard hub transition is rebuilt afterward.
Blade metadata stores the thickness law and all five parameters. Removing
`thickness_parametrization` restores the original layout without thickness
variables. Replay older five-parameter vectors with their original family,
`smooth_stretched_exponential`, and `thickness_q_bounds`; its fifth value is a
slope, not a shoulder thickness. Both families retain 28-variable layouts in
the current chord/twist configuration, so the saved family must be preserved.

Optional sweep and rake controls can be enabled on `ProblemOutputs` through
its existing parametrization options (including TOML configuration):

```toml
[problem.parametrization_kwargs.sweep_rake]
family = "quartic_midchord"
sweep_bounds = [-0.15, 0.15]
rake_bounds = [-0.10, 0.10]
```

Omit this table to preserve every existing parametrization's variable layout
and native offsets. When enabled, ten controls follow all native shape and
thickness variables, before the optional tip radius: five sweep controls, then
five rake controls. Bounds are dimensionless fractions of tip radius; each
option accepts one common pair or five individual pairs. The example bounds
are configurable search limits, not fitted APC confidence limits.

For `s=(r-r_hub)/(R-r_hub)` and quartic Bernstein basis functions `B_j(s)`, the
layer sets `sweep=0.5*c*cos(twist)+R*sum(a_j*B_j)` and
`rake=0.5*c*sin(twist)+R*sum(b_j*B_j)`. Thus zero controls place the geometric
mid-chord on the radial axis; they do not restore a native centroid alignment.
The offsets replace native placement after thickness scaling, hub extension,
planform normalization and FFD. Buried hub sections use the root displacement
without polynomial extrapolation. An FFD candidate uses its final tip radius.
Exported metadata records the law, controls and radii for reconstruction and
plot oversampling. This layer belongs to `ProblemOutputs`; standalone native
`generate_bounds` and `generate_blade_dict` retain their original contracts.

With the current settings the 28-variable optimization vector contains eight
GAN latent coordinates, ten chord coordinates (eight shape, one turning point,
one progression root ratio), four twist coordinates, five thickness controls,
and tip radius. Root chord remains fixed at 0.02032 m. RPM is solved to match
reference thrust for each configured advance ratio; it is not a design variable.
SDSC generation also samples the five thickness controls through LHS; its own
chord law retains nine Bernstein offsets and an optimized root chord.

For parallel SDSC evaluation, run from the repository root:

```bash
MPLCONFIGDIR=/tmp/lfprop-mpl .venv/bin/python -u generate_sdsc.py single \
  --count 100000 --seed 0 --workers 48 --threads-per-worker 1
```

`single` samples geometry, RPM and advance ratio in one joint LHS design (v7
records). `grid` samples geometry only and evaluates each blade on an RPM x J
grid, archiving surface pressure as well (v8 records). Each of the independent
CPU blade-evaluation processes uses its own numerical threads and no nested
solver workers. When CUDA is available, NeuralFoil inference and surface stress
recovery run in shared GPU services in the parent process; otherwise they run on
the CPU. Each process loads its evaluator once and writes indexed results to
local staging; the parent publishes verified copies to the configured NAS
destination. Changing the worker count does not change sample indices or
vectors. Completed files are skipped on resume and completed local files survive
transfer failures. A manifest records the sampling settings and hashes of the
configurations, checkpoint and source files, so keep them unchanged to resume.
Use `--limit 10` for a short check without changing the full LHS design.

Set `reference_blade_path` and `reference_rpm` under `[problem]` to evaluate a
reference propeller with the active solver and observer settings before the
optimization begins. Its thrust, aerodynamic efficiency, acoustic intensity,
and maximum stress become the objective and constraint baselines, avoiding
stale hardcoded values when an analysis model changes.

Population evaluation can use `bemt_workers` under `[simulation]` to solve
independent candidates concurrently on the CPU. `acoustic_batch_size` adds a
candidate dimension to the F1A and BPM tensor kernels; together with
`observer_batch_size`, it controls the main acoustic memory/speed tradeoff.
The Amiet broadband model currently falls back to scalar candidate evaluation.

The default objective uses eight Gauss-Legendre observers on one meridian of
the downstream hemisphere, with the azimuth integrated under axial symmetry.
The default aggregate `observer_batch_size` is 16. CPU optimization defaults
to eight PyTorch threads; set `[simulation].torch_threads` to override this
without changing the independent BEMT polar-worker setting. Each candidate's
RPM search reuses airfoil fits and polar tables and releases trial tables
after selecting its operating RPMs.

The config builder also defaults to one BLAS thread per worker, avoiding nested
parallelism between NeuralFoil's matrix products and the BEMT workers. Set
`[simulation].blas_threads` to a positive integer to override it. This setting
applies to the process's loaded NumPy/SciPy BLAS pools before model loading and
reference calibration, including when acoustics run on CUDA; it is independent
of PyTorch's thread setting and overrides BLAS environment defaults.

NeuralFoil inference defaults to `neuralfoil_device = "auto"` under
`[simulation]`: it uses CUDA when available with NeuralFoil 0.3.2 and
AeroSandbox 4.2.9, and otherwise uses the CPU. Set the option to `"cpu"` to
force CPU inference or to `"cuda:0"` (or another CUDA device) to require that
GPU. An explicit CUDA request reports an error if it cannot be used. This
setting is independent of the simulation device used for the GAN and acoustics.
The float32 CUDA backend uses the installed network weights, keeps them on the
GPU, combines the two symmetry passes, and runs fused matrix and activation
operations in PyTorch inference mode. Input preparation, output decoding, and
aerodynamic corrections remain float64 on the CPU. CPU inference remains float64.

Each completed generation atomically updates its `run_NNN.pkl` file. While a
run is in progress, the file contains the current population and has
`status="running"`; an interrupted run is marked `status="interrupted"`.
Successful completion replaces it with the final Pareto result and
`status="complete"`.

The learned airfoil generator needs a compatible checkpoint. Large `*.pth`
files are intentionally not tracked; place the checkpoint at the path specified
by `[gan].checkpoint` (the default is `checkpoint_50000.pth` in the
repository root).

Run an optimization with:

```powershell
uv run lfprop-optimize optimization_config.toml
```

or from Python:

```python
from LFProp import Optimize

problem = Optimize.build_problem_from_config("optimization_config.toml")
results = Optimize.run_optimization_from_config("optimization_config.toml")
```

Each candidate is generated locally, converted to a `Propeller`, and evaluated
by the same analysis models used in the standalone workflow. The default
problem maximizes figure of merit and minimizes A-weighted downward-hemisphere
acoustic intensity subject to thrust and material-strength constraints. When RPM bounds
are configured, LFProp finds the lowest thrust-feasible RPM before evaluating
noise and stress. Choose the search mode under `[problem]`:

```toml
rpm_search_mode = "shared" # One RPM meeting thrust targets at all J (default).
# rpm_search_mode = "per_condition" # A separate thrust-matching RPM per J.
```

Without `rpm_bounds`, both modes use the fixed `rpm`. All conditions use the
same blade geometry. Reference APC conditions remain at `reference_rpm`;
matching thrust at the same J can imply different flight speeds because
`V = J * (rpm / 60) * diameter`. Objectives remain weighted averages of the
per-condition efficiency and noise ratios, so they do not require improvement
at every J individually.

Saved results, generation histories, and reconstructed blade dictionaries include
`condition_rpms` in `advance_ratios` order (one entry for a fixed `v_inf` condition).
The legacy `design_rpm` field reports the maximum of that schedule.

## Geometry contract

`Propeller` accepts a mapping containing:

- `airfoils`: `(n_sections, n_points, 2)` normalized section coordinates;
- `r`, `chord`, `twist`, `sweep`, and `rake` section arrays; and
- `hub_radius`, `tip_radius`, and `n_blades`.

Use `Propeller.from_file(path)` for a pickled mapping. Geometry validation and
normalization are centralized in `LFProp.geometry`, so analysis and
optimization use one representation.

The model assumes a trailing-edge thickness of **2% of local chord** outside
the physical hub, including the APC reference. Geometry normalization opens or
closes each section's TE gap with a linear adjustment from the leading edge,
preserving the TE midpoint. Generated optimizer geometries use the same gap.
BPM's trailing-edge bluntness component uses this same 2% assumption in both
scalar and batched evaluations.

## Repository layout

```text
Data/                         compact reference geometry
examples/
  analysis/                   BEMT, acoustics, stress, and export workflows
  optimization/               sampling and result post-processing
src/LFProp/
  propeller.py                shared Propeller object
  geometry.py                 geometry loading and normalization
  Analyze/                    aerodynamic, acoustic, and structural models
  Optimize/                   generation, objectives, algorithms, and export
validation/                   higher-cost reference comparisons
optimization_config.toml      complete optimizer configuration
pyproject.toml                package and dependency definition
uv.lock                       cross-machine dependency lock
```

Shared concerns are implemented once: geometry lives at package level,
observers and acoustic metrics live under `Analyze`, and optimization bounds
and generation live under `Optimize`. There are no generic `Utils` modules.

## Examples and validation

Start Jupyter from the repository root so relative data paths resolve:

```powershell
uv run --extra examples jupyter lab
```

The `examples/analysis` notebooks cover BEMT, efficiency maps, acoustics,
stress, and VPM loading comparisons. `examples/optimization` contains random
design sampling and result post-processing. `validation` retains the
higher-cost reference comparisons.

For a quick source and packaging check:

```powershell
uv run --extra dev ruff check src examples validation
uv run --extra dev ruff format --check src examples validation
uv build
```

### Structural fidelity

`BladeStressCalculator.compute_full_stress()` is the fast beam calculation.
Centrifugal forces and intrinsic couples are integrated through the polygonal
loft with three-point Gauss quadrature. The bending stress satisfies section
force/moment equilibrium. Aerodynamic strip loads are integrated over midpoint
control volumes, including nonuniform spacing and a genuinely free tip.
These corrections change historical stress values and optimization constraints.
The equivalent-ellipse torsion and affine section-normal-stress assumptions
remain approximations, particularly near abrupt root/profile transitions.

For full 3D stress redistribution, use the optional quadratic solid backend:

```python
result = stress.compute_solid_stress(
    material_density=1700.0,
    bemt=bemt,
    youngs_modulus=21.37e9,
    poisson_ratio=0.35,
    output_directory="validation/my_solid_case",
    mesh_scale=0.7,
)
peak_mpa = result.von_mises_stress.max() / 1e6
```

This requires Docker access and an already installed `dolfinx/dolfinx:stable`
image. It does not install dependencies or pull images. It solves one isotropic
blade clamped at its innermost radial plane, with P2 tetrahedral displacement,
full 3D stresses, and linear small-strain kinematics. The default CAD retains
all radial stations; `profile_stride`, `radial_stride` and `mesh_scale` control
geometry/mesh resolution. `mesh_file` accepts an existing matching XDMF mesh.
A mesh study is still required for local peaks.

Pressure defaults to a NeuralFoil boundary-layer-speed reconstruction at the
same BEMT operating point/configuration. This is frozen pressure, with no
viscous wall shear or aeroelastic re-evaluation. Its integrated loads need not
exactly match BEMT CL/CD/CM strip loads. For a frozen reference, pass both
`pressure` (Pa, shape `[radial station, upper/lower, chordwise point]`) and
`pressure_x` (increasing x/c). Pressure and body-load quadratures and actual
outboard section resultants are retained alongside tensor stresses,
displacements, solver metrics, and an XDMF mesh. Nonzero collective pitch is
currently rejected by the solid backend rather than using inconsistent
structural geometry. Beam and solid results have different spatial sampling;
`SolidBladeStressResult` exposes the solid surface sampling explicitly.

### Cached enriched section model

For a faster alternative to the solid solver that allows section warping,
use the semi-analytical polynomial-section model (the optimization default):

```python
result = stress.compute_enriched_stress(
    1700.0,
    bemt,
    youngs_modulus=21.37e9,
    poisson_ratio=0.35,
    order=4,
    span_subdivisions=4,
)
```

It couples actual-profile deformation modes along the span, replaces the
ellipse by actual-profile elasticity/torsion, and recovers the full 3D stress
tensor. Geometry assembly and the stiffness factorization are cached. By
default, assembly and the banded solve run on CPU and surface stresses are
recovered in float64 on CUDA when available. Set `recovery_device="cpu"` in
the stress/preparation API to force CPU recovery, or `"cuda"`/`"cuda:0"` to
require a CUDA device. The selected device is recorded in
`result.metrics["stress_recovery_device"]`; its operators are cached with the
geometry. Optimization omits unused surface displacement recovery; analysis
calls retain it by default (`recover_displacement=True`). For frozen
pressure input, pass `pressure` and `pressure_x`; otherwise NeuralFoil pressure
is reconstructed at each call. The default two-subdivision setting is faster;
four or more subdivisions improve local spanwise stress equilibrium.
See [the CPU/GPU benchmark](validation/stress/gpu/README.md) for cached and
new-geometry timings. Geometry preparation still dominates new candidates.

On APC 10×7E at 7000 RPM, order 4/four subdivisions gives a sampled 99.10 MPa
peak. Local peak convergence is not certified; the
[analytical refinement study](validation/stress/analytical_refinement/README.md)
reaches 109.11 MPa at order 8/eight subdivisions. Optimization uses this formulation by default
with order 4/two span subdivisions; set `stress_model = "beam"` for the legacy
model. Elastic properties are configured with `youngs_modulus` (Pa) and
`poisson_ratio`. See [the enriched-model study](validation/stress/enriched/README.md)
for refinement, full-field comparisons, assumptions and reproducible timings.

### Evaluate advance ratios as one structural batch

Pass the multi-condition BEMT directly to the structural batch API:

```python
bemt = Analyze.BEMT(propeller, rpm=7000.0, J=[0.0, 0.2, 0.4, 0.6])
calculator = Analyze.BladeStressCalculator(propeller)
results = calculator.compute_enriched_stress_batch(
    1700.0,
    bemt,
    youngs_modulus=21.37e9,
    poisson_ratio=0.35,
    order=4,
    span_subdivisions=4,
)
# Fast beam alternative:
beam_results = calculator.compute_full_stress_batch(1700.0, bemt)
```

Geometry, centrifugal integrals and stress operators are shared; enriched
batches also share one stiffness factorization and use matrix-RHS solves.
Pressure reconstruction is vectorized over operating conditions per section.
Optimization automatically batches its enriched stress evaluations per
candidate, including reference calibration and acoustic fallback paths.
Results retain operating-point order; different candidates remain separate.
See [the consolidated stress study](validation/stress/README.md) for figures,
validation status and reproduction commands.
See [the batch benchmark](validation/stress/batch/README.md) for measured times,
frozen-pressure input shapes and the prepared-model `solve_batch()` interface.

### Deformative optimization with FFD

Run NSGA-II starting from the APC 10x7E geometry with:

```bash
uv run lfprop-optimize optimization_ffd_config.toml
```

This configuration retains the generative optimization's operating conditions,
objectives, thrust-matching RPM search, and APC-relative stress limits. It
replaces GAN airfoils and analytical chord/twist laws with a `10 × 10 × 3`
Bernstein free-form deformation box around `Data/APC Dicts/10x7E.pkl`. Its 810 active
coordinates move individual non-root control points chordwise, radially, and
axially by up to 3 mm. The root control plane is fixed. Blade length follows
the deformed surface; there is no separate tip-radius variable.

Both FFD configurations set `allow_radial_movement = true` under
`[problem.parametrization_kwargs]`. After deformation, piecewise-linear spanwise
surface tracks are intersected with constant-radius planes to rebuild planar
airfoils, chord, twist, sweep, and rake. The new tip is the shortest deformed tip
track, ensuring complete profiles without extrapolating across a warped tip.
The reference station count and normalized hub-to-tip spacing are retained,
with the physical hub radius fixed. Folded or collapsed surface tracks are
rejected. Radial movement defaults to disabled for existing callers; combining
it with `r_tip_bounds` or an explicit `FFDBox.deform(tip_radius=...)` is rejected.
The initial population includes the undeformed APC blade. FFD needs no GAN
checkpoint. `control_points` and `max_displacement` are configurable in the same
table.

For parent-relative steps, run
`uv run lfprop-optimize optimization_ffd_parent_config.toml`, or set
`displacement_mode = "parent"` under `[problem.parametrization_kwargs]`.
The default `"total"` mode bounds control coordinates relative to the original
lattice. Parent mode bounds each child's active control-coordinate
change relative to the first selected parent of its mating, after crossover and
mutation. The initial population is within one step of the original lattice.
Displacements can accumulate over generations; stored coordinates remain total
displacements from the original lattice. The launcher sets finite coordinate
bounds to `n_gen * max_displacement`, the maximum reachable lineage extent.
Direct `FFDBox` users can set `displacement_steps` to their optimization horizon;
they must also use `ParentRelativeMating` to enforce the parent-child step bound.
The bounds apply to FFD control coordinates, rather than surface-point vector
lengths. Surface motion is their Bernstein-weighted blend, including radial
motion that can shorten or lengthen the blade.

Optimization implementation lives in `Optimize/common` (evaluation, optimizer,
plotting, export and datasets), `Optimize/generative` (GAN and analytical geometry),
and `Optimize/deformative` (FFD and reference seeding). Existing imports from
`LFProp.Optimize` and its original modules remain supported. The original
`optimization_config.toml` continues to select generative optimization.

Acoustic optimization assumes rotation-averaged axial symmetry about the global
x-axis. Downstream means `x < 0`, following the assumed wake direction. This
hemisphere is integrated using Gauss–Legendre observers on one meridian over
`-1 < x/r < 0`, with full azimuth integrated analytically. The supplied configs
use 8 observers (`n_downward_hemisphere_observers`) and 36 timesteps per
revolution (`timesteps_per_revolution`), down from 200 surface samples.
For APC 10x7E at 7000 RPM in hover, this combination differs by +0.035 dB
in the combined metric from the 80-observer, 1440-timestep reference. Scalar and batched evaluations, including reference calibration, use
the quadrature weights and retain the existing full-sphere normalization.
Non-axial inflow or azimuth-dependent sources require surface sampling instead;
`fibonacci_downward_hemisphere` provides points on the same `x < 0` hemisphere.
The current F1A A-weighted output retains some azimuth dependence, so meridian
quadrature applies the physical symmetry assumption rather than reproducing
azimuth-dependent solver output exactly.
