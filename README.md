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
- a compact APC 10x7E reference geometry in `Data/10x7E.pkl`.

No FastBEMT, PropGen, or other sibling checkout is required.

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

## Analyze a propeller

The shortest analysis workflow is:

```python
from LFProp import Analyze, Propeller

propeller = Propeller.from_file("Data/10x7E.pkl")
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
    "Data/10x7E.pkl",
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
uv run lfprop-analyze Data/10x7E.pkl --rpm 7000 --v-inf 0
```

Add `--output-directory Results` to write integrated and section-level CSV
files. Multiple RPM and freestream values evaluate their Cartesian product.

## Optimize a propeller

Optimization is configured with TOML. The checked-in
`optimization_config.toml` documents the available parametrizations, bounds,
the selectable TBL noise model (`bpm` or `amiet`),
constraints, algorithms, observers, and output settings.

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
noise and stress.

## Geometry contract

`Propeller` accepts a mapping containing:

- `airfoils`: `(n_sections, n_points, 2)` normalized section coordinates;
- `r`, `chord`, `twist`, `sweep`, and `rake` section arrays; and
- `hub_radius`, `tip_radius`, and `n_blades`.

Use `Propeller.from_file(path)` for a pickled mapping. Geometry validation and
normalization are centralized in `LFProp.geometry`, so analysis and
optimization use one representation.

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
