# Problem evaluation performance — 2026-11-04

The main target is `ProblemOutputs` in
`src/LFProp/Optimize/common/problem.py`.

## Follow-up on the latest cached evaluator

The follow-up uses **eight meridian observers**, the same two saved designs,
three advance ratios, 36 time samples, eight PyTorch threads, four polar workers
and one candidate worker. The baseline already includes the production airfoil
and polar caches described below. Three randomized, interleaved repetitions
compare these additional changes:

| Additional change | Median complete evaluation | Polar pools created |
|---|---:|---:|
| Latest cached evaluator before follow-up | 15.002 s | 84 |
| Vectorize fallback root scans | 8.777 s | 84 |
| Skip pools for fully cached polars | 14.890 s | 66 |
| Both changes | **8.690 s** | **66** |

Both changes are now in production. Together they use **42.1% less evaluation
time** (1.726× throughput) than the cached baseline in this workload. All 12
evaluations produce **bitwise-identical objectives, constraints and selected
condition RPMs**. NeuralFoil query counts are unchanged: 1,337 polar queries,
174 boundary-layer queries and 116 Kulfan fits per two-candidate evaluation.
Raw samples and source hashes are in `followup_8_observers.json`.

The main improvement evaluates each fallback scan grid with NumPy arrays,
reusing its cached polar and loss tables. It also filters candidate brackets
in arrays before scalar refinement. The scan grids, signed-flow recovery,
Brent tolerances, residual checks, stability/confidence selection and radial
continuation are retained. Optional coefficient corrections and customized
section methods keep the scalar scan calculation.

The smaller change performs already-cached polar lookups directly instead of
creating another worker pool. It removes 18 of 84 pool creations in this
workload. Its standalone timing benefit is small relative to run-to-run
variation; the root-scan change accounts for most of the measured gain.

A fresh pre-change cProfile run of the first design recorded 633 fallback scans
and 229,146 calls to `_safe_residual`, with 7.30 s in `_scan_inflow_grid` under
profiling. These measurements include profiling overhead and use one polar
worker to keep the call graph readable; they are not throughput timings.
See `profile_followup_before.json`.

The corresponding post-change profile (`profile_followup_after.json`) reduces
`_safe_residual` calls from **229,146 to 633**, while retaining the 633 scan
grids. NeuralFoil aerodynamic calls now occupy about 87% of that single-worker
profile, making inference batching the next major target. Compare profile call
counts rather than before/after wall times, which also vary with machine load.

Regression checks compare signed and near-zero scan residuals and resulting
root lists against scalar physics, exercise correction/custom-method fallbacks,
and require a warm multi-condition solve to succeed without creating polar
workers. The full suite passes: **184 passed, 7 skipped**, plus 19 subtests.
Ruff and whitespace checks pass.

Reproduce the follow-up comparison from the repository root:

```sh
MPLCONFIGDIR=/tmp/lfprop-mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 \
  .venv/bin/python validation/problem_evaluation_performance/benchmark_followup.py \
  --output /tmp/lfprop_followup.json --repeats 3
```

## Production implementation

The measured changes are now enabled in the production evaluator:

- Eight meridian observers by default, including when the observer setting is
  omitted from a config or direct `ProblemOutputs` construction. All root
  optimization templates and `sdsc_resume_config.toml` request eight observers.
- Aggregate observer batches of 16 and eight CPU PyTorch threads by default.
  `[simulation].torch_threads` accepts a positive integer override and is
  applied before GAN loading and reference calibration.
- Each RPM search owns a `BEMTAerodynamicCache`, reusing normalized Kulfan fits
  and the existing binned polars across trial RPMs and final operating points.
  Airfoil edits invalidate the cache; different NeuralFoil settings use separate
  tables. Trial tables are released even if a search raises an exception.
- Dataset archives omit the new caches, as they already omit section working
  state. Benchmarks now default to the eight-observer setup.

`production_8_observers.json` compares the actual production cache with a
control that temporarily disables both caches, using eight observers, 36 time
samples, eight PyTorch threads and aggregate observer batches of 16. Three
interleaved repeats give **22.37 s → 15.76 s** for the same two designs:
**29.5% less evaluation time**. All objectives, constraints and condition RPMs
are bitwise identical between the control and production evaluations.

A final control/production pair after the latest root-solver edits is recorded
in `production_latest_solver_8_observers.json`: **25.76 s → 18.15 s**, again
with exactly equal outputs and selected RPMs. It is a single timing pair,
supporting the three-repeat result rather than replacing it.

Tests cover transformed-airfoil normalization and all NeuralFoil output fields,
polar reuse across adjacent RPMs, changed transition settings, geometry
invalidation, releasing cached tables and omitted/overridden runtime settings.
The full root regression suite passes: **173 passed, 7 skipped**, with 19
passing subtests. Ruff and whitespace checks pass.

The measurements below retain the original investigation, before these defaults
were applied. The cache-control benchmark uses temporary patches only inside
its Python process; `combined` now runs the production implementation directly.

## Workload and bottleneck

The original complete evaluator benchmark used `optimization_config.toml`:
30 generated sections, three advance ratios (0, 0.3, 0.6), a shared RPM search
from 3,000 to 15,000 RPM with a 10 RPM tolerance, eight hemisphere observers,
36 time samples, enriched stress, four polar workers and acoustic batches of
two. The two inputs in `designs.json` come from a saved optimization population;
both completed all evaluation stages successfully with that solver snapshot.
The selected RPMs are 5,472.65625 and 10,587.890625.

Measurements use the local AMD EPYC 9825 CPU. CUDA is unavailable. BLAS and
PyTorch each use one thread for this experiment, allowing the four existing
polar workers to supply parallelism. Reference calibration, plotting and
optimizer checkpoint I/O are excluded. Each repeated evaluation constructs
fresh propellers, so candidate caches start empty. Four variants run in
randomized, interleaved order over three repetitions.

For the baseline, median RPM-search time is **19.47 s** out of **21.49 s** for
the whole two-candidate evaluation, approximately 91%. Geometry generation
takes about 0.02 s. The independently measured median stress and acoustic
times are 1.80 s and 0.19 s. Individual stage medians need not sum to the median
total. The raw acoustic-stage timer includes stress, which is subtracted when
reporting acoustics separately.

## Tested changes

| Temporary prototype | Median RPM search | Median complete evaluation | Polar queries | Kulfan fits |
|---|---:|---:|---:|---:|
| Baseline | 19.47 s | 21.49 s | 2,348 | 2,580 |
| Share polar tables across RPM trials | 17.03 s | 21.79 s | 1,337 | 1,569 |
| Prepare each section airfoil once | 18.26 s | 23.11 s | 2,348 | 116 |
| Both caches | **14.53 s** | **18.30 s** | **1,337** | **116** |

The combined prototype reduces the median RPM stage by **25.4%** and complete
evaluation time by **14.8%** (1.174× throughput). All 12 evaluations return
**exactly identical objectives, constraints and selected condition RPMs**:
maximum absolute output difference is zero. No model, polar grid, rounding
rule, search tolerance or discretization was changed.

The repeated baseline totals range from 20.31 to 31.12 s; stress and acoustic
timings also vary. The individual caches improve the RPM stage but do not
establish a complete-evaluation speedup in these samples. The deterministic
query reductions and the combined result are stronger evidence than any one
timing. Raw samples and stage times are in `results_8_observers.json`.

Implementation targets:

1. **Candidate-scoped polar reuse.** `SectionForces._coefficient_table` already
   rounds Reynolds number to the nearest 1,000 and Mach number to two decimals.
   In the baseline, its cache belonged to a short-lived section solver. Every
   trial RPM created another BEMT and another cache. Share these existing tables
   within one candidate, keyed by radial section, NeuralFoil configuration and
   the existing table key. This removes 43.1% of polar queries here. Keep the
   cache scoped to the candidate/search to bound memory and avoid stale geometry.
2. **Reuse the normalized Kulfan fit.** AeroSandbox's
   `Airfoil.get_aero_from_neuralfoil` normalizes and fits the same coordinates
   on every query. Reuse the fitted airfoil across a candidate's RPM trials.
   Preserve the original angle, Reynolds and pitching-moment transformations;
   simply substituting a Kulfan airfoil would omit these corrections. The
   prototype reduces fits by 95.5%.

## CPU acoustic settings

`benchmark_acoustics.py` separately measures F1A plus BPM for two reference
propellers at 6,500/7,000 RPM, J = 0.3 and 36 time samples. This isolates
acoustic kernels; its speedups are not whole-evaluator speedups.

The unconfigured PyTorch thread count on this host is 144. With eight observers
and aggregate observer batch size 1,000, the medians after a warm-up are:

| PyTorch threads | F1A + BPM |
|---|---:|
| 1 | 0.1585 s |
| 8 | **0.0729 s** |
| 144 | 0.2997 s |

Eight threads are 4.11× faster than the inherited 144-thread setting for this
small workload. Outputs are bitwise identical in this comparison. The raw
samples in `acoustic_tuning_8_observers.json` show substantial variation for
144 threads, including a 1.39 s measured call after warm-up.

An initial, single-sample sweep with **200 observers** is saved in
`acoustic_tuning_200_observers.json`. It shows that thread count and observer
chunk should be tuned together: at 144 threads, aggregate chunk 16 takes
8.879 s versus 2.112 s for chunk 1,000.

A confirmation with eight threads, one warm-up and three measured repetitions
gives:

| Aggregate observer batch size | Median F1A + BPM, 200 observers |
|---|---:|
| 16 | **1.069 s** |
| 1,000 | 2.503 s |

This is **2.34×** faster with the smaller chunk. Raw samples are in
`acoustic_chunk_confirmation_200_observers.json`. Smaller chunks also bound
intermediate tensor memory. They evaluate every observer and do not reduce
angular resolution. The largest level difference in these experiments is
7.63e-6 dB; physical-pressure comparisons pass the existing batch-acoustic
tolerances.

The launcher now exposes the CPU PyTorch thread setting, independently of the
four polar workers. Retune it together with `observer_batch_size` if the workload
or hardware changes.

## Further opportunities requiring a prototype

- **Batch missing polars across advance ratios.** A section can query the
  missing Re/Mach combinations for multiple J values together. This may reduce
  repeated NeuralFoil-call overhead after the scan acceleration. Each query
  must retain its own operating inputs and model/transition settings; this
  would batch evaluations rather than merge different operating points.
- **Use a safeguarded RPM interpolation step.** The first candidate performs
  13 load-only thrust evaluations before three final full BEMTs. A quadratic
  thrust/RPM estimate or bracketed interpolation may reduce those evaluations.
  Retain a known feasible upper bracket and the existing RPM tolerance.
  Selected RPMs could move within that tolerance, so this needs separate
  numerical validation and cannot promise bitwise-identical results.

Candidate-level worker counts and batching NeuralFoil across sections remain
possible experiments; neither has a measured speedup in this study.

## Reproduction

Run from the repository root in the installed LFProp environment. The GAN
checkpoint referenced by the optimization config must be present.

```sh
MPLCONFIGDIR=/tmp/lfprop-mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python validation/problem_evaluation_performance/benchmark.py \
  --designs validation/problem_evaluation_performance/designs.json \
  --output /tmp/lfprop_problem_performance.json --repeats 3 --torch-threads 1

MPLCONFIGDIR=/tmp/lfprop-mpl OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python validation/problem_evaluation_performance/benchmark_acoustics.py \
  --observers 8 --threads 1 8 144 --observer-batch-sizes 1000 \
  --output /tmp/lfprop_acoustic_threads.json --repeats 3

MPLCONFIGDIR=/tmp/lfprop-mpl OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python validation/problem_evaluation_performance/benchmark_acoustics.py \
  --observers 200 --threads 8 --observer-batch-sizes 16 1000 \
  --output /tmp/lfprop_acoustic_chunks.json --repeats 3
```

The main benchmark checks every variant against the first complete result
at rtol/atol 1e-12 and requires exactly equal selected RPMs. Acoustic tuning
checks linear RMS pressure relative to the loudest observer, matching the
existing tolerance for float32 tonal cancellation. Ruff checks and formatting
pass for both benchmark scripts.

## Reconciliation with tip-root corrections

The merged implementation retains signed reverse-flow momentum, periodic angles
without perturbing canonical input bits, two-decimal Mach bins, near-zero and
opposite-sign root recovery, and NaNs for failed sections. Scalar, radial-vector,
and residual-grid calculations now share `_bemt_physics.induction_state`.
Fallback and scanned roots share physical validation, and scalar-mode failures
also continue through the blade. See [solver notes](../../docs/tip_inflow_roots.md).

The complete suite passed 188 tests and 19 subtests (7 skipped). The four
historical tip examples passed all 720 section cases at six conditions each;
section arrays are bitwise equal to the corrected solver before reconciliation
and to repeated solves using warm caches. This does not claim equality to the
original faulty historical solver. Results are recorded in
`reconciled_tip_regression.json`.

`reconciled_8_observers.json` records a fresh single-pair end-to-end check using
the two saved candidates: 15.416 s for the cached scalar-scan control and
11.563 s for production (25.0% less elapsed time). Objectives, constraints and
selected RPMs are bitwise identical both to this control and to the saved
pre-reconciliation production results. This is a smoke benchmark with one pair;
the earlier three-repeat study remains the better estimate of the scan
optimization's speedup. Both versions use eight observers and retain the tip
corrections and aerodynamic caches.

## Production profile before polar batching

`profile_latest.py` profiles the current evaluator without disabling its caches
or root optimizations. Setup/reference calibration is measured separately.
Three full evaluations use the two saved designs, eight observers, three advance
ratios, eight Torch threads, one BLAS thread, four polar workers, and one BEMT
candidate worker. All repeated outputs and RPM schedules are bitwise identical
within each configuration.

| Configuration | Time samples/revolution | Median, two candidates | Observed range |
|---|---:|---:|---:|
| `optimization_config.toml` | 36 | 11.101 s | 10.730–14.552 s |
| `sdsc_resume_config.toml` | 72 | 9.769 s | 9.301–10.462 s |

These were separate runs under variable load; the lower 72-step median is not
evidence that increasing the time resolution makes evaluation faster. The
72-step median run spent 8.361 s in BEMT/RPM selection, 1.157 s in stress,
0.230 s in acoustics excluding nested stress calculations, and 0.015 s in
geometry generation. Stage medians from different runs must not be added;
`representative_median_run` gives the stages of the actual median-duration run.
Serialization, NAS transfers, and the dataset evaluator's archival snapshots
are outside these measurements.

A detailed single-candidate cProfile run uses one polar/BEMT worker so worker
thread calls are not missing from the call graph. It includes profiling overhead
and uses the scalar acoustic path, so it is not a throughput measurement.
NeuralFoil query stacks consume 85–86% of this profile. Root scans consume
about 2.1%, and stress 6.4–7.0%. There are 633 fallback scans, 790 NeuralFoil
queries, and 1,638 neural-network evaluations for the first candidate. The full
two-candidate throughput samples each use 1,337 polar queries, 174 boundary-layer
queries, and 116 Kulfan fits. NeuralFoil inference batching is the main remaining
performance target; further scan optimization has limited potential.

The single-candidate/scalar acoustic output agrees with the population result
within float32 acoustic tolerance (rtol 1e-6, atol 1e-8); the maximum observed
absolute difference is stored in each report. Detailed JSON reports and raw
cProfile files are `profile_latest_8_observers.{json,prof}` and
`profile_latest_sdsc_72.{json,prof}`. Both reports include hashes of all current
LFProp Python sources and the exact config text.

```bash
MPLCONFIGDIR=/tmp/lfprop-mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 \
  .venv/bin/python validation/problem_evaluation_performance/profile_latest.py \
  --config sdsc_resume_config.toml \
  --output /tmp/profile_latest_sdsc.json
```

## NeuralFoil polar batching

The current BEMT preloads missing polars for all advance-ratio conditions at a
single RPM. It groups at most three polars from the same prepared airfoil into
one NeuralFoil query. This keeps every Reynolds/Mach cache key, 121-point alpha
grid, NeuralFoil model and transition settings, normalization/moment corrections,
and scalar root validation. Exact converged boundary-layer queries are unchanged.
Already cached keys are skipped; customized/scalar solver paths retain their
existing lookup behavior. No dependency source or neural-network weights change.

The network still evaluates the same aerodynamic cases. Batching reduces call
overhead and improves matrix multiplication efficiency. In a local query probe,
three-polars-per-call was about 19% faster; six-polars-per-call did not reliably
help, so batches are capped at three. Batched CL/CD/CM/confidence predictions
agree with separate queries within numerical roundoff. Table arrays own their
storage independently.

`benchmark_neuralfoil_batch.py` compares production with only this preloading
step disabled, using interleaved paired runs of the same two saved candidates.
The 36-step, eight-observer configuration improved from a median 12.984 s to
10.976 s across three repeats (15.5% less elapsed time). Median BEMT/RPM-search
time fell from 10.437 s to 8.193 s (21.5%). Polar query calls fell from 1,337 to
529; boundary-layer queries remain 174 and Kulfan fits remain 116. The objectives,
constraints and condition RPMs are exactly identical across all six runs.
These elapsed times exclude setup/reference calibration, serialization and NAS
transfer. Raw samples and source hashes are in `neuralfoil_batch_8_observers.json`.

Validation: 194 tests and 19 subtests passed, with 7 skipped. Additional tests
compare individual and batched polar predictions/configurations, cache-bin
boundaries and duplicate/hit handling, array ownership, and full multi-condition
BEMT section and integrated outputs. Float64 batch evaluation can introduce
roundoff even though the benchmark objectives are identical.

```bash
MPLCONFIGDIR=/tmp/lfprop-mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 \
  .venv/bin/python validation/problem_evaluation_performance/benchmark_neuralfoil_batch.py \
  --config sdsc_resume_config.toml \
  --output /tmp/neuralfoil_batch_sdsc.json --repeats 3
```

The same three-repeat paired benchmark with the 72-step SDSC configuration
improved from 8.838 s to 7.985 s per two candidates (9.7% less elapsed time).
Its six objective/constraint vectors and RPM schedules are also exactly
identical, with the same query counts. See `neuralfoil_batch_sdsc_72.json`.
The 36- and 72-step timing groups were run separately under different load;
compare each group with its own paired baseline.

The four historical tip examples (350, 458, 1025, 7825) were rerun at both RPM
endpoints and all three advance ratios: all 720 section cases converge. Their
section tables are bitwise identical to the pre-batching corrected solver and
between cold/warm cache runs. Details are in
`neuralfoil_batch_tip_regression.json`.

## Boundary-layer batching and safeguarded RPM interpolation

The current solver evaluates each operating point's converged boundary-layer
states in one batch across section geometries. Each case retains its own CST
coefficients, normalization rotation/scale, quarter-chord reference correction,
maximum thickness, alpha, Reynolds number, Mach number and model configuration.
The public AeroSandbox Kulfan evaluator still supplies the aerodynamic and
compressibility corrections. Only solved, finite section states are batched;
scalar queries remain available when batching cannot be used. Failed sections
keep their NaNs and other sections continue.

Both shared and per-condition thrust searches interpolate in RPM squared, where
thrust is approximately linear at fixed advance ratio. They retain an
infeasible/feasible endpoint pair, probe close to endpoints when needed, and
bisect every fourth refinement to prevent interpolation stagnation. Stopping
still uses the configured RPM-bracket tolerance and iteration limit, rather
than a small thrust residual. Selection returns the feasible endpoint. Lower
bound and infeasible-upper-bound behavior is retained.

Three interleaved paired repeats on the two saved designs, using eight observers,
72 time steps, three advance ratios, eight Torch threads, four polar workers
and one BLAS thread, gave:

| Change relative to the polar-batched baseline | Median, two candidates | Reduction |
|---|---:|---:|
| Baseline | 10.833 s | — |
| Boundary-layer batches only | 9.441 s | 12.8% |
| RPM interpolation only | 8.623 s | 20.4% |
| Both | 6.499 s | 40.0% |

The combined case reduces load-only BEMT calls from 26 to 12, polar queries
from 529 to 289, and replaces 174 scalar boundary-layer queries with six batches
containing the same 174 section states. Full BEMT cases remain six, and Kulfan
fits remain 116. Setup/reference calibration, serialization and NAS transfer
are outside the timings. Stage times and every raw sample are stored in
`boundary_batch_rpm_sdsc_72.json`, together with source hashes.

Boundary batching alone leaves benchmark outputs and RPMs unchanged. The new
search selects RPMs 5.52 and 6.61 RPM above the old bisection endpoints for these
two designs. Both satisfy all thrust targets and differ by less than the existing
10-RPM tolerance. This intentionally changes the operating-point predictions:
efficiency objectives change by up to 0.0055%, and the magnitude of the acoustic
intensity objective by about 0.64%. The aerodynamic model and tolerance have not
been relaxed. These are results from two geometries, not a guarantee of the same
speedup or objective differences across all SDSC blades.

Regression tests compare every raw NeuralFoil output for translated, rotated and
scaled geometries at different Mach/Re/transition settings, full BEMT outputs
with scalar versus batched boundary layers, and failed-section NaN preservation.
RPM tests cover quadratic and linear thrust, discontinuous/flat margins,
nonfinite intermediate evaluations, shared/per-condition schedules, endpoint
cases and feasibility/RPM-bracket accuracy.

```bash
MPLCONFIGDIR=/tmp/lfprop-mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 \
  .venv/bin/python validation/problem_evaluation_performance/benchmark_bl_rpm.py \
  --output /tmp/boundary_batch_rpm_sdsc.json --repeats 3
```

The complete suite passes 202 tests and 19 subtests (7 skipped). An archive-level
rerun of historical blade 7825 also completes all three condition metrics, six
acoustic snapshots and three full stress results, with finite objectives and
constraints and no unconverged sections. It remains infeasible at the upper
RPM bound, and those physical constraint violations are retained rather than
suppressing downstream results. See `boundary_batch_archive_smoke.json`. No NAS
results or existing dataset records were overwritten during validation.

## Structural-pressure, stress-assembly and Mach-independent prediction reuse

The latest implementation adds three independent forms of reuse:

- **Structural pressure:** full BEMTs retain only the raw surface-velocity and
  confidence outputs needed by structural pressure. Retrieval requires the exact
  operating point, section alpha/Re/Mach, NeuralFoil configuration, and unchanged
  airfoil geometry. Pressure recovery queries only missing entries, retaining
  compatibility with load-only, older and externally supplied BEMTs. These are
  the complete pressure-station velocities, not the near-trailing-edge summary.
  The internal cache is excluded from dataset snapshots.
- **Stress preparation:** geometry-independent Gauss rules are cached and made
  immutable. The stiffness contraction plan is selected once per assembly.
  Stiffness row/column scaling acts directly on CSC data, avoiding two sparse
  matrix products. Polynomial order, radial subdivisions/quadrature, section
  coupling, boundary conditions, factorization, and surface sampling are unchanged.
- **Mach-independent inference:** exact alpha/Re/model/transition inputs key a
  bounded cache of raw NeuralFoil polars. Every Mach query still applies the same
  post-stall, compressibility, wave-drag and moment corrections. Corrected polar
  tables still use two-decimal Mach bins. The correction adapter is derived from
  AeroSandbox 4.2.9 under its MIT license, with complete-output regression tests;
  other versions and unsupported options use the public dependency evaluator.
  The cache retains at most eight 121-point polar equivalents per section,
  accounting for backing batches, and is cleared with the RPM-search tables.
  It owns one copy per inference batch rather than copying every polar separately.

On the two saved designs, pressure reuse halves Kulfan fits (116 to 58) and
removes 58 duplicate structural-pressure network calls. All changes together
reduce actual NeuralFoil calls from 353 to 290 and network cases from 91,219 to
89,351. Most saved calls are small pressure batches; Mach reuse itself removes
about 1.9% of network cases in this workload, so its standalone benefit is modest.

Final end-to-end validation uses three adjacent, alternating-order pairs with
72 time steps, eight observers, three advance ratios, eight Torch threads,
four polar workers and one BLAS thread. Total elapsed time over the three pairs
falls from **16.644 s to 15.425 s (7.3% less)**. Median two-candidate times are
5.333 s and 5.261 s. Individual paired reductions vary from 1.4% to 14.2%; this
is a small workload under variable host load, not evidence of a universal speedup.
All selected RPMs are exactly unchanged, and the maximum absolute difference
in an objective/constraint entry is 6.7e-11. Setup/calibration, archival
serialization and NAS transfer are excluded. Results and final source hashes:
`pressure_stress_mach_sdsc_72.json`.

`pressure_stress_mach_component_study.json` contains the preceding per-feature
study, before direct CSC scaling. Its timings are noisy and are retained as
exploratory measurements, not as the final production speedup. The baseline
assembly source is preserved in `stress_assembly_before_reuse.json` so the
comparison can be reproduced without historical checkouts.

Detailed stress profiling on the first saved design at all three conditions
records 0.820 s for the pressure/assembly control and 0.523 s with reuse. The
assembly portion falls from 0.634 s to 0.479 s; pressure preparation falls from
0.158 s to 0.018 s. These values include profiling overhead. Full array checks
cover all three surface stress tensors, von Mises fields, internal generalized
displacements, coordinates, and applied/recovered section forces and moments.
The largest discrepancy relative to its field peak is below 4e-10. Surface
output has not been downsampled and surface displacement remains disabled by
configuration. See `stress_reuse_field_validation.json` and
`stress_reuse_{control,reused}.prof`.

The complete suite passes **210 tests and 19 subtests**, with 7 skipped.
Tests cover every raw output across subsonic/near-sonic/supersonic Mach values,
geometry transformations, cache mutation isolation, model/Re/transition
separation, bounded memory and clearing, dependency-version fallback, partial
pressure-cache misses, changed geometry/state/configuration invalidation and
snapshot exclusion. An archive-level blade-7825 rerun completes all three
condition metrics, six acoustic snapshots and three full stress results while
retaining its infeasibility constraints. Its serialized record remains
10,796,515 bytes. See `pressure_stress_mach_archive_smoke.json`.

```bash
MPLCONFIGDIR=/tmp/lfprop-mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 \
  .venv/bin/python validation/problem_evaluation_performance/benchmark_pressure_stress_mach.py \
  --modes baseline combined --repeats 3 \
  --output /tmp/pressure_stress_mach.json

MPLCONFIGDIR=/tmp/lfprop-mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 \
  .venv/bin/python validation/problem_evaluation_performance/validate_pressure_stress_reuse.py
```

## Explicit GPU factorization and linear solve

`EnrichedBladeModel`, `prepare_enriched_model`, and enriched stress wrappers now
accept `solve_device="cpu"` (default; also selected by `"auto"`) or
`solve_device="cuda[:index]"`. Recovery remains a separate `recovery_device`
option, with its existing automatic GPU selection. Solve and recovery devices
are both part of model-cache identity. Results record `stress_solve_device`.

The explicit CUDA backend transfers the scaled stiffness matrix to float64
CUDA storage, computes a reusable dense Cholesky factor, and uses pivoted CUDA
LU if Cholesky fails. Each solve transfers the RHS and solution. Existing
residual checks remain in force. CPU assembly, pressure loading and cut
resultants are unchanged. No float32 approximation or new package dependency
is introduced. CUDA operations share the existing lock with graph-based
surface recovery. Dense storage has quadratic memory cost, so this backend is
explicit rather than an automatic choice for large meshes.

The native PyTorch sparse CUDA solve was checked on the host and is unavailable
in this build: it requires CUDA cuDSS support. CuPy is not installed. The
comparison therefore tests the available dense CUDA backend against the
existing CPU banded solver, not a specialized sparse/banded GPU implementation.

Host GPU: NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02;
PyTorch 2.14.0+cu130. The sandbox hides device access, so all GPU measurements
were run outside it. Other jobs were active: reported GPU utilization was 88%
before and 98% after the benchmark. These are measurements under that load,
not an idle-GPU comparison; no other jobs were stopped.

Two actual saved blade designs, three conditions per design, 5,760 free DOFs,
three alternating CPU/GPU repetitions per design, and five warm repetitions:

| Structural operation | CPU banded solve + GPU recovery | CUDA dense solve + GPU recovery |
|---|---:|---:|
| First complete call, fresh assembly/factorization | 0.489 s | 0.686 s |
| Warm complete call, prepared model reused | 0.0161 s | 0.0239 s |
| Linear solve alone, including RHS/result transfers | 0.00100 s | 0.01116 s |
| Maximum additional CUDA allocation during cold call | 56.6 MiB | 858.0 MiB |

Both variants use the same frozen pressure inputs, material/resolution and
float64 GPU surface recovery. CUDA is synchronized around each timing. Setup
and warmup are recorded separately. The explicit GPU solve is slower in this
workload; CPU solving remains the default. GPU recovery still runs automatically
when CUDA is available.

Every full stress/resultant/generalized-displacement array was checked across
all 18 condition comparisons. Maximum differences relative to field peak are
1.31e-9 for stress tensors, 1.22e-9 for von Mises stress, and 2.67e-9 overall.
Maximum physical solve residuals are 1.09e-10 (CPU) and 1.49e-10 (GPU).
Results, GPU load snapshots, source hashes, per-run timings and field errors:
`gpu_stress_solve_rtx4500.json`.

Validation: the sandbox suite passed 211 tests and 19 subtests (10 skipped,
including CUDA tests); the four dedicated backend tests passed on the host
GPU, including vector/multiple-RHS agreement and the LU fallback.

Explicit use from Python:

```python
results = calculator.compute_enriched_stress_batch(
    material_density, bemts, youngs_modulus, poisson_ratio,
    solve_device="cuda:0", recovery_device="cuda:0",
    recover_displacement=False,
)
```

Reproduce from an ordinary terminal with GPU access:

```bash
MPLCONFIGDIR=/tmp/lfprop-mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 \
  .venv/bin/python validation/problem_evaluation_performance/benchmark_gpu_stress_solve.py \
  --output /tmp/gpu_stress_solve.json --repeats 3 --warm-repeats 5
```

## BLAS thread defaults for normal evaluations — 2026-11-05

The earlier performance studies explicitly limited BLAS to one thread. The
normal config builder still inherited the environment's NumPy/SciPy limits:
64 threads per BLAS pool on this host. With four polar workers, independent
NeuralFoil queries could compete for hundreds of threads. Larger inference
batches did not show a reliable improvement in a fresh query probe.

The config builder now defaults `[simulation].blas_threads` to **one** and
applies it once before GAN loading and reference calibration. A positive
integer overrides it. BLAS settings apply to the loaded pools across the
process, independently of the PyTorch pool; they also apply when the GAN and
acoustics use CUDA, because BEMT still uses CPU BLAS. Configuring the pools
before starting workers avoids changing process-wide limits inside each
worker. The four root optimization/resume templates explicitly request one
BLAS thread. Direct construction of a BEMT or `ProblemOutputs` retains the
caller's threading settings.

`benchmark_blas_threads.py` compares the inherited 64-thread limit with the
new one-thread limit around complete evaluations, retaining every other
production optimization. Three adjacent, alternating-order pairs use the
same two saved designs, 72 time samples, eight observers, three advance ratios,
eight PyTorch threads, four polar workers, and one candidate worker:

| BLAS threads per worker | Median, two candidates | Range | Sum of three evaluations |
|---|---:|---:|---:|
| 64, inherited before the change | 11.036 s | 7.958–12.415 s | 31.409 s |
| 1, new default | **9.615 s** | 8.894–9.716 s | **28.225 s** |

Median evaluation time falls by **12.9%** (1.148× throughput); total measured
time falls by **10.1%**. This shared host had a one-minute load average of about
205 at the start, and the third pair favoured 64 threads. These samples support
a bounded default for this workload, not a universal speedup for every BLAS
implementation, worker count or machine. Retune the explicit setting for
different hardware. Setup/reference calibration, serialization and NAS transfer
are excluded from these timings.

All six evaluations have **bitwise-identical objectives, constraints and
condition RPMs**. Polar query calls remain 289 and Kulfan fits remain 58 per
two-candidate evaluation. The model, section/polar grids, physical equations,
RPM tolerance and acoustic/stress resolutions are unchanged. Raw timings,
stage measurements, exact config, thread-pool metadata, output differences
and production-source hashes are in `blas_threads_sdsc_72.json`.

Validation: **220 tests and 19 subtests passed**, with 10 skipped. New tests
check omitted/overridden limits, application before GAN loading and reference
calibration, CPU BLAS configuration with CUDA selected, persistence after
construction, and rejection of invalid settings before any pool changes or
model loading. Ruff, formatting and whitespace checks pass for the changes.

```bash
MPLCONFIGDIR=/tmp/lfprop-mpl \
  .venv/bin/python validation/problem_evaluation_performance/benchmark_blas_threads.py \
  --threads 64 1 --repeats 3 --output /tmp/blas_threads_sdsc_72.json
```

Without `--threads`, the script compares the inherited maximum BLAS limit
with one thread. It applies limits only between whole evaluations, constructs
fresh candidate caches each time and checks every objective/constraint and
RPM schedule against the first result.

## GPU NeuralFoil, final-root reuse and stress assembly — 2026-11-05

Three changes were tested independently and together:

- **CUDA NeuralFoil:** `[simulation].neuralfoil_device = "cuda:0"`
  selected float64 PyTorch inference with the installed NeuralFoil weights at
  the time of this study. CPU was then the default; the current default is `"auto"`,
  which selects supported CUDA and falls back to CPU. Explicit CUDA requires
  NeuralFoil 0.3.2 and AeroSandbox 4.2.9; unsupported versions or unavailable
  CUDA fail explicitly. Reference
  calibration and candidate searches both use the configured device.
  Normalization, raw-output decoding and aerodynamic corrections remain on CPU.
  GPU weights are cached per model/device; original and reflected network cases
  share a dispatch, with `torch.inference_mode()`, `torch.addmm` and fused SiLU.
  GPU inference and stress graph capture share a lock to avoid overlapping
  graph capture and bound concurrent allocation.
- **Final BEMT roots:** retain the converged inflow roots from the feasible
  load-only RPM trial. Final scalar operating points reuse these exact angles
  when geometry, physical settings, device and the RPM/freestream pair match.
  They still calculate the final boundary layer and section loads. Changed
  geometry or operating inputs, scalar root mode and custom paths without
  vectorized roots use a fresh solve. The private working state is omitted from
  dataset snapshots.
- **Stress preparation:** cache immutable polynomial bases, reuse endpoint
  section moments during assembly and torsion calculation, express the
  stiffness contraction as two dense matrix multiplications, and combine the
  three pressure interpolation products into one sparse multiplication.
  Surface sampling, quadrature, polynomial order, material model and solve
  tolerances are unchanged. Per-assembly caches are discarded after setup.

### Complete-evaluator comparison

Three randomized, interleaved repetitions evaluate two saved designs using
`sdsc_resume_config.toml`: 72 time steps, eight observers, three advance
ratios, four polar workers and one candidate worker. CPU BLAS uses one thread;
the process was pinned to logical CPUs 12, 15, 17 and 18. The host GPU is an
NVIDIA RTX PRO 4500 Blackwell; the simulation itself used CUDA in every mode.
Setup/reference calibration, archival serialization and NAS transfer are
excluded. Reference calibration was performed once with CPU NeuralFoil and
shared by the comparisons; a separate test below exercises CUDA calibration.

| Variant | Median for two candidates | Range |
|---|---:|---:|
| Prior CPU evaluator | 9.629 s | 8.464–11.257 s |
| Final-root reuse only | 8.226 s | 6.370–9.455 s |
| Stress assembly only | 8.991 s | 7.250–9.085 s |
| CUDA NeuralFoil only | 4.336 s | 3.437–6.202 s |
| All three | **4.333 s** | 4.165–4.597 s |

The combined median is **55.0% lower** (2.22× throughput) in this specific
test. The machine was shared and its load average was around 205; these few
samples should not be interpreted as a universal GPU speedup or as reliable
isolated estimates for the smaller CPU optimizations. The GPU also served
acoustics and stress recovery in every mode. The selected RPMs are exactly
equal in all runs; the largest absolute objective/constraint difference is
8.9e-16. `three_avenues_sdsc_72.json` stores every sample, stage time and output.
The source hashes in that report describe the measured revision; the only
subsequent source changes were an included license notice and a compatibility
fallback for older problem objects lacking the new device setting.

For the final-BEMT stage in isolation, six alternating repetitions per design
with four pinned CPUs and warm polar tables reduced the median for three final
operating points from **82.23 to 60.29 ms** and **88.18 to 64.45 ms** (26.7%
and 26.9%). All section and integrated-performance arrays match exactly.
These savings apply to that stage, not to the complete evaluation. See
`three_avenues_final_roots.json`.

With frozen pressure inputs and CPU recovery, four alternating fresh-model
repetitions per design reduced median complete stress calls from **0.573 to
0.548 s** and **0.603 to 0.584 s** (4.5% and 3.1%). Every field, including the
stress tensor, von Mises stress, surface and generalized displacement, and
applied/recovered forces and moments, was bitwise equal across all three
conditions for both designs. See `three_avenues_stress_fields.json`.

The explicit CUDA setting was also checked through actual config construction
and reference calibration with CPU acoustics, followed by a complete saved
design. CPU and GPU calibration thrusts differ by at most 1.4e-15 N, reference
maximum stresses by 5.0e-13 MPa, objective/constraint entries by 8.0e-15, and
selected RPMs are identical. See `three_avenues_gpu_config_validation.json`.

### GPU inference experiments

On this GPU, a warm float64 single-query probe of the `xxxlarge` model measured
about **40.7 ms on one CPU thread versus 7.1 ms on GPU** for 363 cases, including
transfers and output decoding. Four CPU polar workers run concurrently in the
evaluator, so this is not an end-to-end speedup. The `small` model was slower
on GPU in the query probe; GPU inference was opt-in during this study.
All 198 raw outputs were compared with the installed NeuralFoil implementation.

Fused linear/SiLU operations reduced warm GPU query medians by about 4–7% for
121–363 cases in an exploratory probe; the 29-case result was essentially
unchanged. CUDA graphs did not consistently improve 121–363-case queries and
retained about 34 MB per captured shape. A `torch.compile(mode="reduce-overhead")`
network-only probe likewise showed no material warm speedup and took 2.8 s to
start with a warm compiler cache. Neither graph capture nor compilation is
enabled in the inference backend. Individual, exploratory probe samples are
saved in `three_avenues_gpu_{query,graph,fused}_probe.json`.

### Verification and reproduction

The regression suite covers complete raw NeuralFoil outputs for the small and
xxxlarge models on CPU and CUDA, multiple transformed geometries, full BEMT
sections and boundary-layer outputs, inference mode with gradients otherwise
enabled, root reuse and invalidation, scalar fallback and archive exclusion.
The CPU regression suite and the separate host CUDA tests are run independently.

```bash
MPLCONFIGDIR=/tmp/lfprop-mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 \
  .venv/bin/python validation/problem_evaluation_performance/benchmark_three_avenues.py \
  --repeats 3 --output /tmp/three_avenues.json

MPLCONFIGDIR=/tmp/lfprop-mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 \
  .venv/bin/python validation/problem_evaluation_performance/benchmark_final_roots.py \
  --repeats 6 --output /tmp/final_roots.json

MPLCONFIGDIR=/tmp/lfprop-mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 \
  .venv/bin/python validation/problem_evaluation_performance/benchmark_stress_three_avenues.py \
  --repeats 4 --output /tmp/stress_three_avenues.json
```

The complete evaluator benchmark defaults to testing CUDA and must run on a
host with an accessible GPU. Use `--modes baseline roots stress` for CPU-only
experiments. `three_avenues_baseline.json` preserves the exact previous search
and stress-assembly methods used by these controls; no historical checkout or
dependency modification is needed.

## Float32 NeuralFoil network experiment — 2026-11-05

`benchmark_neuralfoil_float32.py` compares the current float32 CUDA backend
with a temporary float64 network using the same trained weights, inference
mode, fused operations and symmetry passes. Only the neural-network weights,
activations and matrix operations use float32; output decoding, aerodynamic
corrections, BEMT, stress and acoustics retain their existing precision. Tensor
Float 32 is disabled for the experiment. Float32 GPU inference is now the
production default; the benchmark temporarily substitutes the float64 network.

Three NACA airfoils were queried using the xxxlarge model at 121 or 363 cases
over −20° to 40° and Reynolds numbers from 80,000 to 400,000. Across eight
alternating query repetitions, float32 queries ran roughly **1.9–2.2× faster**
in the initial run. The repeated study's shorter three-sample query
measurements varied more, from 1.3–4.2×, on a shared GPU.

The raw predictions are different: the largest absolute changes across those
queries were **2.28e-6 in CL**, **6.40e-7 in CD**, **3.17e-7 in CM**, and
**4.30e-6 in analysis confidence**. Among boundary-layer values, the largest
absolute change was 5.58e-4 in an upper-surface shape factor, approximately
4.6e-6 relative to that output's peak. The report includes differences for
every raw output; relative differences near zero can be much larger.

For eight alternating complete-evaluation pairs on the two saved designs,
with the process pinned to CPUs 12, 15, 17 and 18 and the same 72-step,
three-condition configuration used above, the medians were **3.387 s** in
float64 and **2.514 s** in float32: **25.8% less elapsed time** (1.35×
throughput). Float32 was faster in all eight pairs; sums were 27.677 and
21.084 s. The machine was shared, with load average around 257 at the start,
so these timings do not guarantee the same speedup on other hardware.

The two designs' maximum objective/constraint entry change was **2.44e-7**,
and the largest selected-RPM change was **6.96e-5 RPM**, well below the
configured 10-RPM search tolerance. Both variants used the same float64 CPU
reference calibration, isolating the effect on candidate evaluation. These
two blades and the NACA query sweep do not establish a worst-case error bound:
other geometries near inflow-root transitions or feasibility limits may be
more sensitive. These measurements do not establish a worst-case error bound.

Raw samples and all 198 field comparisons are in
`neuralfoil_float32_initial.json` and `neuralfoil_float32_repeat8.json`.
Reproduce on a CUDA host with:

```bash
MPLCONFIGDIR=/tmp/lfprop-mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 \
  .venv/bin/python validation/problem_evaluation_performance/benchmark_neuralfoil_float32.py \
  --repeats 8 --query-repeats 8 --output /tmp/neuralfoil_float32.json
```

## Comparison with GitHub master — 2026-11-05

The fetched GitHub `master` was `4966f5bea256c86303d83caa9be2f8d23d80ee1b`.
On an NVIDIA RTX PRO 4500 Blackwell, the benchmark evaluated the same two
saved designs with 30 sections, three advance ratios, 72 timesteps, eight
observers, enriched stress, and the same reference blade and 10-RPM search
tolerance. Both used eight Torch threads, one BLAS thread, four polar workers,
and acoustic batches of two. GitHub used its CPU NeuralFoil path; the current
version used its default float32 CUDA NeuralFoil path. Reference calibration is
outside the timed region, and each revision performed its own calibration.

The medians below are for both candidates together: three GitHub samples and
five current samples. Phase medians are computed independently and need not add
exactly to the median total. In both revisions, the BEMT time is the time spent
constructing the selected operating-point BEMTs; all discarded trial BEMTs and
other search work count as RPM search. Acoustic timing excludes the nested
stress calculation. Other small evaluator overhead is included only in total.

| Phase | GitHub (s) | Current (s) |
| --- | ---: | ---: |
| Geometry generation | 0.0249 | 0.0125 |
| RPM search | 24.029 | 1.202 |
| Selected BEMTs | 2.438 | 0.0956 |
| Acoustics | 0.253 | 0.169 |
| Stress | 3.262 | 1.421 |
| **Total** | **30.679** | **3.287** |

The total is 9.33 times faster (89.3% less elapsed time) on this workload.
The measurements are sequential runs on a shared machine, not an isolated
hardware benchmark. The GitHub and current evaluators are not numerically
identical: the selected RPMs changed from 5431.64 and 10722.66 to 5478.18 and
10594.50, and the largest objective/constraint change was 0.729 (the second
candidate's acoustic objective changed from -11.342 to -10.613). These solver
revisions include changes beyond floating-point precision, so this is a speed
comparison across revisions, not evidence of equivalent results.

A separate float32 versus float64 comparison within the current evaluator,
with identical CPU reference calibration, showed maximum objective/constraint
change 3.29e-7 and maximum RPM change 6.96e-5 in one production verification
pair; the eight-pair experiment above provides a broader timing sample.

Raw phase samples and outputs are in `github_baseline_4966f5b.json` and
`github_comparison_float32.json`; `neuralfoil_float32_production_check.json`
contains the separate precision check. `benchmark_github_phases.py` records
these timings. To reproduce, archive the GitHub revision and run the script in
separate processes with `PYTHONPATH` pointing to the corresponding `src`.
Use `sdsc_resume_config.toml`, resolving its checkpoint and reference-blade
paths to the same files for both processes. Remove `torch_threads`,
`blas_threads`, and `neuralfoil_device` from the GitHub config because that
revision does not accept them; the script sets the same thread counts itself.

## Cross-section polar batching and stress assembly follow-up

A GPU prototype grouped 6, 12, or 24 polar states across different blade
sections. On the two saved designs its first complete runs took 5.52, 5.73,
and 4.67 seconds respectively, compared with 2.60 seconds for the current
per-section preload. These are exploratory single-run results: the prototype
ran its preparation serially and did not retain the existing raw-polar cache,
so it does not establish that every cross-section batching design is slower.
The prototype was not enabled.

The stress assembly now creates each two-point pressure interpolation matrix
directly in CSR format and calculates rigid modes for all three radial nodes in
one array operation. Quadrature, pressure interpolation, the structural
model, and solve precision remain unchanged. For four interleaved two-design
evaluations on the same RTX PRO 4500 host as above, median stress time changed
from **1.157 to 0.949 seconds**, and total time from **3.199 to 2.804 seconds**.
These are small samples on a shared machine, so the exact speedup is variable.
The saved objectives, constraints, and selected RPMs were identical. An
independent comparison of both blades and all three conditions found identical
pressure maps and stress, displacement, force, and moment fields, including
surface displacement recovery.

The samples are in `stress_assembly_csr_rigid.json`. Run the paired benchmark
against the previous committed implementation with:

```bash
.venv/bin/python validation/problem_evaluation_performance/benchmark_stress_assembly.py \
  --baseline-ref f709e79 --repeats 4 --output /tmp/stress_assembly.json
```
