# GAN–FFD population optimization

The required PropGen model code, mesh converter, and corrected V9B checkpoint
are committed in LFProp. No sibling checkout, CAD installation, or external
program is required. From the LFProp root, install and run:

```sh
uv sync --frozen --extra gan-ffd
uv run --frozen GAN-FFD/run.py --mode alternating
```

Other modes are `gan_only`, `ffd_only`, and `gan_then_ffd`. To run tests:

```sh
uv sync --frozen --extra gan-ffd --extra dev
uv run --frozen pytest GAN-FFD/tests -q
```

Use `--config PATH` or `--output PATH` to override defaults. Existing nonempty
result directories are rejected. Outputs default to `GAN-FFD/results/MODE/`.
The model checkpoint is resolved relative to the configuration file; the default
is `models/v9b_apc_checkpoint.pth`. Pickles and checkpoints must be trusted.

## Configuration and data flow

`config.toml` fixes 7000 RPM, J=0.0, the APC 10x7E reference, enriched stress, and one acoustic observer at `(-1.88, 0, 0)` metres. Reference calibration uses this same observer. LFProp's acoustic metric retains its existing quadrature normalization: this is a fast one-point approximation, not an accurate hemisphere integral. Objective signs, relative reference normalization, thrust constraints, stress constraints, and finite failure penalties remain those of `ProblemOutputs.__call__`.

The default is 20 GAN generations with population 20. Initialization encodes the physical reference, retains that code as one individual, and distributes the other individuals around it (standard deviation 1). Latent coordinates are bounded to ±3, configurable for this normally distributed prior. NSGA-II uses exploratory SBX and polynomial mutation (eta=5, crossover probability .95, individual mutation probability 1).

Each generated blade starts its own FFD local search. Each FFD baseline remains the original generated blade for that search; displacement vectors accumulate relative to it. The existing `FFDBox` uses a `[10,10,3]` lattice, fixed root, radial motion enabled, and parent-relative displacement bounded by ±0.003 m per active coordinate at each trial (`displacement_mode="parent"`). Accepted displacements accumulate from the original lattice and may exceed 3 mm in total. The fixed root remains fixed. Rejected trials do not move the accepted parent. The existing FFD implementation supplies reachable total bounds of the per-step limit times the local evaluation limit. Small trial moves use 15% of that displacement and shrink after failures. Each search makes at most 10 evaluated deformation attempts and stops after 3 consecutive trials without an accepted improvement. These settings are configurable. `ffd_stall_evaluations=3` means three consecutive trials without an accepted improvement; any accepted improvement resets the counter. `ffd_step_fraction=0.15` gives a largest initial trial coordinate change of 0.45 mm for the 3 mm per-step displacement bound, halving after each unsuccessful trial. To use the full 3 mm trial size, set `ffd_step_fraction=1.0`; the current 0.15 default starts at 0.45 mm per trial. Each saved FFD record includes the parent identifier/vector and incremental step vector as well as the accumulated displacement vector. The `[ffd]` table is the single source for both the evaluator setup and local FFD searches; do not duplicate it under `[problem.parametrization_kwargs]`.

Acceptance is feasibility first, then strict Pareto dominance, using LFProp's existing constraint margins and Pymoo minimization coordinates. Incomparable feasible trials remain in the global archive even when the incumbent stays unchanged. This conservative local rule avoids introducing weighted objective scalarization; it can stop on tradeoffs that a broader local Pareto search would pursue.

The physical refined blade and its F/G values enter NSGA-II survival. Its encoded latent coordinate becomes the inherited coordinate for the next generation's crossover/mutation. This is a memetic update: the parent fitness belongs to the stored physical blade, while its latent coordinate is an approximate inherited representation. Projection geometry never substitutes for that evaluated physical blade. Per-individual physical identifiers preserve the distinction. All 20 offspring receive independent local searches; there is no single transition blade.

Encoding uses PropGen's dictionary-to-camber/thickness conversion, V9B codec normalization, and encoder. Generation uses the checkpoint's EMA decoder and V9B codec. V9B removes rigid root translation and rotation during fitting. The adapter restores the reference blade’s mounting angle and half-chord anchor before constructing the physical mesh, then snaps the dictionary’s radial endpoints to the exact hub and tip planes. This is essential for meaningful physical twist and for radial FFD’s fixed root. The generated structured mesh is converted in process by the bundled `LFProp._vendor.propgen.geometry_converter.mesh_to_blade_dict`. It fits/resamples 30 uniformly spaced radial sections, with endpoint contours sampled just inside the mesh; it is not an exact analytical surface conversion. This mesh-only subset needs no CAD installation or subprocess. The checkpoint path is configurable; corrected-coordinate checkpoints are required.

After refinement, diagnostics store the physical identifier, encoded vector, projection dictionary and corresponding upper/lower-surface RMS error in metres. Projection evaluation is off by default. Enable `search.evaluate_projection` to evaluate projections through the same recorder; those results enter the archive but do not replace local incumbents.

## Saving and evaluation accounting

`adapters.PhysicalEvaluator` calls the existing `evaluate_blade_dataset.evaluate_blade` recorder once. The captured physical outputs are then replayed through LFProp's original scalar evaluation policy to obtain objectives and constraints without repeating physical solvers. This retains SDSC's format version 2, geometry dictionary, BEMT/acoustic/stress snapshots, errors, environment, simulation, observer and configuration fields. Extra F/G and alternating provenance are additive. Evaluation files use SDSC's `blade_000000.pkl` naming and atomic pickle serialization. No SDSC remote transfers are performed.

`optimization.pkl` stores configuration, per-generation selections, GAN/FFD fronts, global feasible nondominated identifiers, physical candidate dictionaries, transition diagnostics, counters and random generator state. Failed geometry attempts also get an error record; unavailable geometry is `None`. Results are saved after each candidate and orchestration state after each generation. Automatic interrupted-run resumption is not implemented.

There is no global budget cap, as requested. The alternating default permits 400 generated evaluations and up to 4,000 deformation attempts, fewer with early stopping. Counts track physical candidate evaluation attempts separately for GAN, FFD and optional projections; pre-solver geometry failures do not increment these counts. One extra physical reference calibration is performed at startup and is outside the search counters. Internal aerodynamic/acoustic solver calls are not counted as separate designs. The SDSC recorder can evaluate physics for an infeasible candidate before the optimization policy applies its normal thrust penalty.

Modes share the same evaluator and archive:

- `gan_only`: 20 × 20 GAN evaluations, no deformation; native GAN latent inheritance.
- `ffd_only`: 20 independent searches from the reference, continued across 20 rounds with fresh local baselines; no generated-blade fitness evaluations. Initial reference copies are evaluated once per chain. Encoding/projection diagnostics still require the model.
- `gan_then_ffd`: 20 GAN generations; refine each final-generation offspring before final survival.
- `alternating`: refine every generated offspring in every generation.

These generation-limited modes do **not** have equal physical evaluation budgets. Use recorded counts when comparing them; no claim of fair-budget comparison is made.

## Validation

Lightweight tests cover all modes, local baseline use, physical re-encoding versus projection, dominance/feasibility, maximum deformation counts, SDSC geometry/result persistence, original LFProp normalization, solver failure penalties, invalid geometry, and no repeated physical solve during replay. Real-checkpoint encode/decode and an APC physical reference smoke test were also run. Regression tests verify restoration of two known mounting angles and exact radial endpoints. After the frame correction, the real encoded-reference blade had twist values around 13–28 degrees; ten sampled radial FFD deformations passed geometry validation. The generated blade and a deformed candidate both completed the physical solver; they missed the fixed-RPM reference thrust and received the unchanged infeasibility penalty. A full 400-blade optimization was not launched automatically.

Results produced before the mounting-frame correction contain incorrectly oriented blades and should not be mixed with corrected runs. Restart with a fresh output directory, for example:

```bash
uv run --frozen GAN-FFD/run.py --mode alternating --output GAN-FFD/results/alternating-fixed
```

## Progress and constraint logging

Every evaluation announces its generation, original population blade number, and stage. FFD entries include the deformation attempt, for example `Generation 2/20 | blade 7/20 | FFD deformation 3/10`. The completion line distinguishes `OK`, `OPTIMIZER WARNING` for ordinary constraint violations, and `ERROR` for geometry/solver/numerical failures.

Stress is computed by the SDSC operating-point evaluation when that evaluation completes. The log reports maximum stress in MPa and its measured normalized constraint margin (positive means violated). The original optimization policy rejects insufficient thrust before applying the measured stress constraint and returns its standard penalties. Logs retain the measured stress diagnostic even for these candidates; `optimization_diagnostics` in each saved record distinguishes `stress_evaluated`, `measured_stress_margin`, and `stress_constraint_applied`. A failed physical evaluation reports stress as unavailable when no complete stress result exists. The shared constraint definitions and penalties are unchanged.

## Original geometry

LFProp preserves supplied airfoil profiles during normalization and optimization export; no 2%-chord trailing-edge gap is imposed on the physical geometry. The original APC 10x7E reference at 7000 RPM and J=0 gives about 7.9864 N with its native radial stations. Reference objectives and constraints are recalibrated at startup. The existing BPM bluntness-noise model still uses its own 2%-chord thickness assumption; that acoustic assumption does not alter the evaluated geometry. Results from the earlier forced-gap geometry have a different reference and should be kept separate.

## Live plot

Live plotting is enabled by default through `[plotting]` in `config.toml`. Each completed GAN/FFD evaluation updates `optimization_progress.png` in the run output directory. The plot reuses LFProp’s usual objective/Pareto, 3D geometry/stress, chord, and twist panels. The displayed blade is selected by the same feasible-front hypervolume contribution rule as the usual live plot; the German progress annotation identifies the current generation, population blade and deformation attempt. The selected geometry can therefore differ from the currently evaluated blade. Both stages contribute to the same objective history. A geometry preview appears once a feasible candidate with positive hypervolume contribution exists.

Thrust-infeasible blades with completed physical measurements are shown as constraint violations using those measurements, rather than as solver errors or artificial penalty noise values. This affects visualization only; the optimizer still receives its existing penalties. Solver/geometry failures remain failures. The plot is saved atomically, works headlessly over SSH, and uses SciencePlots/no-LaTeX, 12 pt text, the existing Set1 cycle, and German labels without plot titles. Plot failures do not abort optimization. Set `plotting.enabled=false` to disable it. Restart an existing process to load the plot integration.
