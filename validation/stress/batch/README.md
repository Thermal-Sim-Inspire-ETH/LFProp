# Advance-ratio batching for structural evaluation

APC 10×7E validation, 7000 RPM, J=[0,0.2,0.4,0.6]. Implemented on 2026-10-23.

## Shared work

- `BladeStressCalculator.compute_full_stress_batch()` builds section geometry once, integrates centrifugal forces/couples once at unit angular speed, and builds bending/torsion influence fields once. Centrifugal effects for each RPM are scalar rescalings. Aerodynamic strip accumulation is vectorized across conditions, including shared control-volume boundaries and quarter-chord moment arms.
- `compute_enriched_stress_batch()` fingerprints/prepares geometry once for the complete batch. Existing section moments, modal derivatives, load projection, stiffness and sparse factorization are reused. `EnrichedBladeModel.solve_batch()` projects multiple pressure fields together and uses a matrix of right-hand sides, with one factor solve per chunk. Stress/displacement recovery still runs per condition because the physical load cases differ.
- NeuralFoil pressure queries use vectors of operating conditions per airfoil section/configuration. Repeated references to exactly the same BEMT operating point are deduplicated and restored in requested order. Different model/transition settings remain separate. No assumption is made that pressure scales identically with advance ratio.
- Serial optimization, population/acoustic batching, scalar fallbacks and reference calibration register each propeller's full condition list. The first requested stress triggers one lazy structural batch, and subsequent conditions reuse the result. Candidate-scoped state is released afterward. Candidates rejected before stress is needed do not prepare structural geometry.

Optimization now defaults to the enriched formulation, including reference calibration, scalar fallback and population paths. Select `stress_model = "beam"` to reproduce the legacy formulation. The timing table below is the historical batch benchmark, not a new benchmark of complete optimization.

## Measured performance

Four advance-ratio conditions, same machine/process, paired randomized order, 11 repeats. Structural timings exclude BEMT and pressure reconstruction. The comparison uses the saved pre-change implementations and verifies numerical equality against them.

| Work for all four conditions | Previous scalar loop | Batched |
|---|---:|---:|
| Corrected beam structure | 21.67 ms | **6.77 ms** |
| Cached enriched structure, order 4 / four span subdivisions | 70.90 ms | **65.70 ms** |
| Fresh pressure reconstruction (one measured sweep) | 0.408 s | **0.240 s** |

The enriched structural improvement is modest because the old prepared-model loop already reused the stiffness factorization; field recovery remains case-dependent. The beam path improves by about 3.2× because it previously repeated geometry and influence calculations per condition. Pressure timing includes query/export work but not the BEMT solution; the first batch pressure query also includes cold initialization, so it is not a statistical steady-state benchmark.

Enriched geometry preparation cost **4.87 s once for the entire geometry**, not once per advance ratio. Subsequent batches reuse it until geometry, material, pressure grid or resolution changes. That cost still applies for a genuinely new geometry.

The four enriched peaks remain [99.10447,88.99055,69.92198,64.97923] MPa. Results match the pre-batch scalar implementation within numerical tolerance. The four-condition run uses **one matrix-RHS linear solve**, not four separate calls. Default `batch_size=4` bounds temporary solve workspace; returned full field arrays still scale with the number of conditions.

## Usage

```python
bemt = BEMT(propeller, rpm=7000.0, J=[0.0, 0.2, 0.4, 0.6])
calculator = BladeStressCalculator(propeller)

beam_results = calculator.compute_full_stress_batch(1700.0, bemt)
enriched_results = calculator.compute_enriched_stress_batch(
    1700.0,
    bemt,
    youngs_modulus=21.37e9,
    poisson_ratio=0.35,
    order=4,
    span_subdivisions=4,
)
```

Returned lists follow `bemt.operating_points` order. Both methods also accept a sequence of scalar BEMTs sharing the same propeller. Optional `operating_points=[(rpm,v_inf),...]` selects/orders cases. Frozen pressure for the enriched batch has shape `[case, original radial station, upper/lower, chordwise point]` and is supplied with `pressure_x`.

For externally supplied pressures:

```python
prepared = calculator.prepare_enriched_stress(
    21.37e9,
    0.35,
    pressure_x=x_over_c,
    order=4,
    span_subdivisions=4,
)
results = prepared.solve_batch(
    material_density=1700.0,
    rpms=[7000.0] * len(pressure_cases),
    pressures=pressure_cases,
    batch_size=4,
)
```

`batch_total_seconds` describes the complete structural batch; `batch_total_call_seconds` additionally includes the public wrapper's pressure/preparation work. Per-result `evaluation_seconds`/`total_call_seconds` are amortized per-case values. The common `preparation_seconds` metadata must not be added once per case.

Scalar APIs remain supported and delegate to the same implementation. No geometry cache is reused across different candidate geometries; the enriched cache retains its existing content fingerprint/invalidation behavior.

## Verification

All **55 project tests and 5 subtests pass**. New checks verify one geometry/centrifugal preparation, closed-form rotating-rod plus uniform aerodynamic resultants on a nonuniform grid, matrix-RHS chunk counts, case ordering and duplicate state elimination, one pressure query per section/configuration, cached preparation across public batches, and lazy optimizer cache reuse/release. The real four-J comparison additionally checks pressure and stress equality against the pre-change code. Ruff and `git diff --check` pass.

`benchmark_batch.py`, `benchmark_results.json` and the pre-change structural modules under `baseline/` reproduce the timing and numerical comparison. The original snapshot of the already-modified optimizer remains outside the repo in `/home/dpusino/PropGen/Artifacts/lfprop_batch/baseline/problem.py` so unrelated user changes were preserved.
