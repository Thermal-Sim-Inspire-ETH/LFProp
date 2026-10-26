# Enriched solver performance

Measured on 2026-10-26 using the APC 10×7E physical profiles, unchanged
elastic properties, integration rules, sampling and model resolution.
The changes share consecutive coordinate powers in polygon moments and
section basis evaluation, and use banded Cholesky for the clamped,
node-ordered stiffness matrix. Pivoted sparse LU remains the fallback if
Cholesky fails. The full result fields and equilibrium checks are retained.

Three geometry preparations and 31 warm scalar/four-case calls were measured
per version and setting, in randomized paired order. The warm calls reuse
prepared models. BLAS and OpenMP were fixed to one thread for both versions;
timings exclude aerodynamic queries. The pressure fields are deterministic
smooth upper/lower distributions, rather than a new aerodynamic solution.

| Order / subdivisions | Preparation before → after | Scalar before → after | Four-case batch before → after |
|---|---:|---:|---:|
| 4 / 2 | 2.419 → 0.671 s | 12.43 → 10.04 ms | 40.02 → 36.20 ms |
| 4 / 4 | 4.833 → 1.374 s | 24.56 → 19.92 ms | 81.56 → 75.48 ms |
| 6 / 4 | 10.084 → 2.476 s | 54.15 → 43.30 ms | 165.52 → 165.31 ms |

These are medians, with individual samples retained in
`results_single_thread.json`. Preparation improves by 3.5–4.1× and scalar
calls by 1.23–1.25×. Order-4 batching improves by 8–11%; the order-6 batch
shows no material improvement. Wall-clock results depend on the machine
and thread configuration. An initial run with the inherited thread
configuration was noisy and did not establish a consistent warm speedup;
the table describes the controlled one-thread run only.

Four loads cover centrifugal-only, pressure-only and two mixed cases.
All point coordinates agree exactly. Stress tensors, von Mises stress,
displacements, recovered forces/moments and applied forces/moments are
compared field by field against the original implementation. Their maximum
absolute differences are below 1e-7 of the corresponding original field
maximum; detailed differences are retained in the JSON. This field-scaled
comparison accommodates tensor components close to zero. Independent tests
compare Cholesky and pivoted LU, exercise LU fallback, and check scalar/batch
public API agreement. Existing mechanics tests remain in place.

The model was untracked before this change. `optimization.patch` records
only the numerical optimizations relative to that original source, so its
baseline can be reconstructed without storing a second full implementation:

```bash
patch -R -o /tmp/enriched_before.py src/LFProp/Analyze/enriched.py < validation/stress/performance/optimization.patch
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python validation/stress/performance/benchmark_solver.py --baseline /tmp/enriched_before.py --output /tmp/stress_performance.json --cold-repeats 3 --warm-repeats 31
.venv/bin/python -m pytest tests -q
```

The benchmark records the baseline source hash, environment, timings and
numerical differences. The first line reconstructs the baseline for the
source version accompanying this report.
