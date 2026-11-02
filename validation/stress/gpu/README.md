# CPU + GPU stress recovery

The enriched solver now defaults to **CPU assembly/banded Cholesky plus
float64 CUDA surface stress recovery** when CUDA is available. `auto`
selects CPU recovery on systems without CUDA. The same path is used by
optimization, which skips unused surface deformation output.

```python
# Automatic CPU + CUDA recovery (CPU-only when CUDA is unavailable).
result = calculator.compute_enriched_stress(1700, bemt, 21.37e9, 0.35)

# Explicit CPU recovery for comparisons or CPU-only runs.
result = calculator.compute_enriched_stress(
    1700,
    bemt,
    21.37e9,
    0.35,
    recovery_device="cpu",
)

# Require CUDA; an unavailable device raises an error.
prepared = calculator.prepare_enriched_stress(
    21.37e9,
    0.35,
    pressure_x=x_over_c,
    recovery_device="cuda:0",
)
```

`prepared.recovery_device` and
`result.metrics["stress_recovery_device"]` report the actual device.
Geometry, material, pressure grid, resolution and resolved device form the
preparation cache key. Analysis calls return surface displacements by
default; `recover_displacement=False` omits that output while retaining
internal displacement coefficients needed for stress.

## Implementation

`src/LFProp/Analyze/_stress_recovery.py` contains CPU and CUDA recovery
implementations behind the same interface. CPU geometry assembly, pressure
projection, banded factorization/solve, residual checks and section
resultants are shared. Both implementations return the full NumPy tensor
and von Mises arrays. Optional surface displacements use the shared CPU
recovery path. No numerical precision is reduced.

Each CUDA recovery owns its operators, graph and private stream. Capture
and replay/copies are serialized to protect buffers across calls and
models. Blocking output copies return independent arrays, preserving
previous load-case results. Device and stream contexts are restored after
recovery. No dynamic source rewriting, monkeypatched production methods,
or dense GPU solve is used.

## Production benchmark

Measured on 2026-10-26 on NVIDIA RTX PRO 4500 Blackwell (32 GB), PyTorch
2.14.0+cu130 and CUDA runtime 13.0. BLAS/OpenMP threads are fixed to one.
Float64 and all full NumPy stress/resultant outputs are retained, with
surface displacement recovery disabled. The following are medians of
31 randomized paired measurements after warm-up; transfers and
synchronization are included.

| Input sections | Order / subdivisions | CPU, one case [ms] | CPU + GPU, one case [ms] | CPU, three cases [ms] | CPU + GPU, three cases [ms] |
|---:|---:|---:|---:|---:|---:|
| 30 | 4 / 2 | 5.42 | 3.06 | 16.14 | 8.35 |
| 51 | 4 / 2 | 9.34 | 4.86 | 27.34 | 13.60 |
| 51 | 4 / 4 | 17.96 | 8.73 | 54.29 | 25.25 |

### New geometry plus three cases

Seven randomized pairs per setting, including fresh geometry/operator
assembly, banded factorization, optional CUDA upload/graph capture, and
three stress evaluations. CPU and GPU use separate fresh models.

| Input sections | Subdivisions | CPU [ms] | CPU + GPU [ms] | Median speedup | 95% paired bootstrap interval |
|---:|---:|---:|---:|---:|---:|
| 30 | 2 | 394.78 | 397.71 | 0.993× | 0.986–1.010× |
| 51 | 2 | 696.39 | 683.07 | 1.020× | 1.006–1.029× |
| 51 | 4 | 1420.84 | 1405.92 | 1.011× | 0.991–1.025× |

The cached evaluation gain remains about 2×. New-geometry differences are
small because CPU assembly dominates; the current 30-section optimization
size has no resolved cold-call gain in these measurements. Bootstrap
intervals are descriptive estimates from seven pairs. GPU recovery is the
requested default, without claiming a 2× overall optimization speedup.
GAN inference, BEMT, fresh pressure reconstruction and acoustics are outside
these structural timings. One-time CUDA context initialization is recorded
separately and excluded from the tables.

## Accuracy and input

The benchmark uses APC 10×7E physical sections and frozen saved hover
pressures. Its 30-section fixture selects 30 original sections, representing
that configured size rather than a newly optimized GAN blade. Three cases
scale the stored pressure by 1.0, 0.8 and 0.6 at 7000 RPM; they are not newly
computed advance-ratio conditions.

Full tensor/von Mises fields, generalized displacements, recovered and
applied section resultants are checked against CPU before timing. The
largest absolute field difference normalized by its CPU field maximum is
below 4e-16. Coordinates agree exactly and algebraic residuals satisfy the
production threshold. Raw timings, preparation measurements, source hashes
and comparisons are in `results.json`.

The project suite passes 64 tests and 5 subtests with CUDA, and 63 tests plus
5 subtests on CPU with one CUDA-specific test skipped. Tests include CPU
fallback/override, default CUDA selection, device-aware cache invalidation,
CPU/GPU stress/deformation agreement, caller-stream restoration and result
ownership after later evaluations. `prototype_results.json` retains the
original exploratory measurements, including the slower dense GPU solve;
that temporary implementation has been removed from the benchmark code.

## Reproduction

From the repository root, with GPU device access:

```bash
MPLCONFIGDIR=/tmp/lfprop-mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python validation/stress/gpu/benchmark_gpu.py
.venv/bin/python -m pytest tests -q
```

The benchmark explicitly requires CUDA and compares production
`recovery_device="cpu"` and `recovery_device="cuda"`. It never labels a
CPU fallback as GPU. GPU devices were hidden by the session sandbox;
GPU tests/timings used approved execution outside it.
