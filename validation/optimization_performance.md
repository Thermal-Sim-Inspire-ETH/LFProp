# Optimization performance log

All timings below were measured on 2026-10-21 on the same CPU checkout, using
the bundled `Data/10x7E.pkl` geometry, three advance ratios (`0.0`, `0.3`,
`0.6`), and PyTorch on CPU. Reported results are wall-clock measurements; exact
times vary with machine load, so the speedup ratios are the primary comparison.

## 1. Load-only BEMT during the RPM search

The binary search previously calculated NeuralFoil boundary-layer fields at
every trial RPM even though it only inspected thrust. `BEMT` now accepts
`calculate_boundary_layer=False`; the RPM search uses that mode, evaluates the
three advance ratios in one BEMT instance, and performs the full boundary-layer
solve only at the selected feasible RPM.

- Correctness: maximum absolute thrust/torque difference between full and
  load-only BEMT was `0.0`. The old and new searches both selected
  `6582.03125 rpm` and returned thrusts
  `[7.0092811133, 6.0877660032, 2.7060500574] N`.
- Baseline RPM-search time: `34.2979 s`.
- Modified RPM-search time: `27.8657 s`.
- Speedup: `1.231x` (`18.8%` less wall time).

An initial variant still queried a second NeuralFoil polar solely for pitching
moment in load-only mode. It was rejected after measuring `46.9992 s` versus a
`38.2049 s` baseline (`0.813x`). Pitching moment is intentionally left as NaN
in load-only results because neither thrust nor torque consumes it.

## 2. Batch acoustic evaluation in pairs

The optimization configuration now evaluates two candidates together with the
existing tensorized F1A/BPM kernels. Candidate batching retains the configured
aggregate observer chunk size.

- Correctness: across four candidates, maximum BPM OASPL difference was
  `1.53e-5 dB`; maximum F1A OASPL difference was `0.371 dB`, occurring at deep
  tonal cancellation and within the existing `2 dB` batch regression tolerance.
- Scalar acoustic time for four candidates: `5.5120 s`.
- Batched-in-pairs time: `4.0087 s`.
- Speedup: `1.375x` (`27.3%` less wall time).
- A batch size of four measured `4.3181 s` (`1.277x`), so two was retained.

## 3. Parallel section-polar generation inside BEMT

Each radial section has an independent NeuralFoil polar table. `BEMT` now has
an explicit `polar_workers` setting, and the optimization uses four workers
inside each BEMT while retaining one candidate-level BEMT worker. This avoids
nested thread pools.

- Correctness: every finite section-result value and every integrated
  performance value was exactly equal for one and four polar workers.
- Interleaved three-condition BEMT benchmark, one worker: `4.1824 s` median.
- Same benchmark, four workers: `1.9194 s` median.
- Isolated BEMT speedup: `2.179x` (`54.1%` less wall time).
- The complete RPM search improved from the prior `27.8657 s` to `24.0627 s`,
  an additional `1.158x`; relative to the original `34.2979 s` search this is
  a cumulative `1.425x` speedup.
- A follow-up saturation benchmark measured medians of `1.0891 s`, `1.0969 s`,
  `1.2431 s`, and `1.4484 s` for 4, 8, 16, and 32 workers respectively, so four
  workers were retained.

The vectorized fixed-point iteration also reuses the just-computed next-iterate
mapping instead of calculating it twice. Profiler calls fell from `347` to
`181`; time within that kernel fell from `0.02724 s` to `0.01473 s` (`1.849x`).
This is less than one percent of total BEMT time, but is exact and allocation
free.

## Reproduction and regression checks

The load-only invariant and scalar-versus-batched acoustic correctness are
covered by `tests/test_batch_acoustics.py`.
The benchmark used `time.perf_counter()` after one warm-up solve and median
timings where repeated samples were practical.
