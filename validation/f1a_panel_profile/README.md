Measured CPU time for compact and panel F1A
========================================

The median full-sample time is **23.17 s compact** versus **90.79 s with
32 panels per side**, a **3.92×** increase. At a fixed operating point,
F1A setup plus execution takes 0.302 s compact, 5.113 s with 8 panels per side,
11.081 s with 16, and 22.978 s with 32. BEMT itself takes about 0.53 s for
that fixed operating point. See [all measured stage times](summary.md).

The benchmark runs the existing public single-candidate `ProblemOutputs.__call__`
path using `optimization_ffd_config.toml`: APC 10x7E, zero FFD displacement,
reference tip radius 0.127 m, 51 retained radial stations, two blades, three
advance ratios (0, 0.3, 0.6), RPM search over 3000–15000 min⁻¹ to a 10 min⁻¹
bracket, 72 time samples per revolution, and 200 hemisphere observers at 1.88 m.
It includes geometry generation, BEMT/RPM search, final BEMT boundary layers,
F1A, BPM, enriched stress and objective/constraint reduction. No failed or
thrust-rejected samples are included. The reference sample is not representative
of every deformed design: RPM-search iterations, convergence and early rejection
can change its cost. The FFD path retains the reference station count despite the
configuration's nominal `n_sections = 30`.

The fixed-operating-point comparison separately times a new BEMT at 7000 min⁻¹,
J=0, acoustic model construction, and acoustic execution. BEMT is common to both
models. Panel construction includes a fresh NeuralFoil pressure query. Each
repeat uses a fresh propeller and fresh model; no pressure input is precomputed.
Compact F1A has 46 active section sources per blade, versus 2983 surface
sources for 32 panels per side (including trailing-edge closure).

All measurements use CPU float32 acoustics, one PyTorch intra-op thread, one BLAS
thread, and four configured BEMT polar workers on the execution host (AMD EPYC
9825). Compact F1A keeps its configured observer chunk of 1000, so all 200
observers fit in one chunk. Panel F1A uses chunks of four observers to constrain
memory. A second compact benchmark uses the same chunk of four, separating
observer-batching overhead from source-resolution cost. No claim of optimal panel
chunk size or GPU performance is made.

Only the benchmark patches the F1A factory to select the panel model; production
optimization continues using compact F1A. BPM receives the original section-grid
kinematics rather than the panel-centroid grid. Stage timers are disjoint and
cover all three operating conditions; `Other` includes propeller construction,
objective reduction and evaluator bookkeeping. `Stress` includes one geometry
preparation and one batched three-condition structural solve, with cached results
returned to later conditions. The supplied results contain two timing trials per model.
Setup/reference calibration is measured separately
and excluded from steady-state per-sample totals. One full compact evaluation
warms the solver before collecting timing trials. Optional cProfile runs (omit `--skip-cprofile`) are separate
from the wall-time trials; its Python call tree does not profile BEMT worker
threads, whose complete elapsed time is nevertheless captured by the stage timers.

Reproduce:

```sh
MPLCONFIGDIR=/tmp/mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python validation/profile_f1a_panel.py --repeats 2 --skip-cprofile
MPLCONFIGDIR=/tmp/mpl .venv/bin/python validation/plot_f1a_profile.py \
  validation/f1a_panel_profile
```

`timings.json` preserves every measured trial, stage call counts, selected RPM,
objective outputs, settings, startup timing and any separately profiled runs.
`summary.md` contains the median timing tables. With cProfile enabled,
`compact_cprofile.txt` and `panel_32_cprofile.txt` contain the leading cumulative-time
functions; the `.prof` files can be opened with Python's `pstats` or another profile viewer. The PNG
and PDF figure show acoustic setup/execution and full-sample stage times.

![Berechnungszeiten je Betriebspunkt und je vollständiger Probe für kompakte F1A und Oberflächenpaneele.](timing_comparison.png)
