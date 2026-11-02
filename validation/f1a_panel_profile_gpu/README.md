GPU rerun of F1A and full-sample profiling
=========================================

All **11 correctness tests passed**: five checks on CPU, the same five on CUDA,
and one CPU/CUDA waveform comparison for compact and 32-panel F1A. See
[the recorded test result](correctness.txt). Full-evaluator outputs agree with
CPU within 1e-6; selected RPM and non-acoustic outputs agree.

Execution used an **NVIDIA RTX PRO 4500 Blackwell (32 GB)**, PyTorch 2.14.0+cu130,
CUDA runtime 13.0 and driver 595.99.02. CUDA access required execution outside
the filesystem sandbox. The GPU was shared with several other processes
(about 17 GB occupied and 84% utilization in the initial nvidia-smi snapshot).
These are observed shared-GPU times, not dedicated-device throughput.

The workload matches the earlier CPU test: zero-displacement FFD reference
APC 10x7E, 51 radial stations, two blades, 72 time samples, 200 observers,
J = 0, 0.3, 0.6, RPM search, BPM, and enriched stress. One PyTorch CPU thread,
one BLAS thread and four BEMT polar workers are retained. Each number below is
the median of two wall-clock trials, with CUDA synchronization before and after
each timed stage. Model setup includes fresh NeuralFoil pressure extraction.

The original CPU-compatible observer batch of four is tested first; a separate
run uses 32 observers per panel batch. Compact F1A processes all 200 observers
in one batch in both runs. The fixed-point tables also include compact F1A with
matching observer-batch sizes. Batching changes execution partitioning, not the
model or operating conditions. The initial full compact warmup and one-time
reference calibration are excluded from per-sample totals.

| Workload | CPU | GPU: 4 observers/batch | GPU: 32 observers/batch |
|---|---:|---:|---:|
| Compact F1A, one operating point | 0.302 s | 0.124 s | 0.131 s |
| 8 panels/side, one operating point | 5.113 s | 2.035 s | 0.616 s |
| 16 panels/side, one operating point | 11.081 s | 2.130 s | 0.874 s |
| 32 panels/side, one operating point | 22.978 s | 2.490 s | 1.389 s |
| Full sample, compact | 23.169 s | 14.820 s | 14.158 s |
| Full sample, 32 panels/side | 90.789 s | 21.537 s | 18.592 s |

With batches of 32, the full panel sample is **4.88× faster than the
earlier CPU run** and takes **1.31× the compact GPU sample time**.
BEMT and RPM search now dominate the full evaluation. GPU arithmetic does not
eliminate the CPU pressure/meshing setup or add vectorization across candidates.

Artifacts: [GPU stage tables, batch 4](summary.md),
[GPU stage tables, batch 32](../f1a_panel_profile_gpu_chunk32/summary.md),
[CPU stage tables](../f1a_panel_profile/summary.md). Raw trials and settings are
in timings.json beside each table.

![GPU-Berechnungszeiten mit 32 Beobachtern je Paneel-Bündel; Paneelzahlen jeweils je Profilseite.](../f1a_panel_profile_gpu_chunk32/timing_comparison.png)

Reproduce with GPU access:

```sh
MPLCONFIGDIR=/tmp/mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -m pytest tests/test_f1a_panel.py -q
MPLCONFIGDIR=/tmp/mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python validation/profile_f1a_panel.py --device cuda --repeats 2 --skip-cprofile
MPLCONFIGDIR=/tmp/mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python validation/profile_f1a_panel.py --device cuda --panel-chunk 32 \
  --output validation/f1a_panel_profile_gpu_chunk32 --repeats 2 --skip-cprofile
MPLCONFIGDIR=/tmp/mpl .venv/bin/python validation/plot_f1a_profile.py \
  validation/f1a_panel_profile_gpu_chunk32
```

An unavailable CUDA device is an error; the benchmark does not fall back to CPU.
