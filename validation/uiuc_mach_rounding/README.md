# Integer Mach rounding ablation

Only the polar-table Mach bin changes: current `round(Ma, 2)` versus historical `round(Ma, 0)`. Reynolds bins, geometry, operating conditions, root handling, correction settings and all other solver code are identical. This is an isolated ablation on the current solver, not a checkout of the old solver.

Baseline: ../uiuc_latest/. All 7,183 measurement points for 58 APC propellers are paired by source file and point index. Percentage metrics retain the baseline filter CT_UIUC > 0.01 and CQ_UIUC > 0.001. MAE and RMSE use all successful points.

| Conditions | Coefficient | MAPE current | MAPE integer | RMSE current | RMSE integer |
|---|---|---:|---:|---:|---:|
| dynamic | CT | 30.286% | 30.637% | 0.017863 | 0.018036 |
| dynamic | CQ | 22.249% | 22.563% | 0.002472 | 0.002488 |
| static | CT | 16.366% | 16.667% | 0.021001 | 0.021309 |
| static | CQ | 15.241% | 15.494% | 0.002251 | 0.002271 |

![Fehlervergleich bei unterschiedlicher Mach-Rundung.](plots/mach_rounding_errors.png)

![APC 10×7E: Schub- und Drehmomentbeiwerte bei unterschiedlicher Mach-Rundung.](plots/10x7e_mach_rounding.png)

Negative *_change values in the metric CSV files mean a lower error for integer rounding (for MAE, RMSE and MAPE). Bias is signed model minus measurement. Geometry reconstruction and atmosphere limitations are identical to the baseline report.

History: commit f709e79 changed the polar-table Mach bin from zero to two decimal places. The ablation patches `_coefficient_table_key` in worker processes only; production source is unchanged.

Reproduce: `MPLCONFIGDIR=/tmp/lfprop-mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python validation/bemt_uiuc_mach_rounding.py`. Per-propeller rounded results are cached in `results/`.

The maximum nominal section Mach across this sweep is 0.2793 (see `mach_range.json`), so integer binning evaluates every coefficient table at Ma=0. Geometry and source-data hashes were verified against the baseline. All 7,183 integer-rounding solves succeeded. Production solver files remain unchanged.
