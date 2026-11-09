# APC BEMT versus UIUC, Volume 1

Current production BEMT evaluated at 7,183 measured conditions for 58 APC propellers in 446 files. Static and wind-tunnel runs are kept separate. No parameters were fitted.

[UIUC source index](https://m-selig.ae.illinois.edu/props/volume-1/propDB-volume-1.html). Inputs are cached in `raw/`; exact file mappings are in `manifest.json`.

Each blade uses its matching current-schema PropGen reconstruction from `/home/dpusino/PropGen/Data/APC Dicts`. These models are not metrology of the tested specimens. Geometry hashes are recorded in `geometry_sha256.json`. Sport, Slow Flyer and Thin Electric are distinct matches. Carbon Fiber and Free Flight have no matched local geometry and are excluded (5 propellers).

The 9×4.5E 6017 RPM link (`apce_9x4.5_jb0999_6017.txt`) returns HTTP 404 and is excluded. The other 446 files are included.

`CT = T / (rho n² D⁴)`, `CQ = Q / (rho n² D⁵) = CP / (2π)`, with n in revolutions per second. Each dynamic file uses its listed test RPM; static points use their individual measured RPM.

The solver uses default wake swirl, confidence-based root handling, Prandtl losses, and NeuralFoil xxxlarge with n_crit=9 and natural transition. Optional section corrections remain at defaults (off). Geometry-scoped aerodynamic caching is enabled. Boundary-layer calculations are disabled; integrated thrust/torque use the same aerodynamic coefficients. Environment: rho=1.225 kg/m³, mu=1.81e-5 Pa s, speed of sound=343 m/s. Test-specific atmospheric properties and specimen uncertainty are not available in the plain-text files.

MAE, RMSE, and signed bias cover all successful points, including negative thrust. MAPE and percentage bias use only CT_UIUC > 0.01 and CQ_UIUC > 0.001 to avoid division by near-zero loads. Positive bias means overprediction. Failures are counted and listed in `failed_points.csv`. Aggregates below weight each measurement point equally; the per-propeller table prevents large files from hiding individual failures.

## Overall errors

| Conditions | Coefficient | Valid points | RMSE | Bias | MAPE |
|---|---|---:|---:|---:|---:|
| dynamic | CT | 6255/6255 | 0.01786 | -0.01406 | 30.3% |
| dynamic | CQ | 6255/6255 | 0.00247 | -0.00185 | 22.2% |
| static | CT | 928/928 | 0.02100 | -0.01558 | 16.4% |
| static | CQ | 928/928 | 0.00225 | -0.00163 | 15.2% |

![BEMT und UIUC: Schub- und Drehmomentbeiwerte aller Propeller.](plots/all_props_parity.png)

[All 58 propeller comparison pages (PDF)](plots/all_props_comparison.pdf).

## Per-propeller comparisons

German figure labels follow repository plotting preferences. Each figure compares CT and CQ: the upper row shows wind-tunnel advance-ratio curves (color identifies the exact RPM/file; lines are BEMT, circles UIUC); the lower row shows the static RPM sweep.

| Propeller | Wind-tunnel CT MAPE | Wind-tunnel CQ MAPE | Static CT MAPE | Static CQ MAPE | Figure |
|---|---:|---:|---:|---:|---|
| 10x10 | 11.5% | 12.8% | 27.4% | 24.1% | [PNG](plots/10x10_comparison.png), [PDF](plots/10x10_comparison.pdf) |
| 10x3 | 56.6% | 37.4% | 21.4% | 22.0% | [PNG](plots/10x3_comparison.png), [PDF](plots/10x3_comparison.pdf) |
| 10x4 | 49.7% | 37.3% | 19.9% | 21.2% | [PNG](plots/10x4_comparison.png), [PDF](plots/10x4_comparison.pdf) |
| 10x47SF | 67.2% | 45.0% | 12.6% | 14.5% | [PNG](plots/10x47SF_comparison.png), [PDF](plots/10x47SF_comparison.pdf) |
| 10x5 | 43.3% | 32.4% | 19.9% | 18.0% | [PNG](plots/10x5_comparison.png), [PDF](plots/10x5_comparison.pdf) |
| 10x5E | 37.4% | 24.3% | 11.8% | 4.6% | [PNG](plots/10x5E_comparison.png), [PDF](plots/10x5E_comparison.pdf) |
| 10x6 | 35.0% | 27.3% | 15.8% | 14.9% | [PNG](plots/10x6_comparison.png), [PDF](plots/10x6_comparison.pdf) |
| 10x7 | 18.0% | 14.3% | 13.8% | 11.1% | [PNG](plots/10x7_comparison.png), [PDF](plots/10x7_comparison.pdf) |
| 10x7E | 11.0% | 7.2% | 9.1% | 5.5% | [PNG](plots/10x7E_comparison.png), [PDF](plots/10x7E_comparison.pdf) |
| 10x7SF | 34.1% | 24.1% | 10.2% | 4.8% | [PNG](plots/10x7SF_comparison.png), [PDF](plots/10x7SF_comparison.pdf) |
| 10x8 | 19.9% | 14.3% | 14.9% | 14.7% | [PNG](plots/10x8_comparison.png), [PDF](plots/10x8_comparison.pdf) |
| 10x9 | 12.8% | 13.9% | 21.7% | 22.8% | [PNG](plots/10x9_comparison.png), [PDF](plots/10x9_comparison.pdf) |
| 11x10E | 7.9% | 7.2% | 18.5% | 23.0% | [PNG](plots/11x10E_comparison.png), [PDF](plots/11x10E_comparison.pdf) |
| 11x3 | 45.8% | 37.7% | 14.6% | 22.0% | [PNG](plots/11x3_comparison.png), [PDF](plots/11x3_comparison.pdf) |
| 11x38SF | 45.9% | 17.3% | 8.6% | 8.4% | [PNG](plots/11x38SF_comparison.png), [PDF](plots/11x38SF_comparison.pdf) |
| 11x4 | 41.1% | 34.8% | 13.3% | 19.5% | [PNG](plots/11x4_comparison.png), [PDF](plots/11x4_comparison.pdf) |
| 11x47SF | 62.2% | 28.1% | 1.7% | 3.7% | [PNG](plots/11x47SF_comparison.png), [PDF](plots/11x47SF_comparison.pdf) |
| 11x5 | 53.2% | 39.8% | 18.9% | 20.6% | [PNG](plots/11x5_comparison.png), [PDF](plots/11x5_comparison.pdf) |
| 11x55E | 11.4% | 6.8% | 11.4% | 6.8% | [PNG](plots/11x55E_comparison.png), [PDF](plots/11x55E_comparison.pdf) |
| 11x6 | 50.6% | 39.6% | 17.2% | 20.7% | [PNG](plots/11x6_comparison.png), [PDF](plots/11x6_comparison.pdf) |
| 11x7 | 39.0% | 32.0% | 17.2% | 18.6% | [PNG](plots/11x7_comparison.png), [PDF](plots/11x7_comparison.pdf) |
| 11x7E | 20.2% | 12.0% | 11.3% | 3.3% | [PNG](plots/11x7E_comparison.png), [PDF](plots/11x7E_comparison.pdf) |
| 11x7SF | 53.1% | 28.7% | 1.1% | 4.4% | [PNG](plots/11x7SF_comparison.png), [PDF](plots/11x7SF_comparison.pdf) |
| 11x8 | 24.6% | 21.1% | 17.1% | 14.1% | [PNG](plots/11x8_comparison.png), [PDF](plots/11x8_comparison.pdf) |
| 11x85E | 7.7% | 5.4% | 8.9% | 10.3% | [PNG](plots/11x85E_comparison.png), [PDF](plots/11x85E_comparison.pdf) |
| 11x8E | 8.8% | 5.3% | 10.0% | 6.8% | [PNG](plots/11x8E_comparison.png), [PDF](plots/11x8E_comparison.pdf) |
| 11x9 | 25.0% | 21.3% | 17.6% | 21.6% | [PNG](plots/11x9_comparison.png), [PDF](plots/11x9_comparison.pdf) |
| 14x12E | 8.9% | 5.0% | 20.2% | 21.3% | [PNG](plots/14x12E_comparison.png), [PDF](plots/14x12E_comparison.pdf) |
| 14x13 | 8.6% | 11.1% | 21.8% | 26.4% | [PNG](plots/14x13_comparison.png), [PDF](plots/14x13_comparison.pdf) |
| 17x12E | 15.8% | 13.5% | 5.8% | 24.5% | [PNG](plots/17x12E_comparison.png), [PDF](plots/17x12E_comparison.pdf) |
| 19x12E | 13.1% | 12.3% | 5.0% | 11.1% | [PNG](plots/19x12E_comparison.png), [PDF](plots/19x12E_comparison.pdf) |
| 7x6 | 38.9% | 28.6% | 21.2% | 15.8% | [PNG](plots/7x6_comparison.png), [PDF](plots/7x6_comparison.pdf) |
| 7x9 | 35.0% | 24.3% | 27.9% | 19.7% | [PNG](plots/7x9_comparison.png), [PDF](plots/7x9_comparison.pdf) |
| 8x10 | 34.0% | 34.1% | 31.4% | 28.0% | [PNG](plots/8x10_comparison.png), [PDF](plots/8x10_comparison.pdf) |
| 8x38SF | 48.6% | 33.6% | 2.5% | 6.4% | [PNG](plots/8x38SF_comparison.png), [PDF](plots/8x38SF_comparison.pdf) |
| 8x4 | 51.1% | 33.6% | 25.6% | 17.0% | [PNG](plots/8x4_comparison.png), [PDF](plots/8x4_comparison.pdf) |
| 8x4E | 44.1% | 23.9% | 9.1% | 4.1% | [PNG](plots/8x4E_comparison.png), [PDF](plots/8x4E_comparison.pdf) |
| 8x5 | 41.2% | 31.6% | 25.0% | 17.5% | [PNG](plots/8x5_comparison.png), [PDF](plots/8x5_comparison.pdf) |
| 8x6 | 42.7% | 34.5% | 27.3% | 19.6% | [PNG](plots/8x6_comparison.png), [PDF](plots/8x6_comparison.pdf) |
| 8x6E | 38.5% | 27.0% | 8.1% | 15.5% | [PNG](plots/8x6E_comparison.png), [PDF](plots/8x6E_comparison.pdf) |
| 8x6SF | 35.4% | 19.1% | 6.9% | 5.0% | [PNG](plots/8x6SF_comparison.png), [PDF](plots/8x6SF_comparison.pdf) |
| 8x7 | 32.2% | 22.9% | 25.5% | 15.1% | [PNG](plots/8x7_comparison.png), [PDF](plots/8x7_comparison.pdf) |
| 8x8 | 41.9% | 34.4% | 27.7% | 26.9% | [PNG](plots/8x8_comparison.png), [PDF](plots/8x8_comparison.pdf) |
| 8x8E | 24.3% | 21.1% | 29.1% | 27.3% | [PNG](plots/8x8E_comparison.png), [PDF](plots/8x8E_comparison.pdf) |
| 8x9 | 37.3% | 37.6% | 26.6% | 28.3% | [PNG](plots/8x9_comparison.png), [PDF](plots/8x9_comparison.pdf) |
| 9x10 | 16.7% | 12.5% | 34.6% | 16.4% | [PNG](plots/9x10_comparison.png), [PDF](plots/9x10_comparison.pdf) |
| 9x38SF | 48.9% | 32.7% | 6.8% | 8.8% | [PNG](plots/9x38SF_comparison.png), [PDF](plots/9x38SF_comparison.pdf) |
| 9x45E | 22.4% | 11.7% | 10.8% | 5.4% | [PNG](plots/9x45E_comparison.png), [PDF](plots/9x45E_comparison.pdf) |
| 9x47SF | 28.2% | 21.0% | 4.0% | 1.3% | [PNG](plots/9x47SF_comparison.png), [PDF](plots/9x47SF_comparison.pdf) |
| 9x6 | 40.2% | 30.5% | 22.2% | 18.3% | [PNG](plots/9x6_comparison.png), [PDF](plots/9x6_comparison.pdf) |
| 9x6E | 15.7% | 10.2% | 10.1% | 4.9% | [PNG](plots/9x6E_comparison.png), [PDF](plots/9x6E_comparison.pdf) |
| 9x6SF | 47.0% | 25.7% | 4.3% | 5.6% | [PNG](plots/9x6SF_comparison.png), [PDF](plots/9x6SF_comparison.pdf) |
| 9x7 | 25.9% | 17.6% | 20.0% | 11.7% | [PNG](plots/9x7_comparison.png), [PDF](plots/9x7_comparison.pdf) |
| 9x75E | 21.4% | 15.2% | 15.0% | 18.3% | [PNG](plots/9x75E_comparison.png), [PDF](plots/9x75E_comparison.pdf) |
| 9x75SF | 38.5% | 20.9% | 8.5% | 12.1% | [PNG](plots/9x75SF_comparison.png), [PDF](plots/9x75SF_comparison.pdf) |
| 9x8 | 17.9% | 17.8% | 23.0% | 21.4% | [PNG](plots/9x8_comparison.png), [PDF](plots/9x8_comparison.pdf) |
| 9x9 | 18.2% | 21.5% | 26.2% | 25.1% | [PNG](plots/9x9_comparison.png), [PDF](plots/9x9_comparison.pdf) |
| 9x9E | 13.6% | 11.1% | 31.0% | 23.3% | [PNG](plots/9x9E_comparison.png), [PDF](plots/9x9E_comparison.pdf) |

Full numerical results: `comparison.csv`; per-propeller metrics: `metrics.csv`; per-file/RPM metrics: `series_metrics.csv`; solver and source metadata: `metadata.json`.

Reproduce with `MPLCONFIGDIR=/tmp/lfprop-mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python validation/bemt_uiuc_latest.py`, then `.venv/bin/python validation/summarize_uiuc_latest.py`. Existing per-propeller result files are reused; remove those files to recompute after a solver/geometry change.
