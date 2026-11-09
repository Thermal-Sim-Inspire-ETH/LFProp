# APC 10x7E PE0 geometry audit

Run `.venv/bin/python validation/apc_pe0_geometry/audit.py --pe0 /path/to/10x7E-PERF.PE0` from the repository root. Outputs are `sections.csv`, `summary.json`, and a separate experimental `10x7E_thickness_scaled.pkl`. The production dictionary is unchanged. This study evaluates geometry, not aerodynamic or acoustic performance.

## Translation

Reference: local PropKit `data/propgen/APC Data/10x7E-PERF.PE0`, v2025-1001, simulation date 2026-02-24. All 51 stored radial stations, chords, twists, sweeps, and rakes match its table exactly after inch-to-metre conversion. The dictionary has two blades, 5-inch tip radius and 0.4-inch hub radius, also matching PE0.

The external source parsers `/home/dpusino/PropGen/src/PropGen/Utils/APCParser.py` and `/home/dpusino/PropKit/src/propkit/generate/utils/APCParser.py` map columns 0/1/8/5/6 to r/chord/twist/sweep/rake. `_build_station_airfoils` uses only the first MAX-THICK divided by first chord to construct an ellipse, then pointwise blends the ellipse into E63 and E63 into APC12. It does not apply column 7 (THICKNESS RATIO), despite the PE0 instruction “AIRFOILS ARE SCALED BASED ON THICKNESS RATIO IN TABLE ABOVE.” It also does not constrain section area, ZHIGH or centroids. The source parsers are outside this repository; this audit does not establish the historical provenance of the pickle, but verifies the dimensional mapping and audits its actual profiles.

`src/LFProp/geometry.py` normalization copies stored profiles; it does not apply PE0 thickness ratios. Its separate 2%-chord trailing-edge helper is a different operation and is not invoked by normal Propeller initialization. No trailing-edge modification was applied in this experiment.

## Experiment and definitions

At every station (including the hub and tip), split the stored polygon into upper/lower piecewise-linear surfaces at its leading edge. Preserve their mean m(x), and replace y_upper/lower with m(x) +/- s*t(x)/2, where s = PE0 thickness ratio / current maximum thickness ratio. A shared union of the source x coordinates preserves the piecewise-linear camber exactly (maximum discrepancy 4.2e-17 chord units); the saved profiles have more points than the original 201-point profiles. Chord, twist, sweep, rake and radial stations are unchanged. Maximum thickness is measured normal to the chord at fixed x, rather than the global vertical bounding-box height.

Area and centroids use closed polygon integrals. Elevation uses z = rake - chord*x*sin(twist) + chord*y*cos(twist), consistent with the repository reconstruction. CGY uses sweep - chord*x_centroid*cos(twist) - chord*y_centroid*sin(twist), so positive direction agrees with the APC motion/sweep convention. Volume is twice the trapezoidal integral of section area over radius, including stations inside the hub, without a separately modeled hub or bore. It is a section-volume estimate, not a watertight CAD volume.

## Results

| Quantity | Current dictionary | Thickness scaled | PE0 reference |
|---|---:|---:|---:|
| Two-blade section volume (in³) | 0.496745 | 0.641708 | 0.740747 total |
| Difference from PE0 total | -32.94% | -13.37% | — |
| Maximum-thickness RMSE, r > HUBRAD (in) | 0.039437 | 0.0000319 | table MAX-THICK |
| Section-area RMSE, r > HUBRAD (in²) | 0.031419 | 0.017091 | table CROSS-SECTION |
| ZHIGH RMSE, r > HUBRAD (in) | 0.004829 | 0.005316 | table ZHIGH |
| CGY RMSE, r > HUBRAD (in) | 0.034562 | 0.034562 | table CGY |
| CGZ RMSE, r > HUBRAD (in) | 0.016645 | 0.016645 | table CGZ |

The PE0 table's own two-blade area integral is 0.721345 in³, 2.62% below its stated total. Relative to that comparable integral, current and scaled geometry are approximately 31.14% and 11.04% low. Total-volume disagreement therefore cannot all be attributed to profile reconstruction. MAX-THICK and ratio*chord differ slightly because the printed columns are rounded; the scaled maximum absolute MAX-THICK discrepancy is 0.0000872 in (0.00222 mm).

Scale factors span 0.82706–3.88120. At r=1.10 in, E63 is currently only 4.272% thick versus PE0's 16.58%; scaling multiplies thickness by 3.8812 and gives area 0.08203 versus PE0 0.08330 in². Near r=4.5059 in, current thickness is 12.006% versus PE0 9.93%, requiring 0.82706 scaling.

## Remaining inconsistencies

The root transition is not recovered by thickness alone: at r=0.44 in, scaled area is 0.09456 versus PE0 0.17170 in². At the origin, PE0 reports zero area, nonzero 0.3335-in maximum thickness and ZHIGH=0.0700 in; the reconstructed ellipse has area 0.20951 in² and ZHIGH=0.16676 in. Those zero-area endpoint entries should not be interpreted as ordinary closed profiles. The finite 0.0163-in tip chord likewise produces a tiny nonzero area where PE0 rounds to zero.

ZHIGH worsens slightly after scaling and centroids remain unchanged, as expected for uniform thickness scaling about a fixed camber line. The printed endpoint CGY/CGZ values are zero despite nonzero geometry, so their all-station errors are additionally misleading. Even excluding the physical hub, centroid differences remain. Thickness ratio is a missing constraint, but the root blending, profile shape/camber and mold-parting-line datum assumptions need further investigation before treating the result as a faithful APC solid. Production geometry has therefore not been replaced.

## CGZ follow-up: does the PE0 contradict itself?

CGZ is a section mass-centroid elevation, not the midpoint of vertical extrema. For homogeneous material it equals the area centroid. Uniform thickness scaling about the fixed camber line multiplies both area and its first moments by the same scale: neither chordwise nor vertical centroid changes. Thus the earlier CGZ discrepancy is expected to survive this experiment.

Outside HUBRAD, CGZ RMSE is 0.016645 in (0.4228 mm), identical before/after scaling. At r=1.10 in the PE0 CGZ is 0.1417 versus reconstructed 0.161018 in; at 2.5528 in, 0.0863 versus 0.092139 in; at 4.5059 in, -0.0094 versus -0.005861 in. Differences can arise from profile/camber shape, mold parting-line datum, or root/hub geometry. They are not evidence by themselves that APC's CGZ is wrong.

Invert the chord transform using A=SWEEP-CGY, B=CGZ-RAKE: x_cg/c=(A*cos(theta)-B*sin(theta))/chord; y_cg/c=(A*sin(theta)+B*cos(theta))/chord. Every interior PE0 centroid falls within x/c=0.420–0.520 and every interior CGZ is below ZHIGH. At 1.10 in the inferred centroid is (0.4230,0.04053) chord units; at 4.5059 in it is (0.4575,0.03188). Those are plausible cambered-profile centroids. This is a necessary consistency check, not proof of a full realizable geometry.

There are nevertheless limitations to treating all columns as ordinary airfoil properties. At r=0.22–0.66 in, CROSS-SECTION/(CHORD*MAX-THICK)>1, reaching 1.391 at 0.44 in. That is impossible for a conventional single-valued airfoil whose extent is bounded by the stated chord, but could reflect hub/transition material outside the mold chord datums. At r=5 in the zero-area row has CGZ=0 above ZHIGH=-0.0818 in: the centroid is undefined at zero area and evidently not a usable physical centroid. These endpoint values should be excluded from centroid validation. The section-integrated volume differs from the PE0 total by 2.62%, as noted above. The supported conclusion is that the dictionary does not fully reproduce APC geometry; CGZ alone does not establish inconsistent APC data. See `pe0_internal_checks.csv`.

## Matched BEMT comparison

Run `MPLCONFIGDIR=/tmp/lfprop-mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python validation/apc_pe0_geometry/compare_bemt.py`. Production LFProp BEMT, CPU NeuralFoil xxxlarge, default transition (n_crit=9, forced transition locations=1), default root selection and Prandtl losses; boundary-layer output disabled, optional section corrections disabled. Air: rho=1.225 kg/m³, mu=1.81e-5 Pa s, speed of sound=343 m/s. Each geometry gets its own geometry-scoped aerodynamic cache and freshly evaluated polars. RPM=4000,7000,10000; J=0,0.2,0.4,0.6,0.8. Results are model predictions, not an experimental validation of either geometry. CGZ and area/volume do not directly enter this steady BEMT load calculation; changes arise through the section airfoil polars.

At 7000 RPM:

| J | Current thrust (N) | Scaled thrust (N) | Thrust change | Current shaft power (W) | Scaled shaft power (W) |
|---|---:|---:|---:|---:|---:|
| 0.0 | 8.10505 | 8.38845 | +3.50% | 103.840 | 101.971 |
| 0.2 | 7.68562 | 7.80929 | +1.61% | 116.171 | 116.591 |
| 0.4 | 6.03451 | 5.95381 | -1.34% | 112.923 | 111.198 |
| 0.6 | 3.19096 | 3.10782 | -2.61% | 77.836 | 76.042 |
| 0.8 | -0.31195 | -0.36455 | — | 11.388 | 8.043 |

Hover thrust changes at 4000/7000/10000 RPM are +9.77%/+3.50%/+2.85%; power changes are +0.66%/-1.80%/-1.78%. At 7000 RPM, efficiency for J=0.2/0.4/0.6 changes from 0.39210/0.63343/0.72891 to 0.39697/0.63466/0.72666. At J=0.8, some points have negative thrust or torque; percentage changes there should not be interpreted as propulsion improvements.

### Sampling control

The exact camber-preserving polygon construction uses a shared union grid and more points than the original. A no-scaling control reconstructs the original piecewise-linear surfaces on exactly that grid. NeuralFoil's normalization/repaneling/Kulfan fit makes its aerodynamic prediction sensitive to that representation even though the piecewise-linear geometry is unchanged. At 7000 RPM in hover the control gives 8.13432 N and 103.227 W, versus original 8.10505 N and 103.840 W: +0.361% thrust and -0.591% power from sampling alone. Relative to the matched-sampling control, the thickness-scaled geometry changes hover thrust by +3.124% and power by -1.216%. At J=0.2/0.4/0.6 its matched-control thrust changes are +2.240%/-0.214%/-1.092%. This is material for the small forward-flight differences, so the direct current/scaled differences above should not all be attributed to thickness alone.

`bemt_performance.csv` includes current, scaled and no-scaling resampling-control cases; `bemt_changes.csv` gives direct changes, and `bemt_matched_sampling_changes.csv` isolates the thickness change on matched grids. Full section tables are saved for all cases. These comparisons do not demonstrate that the scaled geometry is more accurate aerodynamically.

Further decoder alternatives, including moment-constrained thickness distributions, independent ZHIGH checks, radial holdouts and root-volume separation, are documented in [the decoding study](decoding_study/README.md).
