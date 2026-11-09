# APC decoding exploration: 10x7E

Seventeen alternatives were evaluated without changing the production dictionary or external parsers. The strongest improvement is to constrain the *distribution* of thickness, not just its peak. Smooth thickness-shape correction plus a small camber correction can reproduce the section area and centroids while predicting the independently withheld ZHIGH considerably better.

## What the remaining errors imply

At r=4.5059 in, PE0 requires area/(chord*max-thickness) = 0.7971, versus approximately 0.6836 for the stored APC12 profile. Multiplying thickness by a constant leaves this ratio unchanged. No thickness scale alone can match both fields. The PE0-inferred chordwise centroid there is x/c=0.4575, versus 0.4207 in the stored profile, so more thickness/area is needed aft. The locally inferred camber centroid is 0.03188 chord versus 0.03100 in the original: much of the global CGZ discrepancy is caused by the chordwise centroid through twist, rather than by a large missing vertical offset.

Changing raw-profile blending to common-x interpolation makes only a small area improvement and does not improve ZHIGH or centroids. Normalizing each base profile to unit thickness before blending performs worse on centroids. Multiplying all ordinates to enforce thickness also scales camber and is particularly poor near the thin E63 template (up to 3.88x scaling). Matching section area alone conflicts with the reported maximum thickness. Anchoring the section directly to CGY/CGZ removes those discrepancies by construction, but moves the PE0 LE sweep/rake datums and makes ZHIGH worse. Scaling camber to fit CGZ alone also worsens ZHIGH and CGY. These are not good general fixes.

## Best reconstruction families

For each section, express the profile as mean camber m(x) and full thickness t(x). Keep x, chord, twist, sweep and rake fixed. Set the peak full thickness to the table ratio. Correct the thickness distribution with

    t_new(x) = C * t_old(x) * exp(k*(x - 0.5) + h*4*x*(1-x))

where C enforces the PE0 thickness ratio, and k/h are fitted to CROSS-SECTION and the chordwise component of the reported centroid. The exponential multiplier stays positive and smooth, and retains the source LE/TE asymptotic exponents. It can alter the nose radius and finite TE gap; it is not a guarantee of an exact manufactured airfoil or monotonic curvature.

Invert the chord transform with A=SWEEP-CGY and B=CGZ-RAKE:

    x_CG/c = (A*cos(twist) - B*sin(twist))/chord
    y_CG/c = (A*sin(twist) + B*cos(twist))/chord

Then either scale m(x) to match y_CG/c, or add a camber bump a*4*x*(1-x). The latter preserves the sampled LE ordinate and TE midpoint and is the preferable candidate when preserving those endpoints matters. Neither method changes thickness or section area. The centroid assumes homogeneous material, as in the earlier polygon audit.

A power-law thickness correction, t_new proportional to (t_old/max(t_old))**p * exp(k*(x-0.5)), also fits the constraints, but changes LE/TE exponents. It is less attractive than the smooth multiplier and has larger ZHIGH errors. A single global exponent/skew pair also fails to reproduce the radial variation well. The local smooth coefficients vary continuously: approximately k=0.356, h=0.469 at r=1.10 in and k=0.762, h=-0.519 at r=4.5059 in.

Area and both centroid components are **fit constraints**, so tiny residuals there are not independent validation. ZHIGH is never fitted. The PE0 table does not uniquely specify a contour: several shapes can share these moments. Only the dimensionally tabulated thickness ratio, not rounded MAX-THICK/chord, sets peak thickness; the resulting sub-micron thickness RMSE is table rounding.

## Results outside the root transition

These RMSEs cover 40 stations with 1.10 <= r < 5.00 in (r/R >= 0.22), not the earlier r > HUBRAD mask. Root and tip are excluded from fitting. All candidates use the same 1001-point cosine x grid (2001 contour coordinates), except the unmodified-production comparisons in the earlier study.

| Method | Thickness RMSE (mm) | Area RMSE (mm²) | CGY RMSE (mm) | CGZ RMSE (mm) | ZHIGH RMSE (mm) |
|---|---:|---:|---:|---:|---:|
| current | 0.9650 | 15.3029 | 0.4363 | 0.1678 | 0.1167 |
| thickness_only | 0.0008 | 2.2310 | 0.4363 | 0.1678 | 0.1433 |
| common_x_blend | 0.0008 | 2.1665 | 0.4535 | 0.1771 | 0.1469 |
| unit_thickness_blend | 0.0008 | 2.2455 | 0.5114 | 0.2054 | 0.1515 |
| scale_all_ordinates | 0.0008 | 2.2310 | 0.5275 | 0.7120 | 0.3239 |
| area_only | 0.1798 | 0.0000 | 0.4363 | 0.1678 | 0.1164 |
| cg_anchored | 0.0008 | 2.2310 | 0.0000 | 0.0000 | 0.1929 |
| cgz_camber_scaled | 0.0008 | 2.2310 | 0.5132 | 0.0000 | 0.1606 |
| global_shape_fit | 0.0008 | 3.4248 | 0.1660 | 0.1430 | 0.1569 |
| station_area_xcg_fit | 0.0008 | 0.0000 | 0.0218 | 0.0587 | 0.0678 |
| station_area_cg_fit | 0.0008 | 0.0000 | 0.0000 | 0.0000 | 0.0490 |
| smooth_station_area_cg_fit | 0.0008 | 0.0000 | 0.0000 | 0.0000 | 0.0427 |
| smooth_interpolated_area_cg_fit | 0.0008 | 0.0405 | 0.0063 | 0.0050 | 0.0429 |
| smooth_station_area_cg_bump | 0.0008 | 0.0000 | 0.0000 | 0.0000 | 0.0464 |
| smooth_interpolated_area_cg_bump | 0.0008 | 0.0405 | 0.0063 | 0.0050 | 0.0466 |
| interpolated_area_xcg_fit | 0.0008 | 0.0453 | 0.0235 | 0.0586 | 0.0680 |
| interpolated_area_cg_fit | 0.0008 | 0.0453 | 0.0068 | 0.0055 | 0.0495 |

The smooth station fit gives ZHIGH RMSE 0.0427 mm, versus 0.1433 mm for thickness-only and 0.1167 mm for the current geometry. The endpoint-preserving camber-bump version gives 0.0464 mm. Thus matching more PE0 constraints also improves a genuinely withheld geometric property; it does not merely shift the errors into ZHIGH.

## Checks against fitting noise

Fit shape/camber parameters only at alternate outer radial stations (20 stations), then linearly interpolate them to the omitted 20 stations. All stations still use their own tabulated thickness ratios and source template profiles; held-out area and centroid data are not used in interpolation. The last omitted station uses endpoint extrapolation by holding the final training value fixed. This is validation within this propeller, not transfer validation across other APC propellers.

On these omitted stations, the smooth amplitude-scaled method gives area RMSE 0.05724 mm², CGY 0.00888 mm, CGZ 0.00710 mm, and ZHIGH 0.04225 mm. The endpoint-preserving bump version gives ZHIGH 0.04606 mm and similar area/centroid errors. Thickness-only errors on the same omitted stations are area 2.22719 mm², CGY 0.43348 mm, CGZ 0.15552 mm, ZHIGH 0.13896 mm.

The smooth full-station fit's ZHIGH RMSE is 0.04278/0.04271/0.04266 mm at 501/1001/2001 chordwise grid points. The result is stable under this refinement. All reported metrics are finite. These grid checks were run independently in /tmp; the saved primary outputs use 1001 points.

## Root/hub and volume remain a separate problem

Fitting the outer sections gives total two-blade section volume 0.661948 in³, 10.64% below the stated PE0 total 0.740747 in³. Outer volume (1.10 to 5.00 in) is 0.421936 in³ versus the PE0 table integral 0.421936 in³. Root-region volume (0 to 1.10 in) is 0.240012 versus 0.299409 in³: a 0.059397 in³ shortfall. The remaining 0.019402 in³ is the existing difference between the PE0 table integral and stated total. This isolates the remaining section-integral error to the root transition.

The source root blend remains thickness-only in all inverse fits. Several root rows require area/(chord*max-thickness)>1, so a normalized, single-valued conventional airfoil bounded by that chord cannot satisfy the reported constraints simultaneously. The hub/transition solid may extend beyond the mold chord datums, or those table entries may use different geometry conventions. This study cannot distinguish those explanations. A root solid model or original APC contour data is needed; forcing the outer airfoils to absorb the missing volume would spoil their local agreement. Endpoint zero-area/zero-centroid rows are not valid fitting targets.

## BEMT sensitivity, not aerodynamic validation

The existing production CPU BEMT was run at 7000 RPM, J=0,0.4,0.6, with separate caches, freshly computed xxxlarge NeuralFoil polars, default air and corrections, and no boundary-layer output. All 46 active sections solved for all nine cases. The thickness-only and fitted candidates share the same cosine grid, avoiding the earlier direct-comparison sampling difference. The fitted root remains the same thickness-only root.

| Method | J | Thrust (N) | Shaft power (W) |
|---|---:|---:|---:|
| thickness_only | 0.0 | 8.38445 | 101.804 |
| thickness_only | 0.4 | 5.96070 | 111.466 |
| thickness_only | 0.6 | 3.14399 | 76.866 |
| smooth_station_area_cg_fit | 0.0 | 8.47871 | 104.704 |
| smooth_station_area_cg_fit | 0.4 | 5.36325 | 101.398 |
| smooth_station_area_cg_fit | 0.6 | 2.26676 | 61.708 |
| smooth_interpolated_area_cg_fit | 0.0 | 8.47034 | 104.567 |
| smooth_interpolated_area_cg_fit | 0.4 | 5.35798 | 101.316 |
| smooth_interpolated_area_cg_fit | 0.6 | 2.26604 | 61.644 |

The full-station smooth fit is +1.12% thrust and +2.85% power in hover relative to this thickness-only control. At J=0.6, thrust is -27.90% and power -19.72%. Interpolated and full-station fitted shapes give closely similar performance. Better agreement with geometric summaries therefore does not establish better aerodynamic accuracy. The fitted shape family needs comparison to measured section contours and/or measured propeller performance before adoption. No new BEMT claim is made for the camber-bump candidate, which was not run here.

## Recommended decoder changes

1. Retain thickness ratio, MAX-THICK, CROSS-SECTION, ZHIGH, CGY/CGZ, HUBTRA, source/version and unit metadata when decoding. The current fixed-key normalization drops unsupported metadata, so a production implementation must deliberately preserve these constraints.
2. Blend upper/lower surfaces on common chordwise locations with explicit winding and TE handling, rather than unrelated arc-length point indices. Treat this as a representation correction; it does not solve the major moment differences by itself.
3. Enforce thickness ratio and add an optional smooth moment-constrained reconstruction outside HUBTRA, retaining PE0 chord/twist/sweep/rake. Prefer the camber-bump correction when retaining existing contour endpoints is required. Check ZHIGH independently, rather than fitting every available scalar without a held-out check.
4. Model the root/hub transition as a solid with its own conventions and constraints. Do not apply incompatible normalized-airfoil constraints there or use zero-area endpoint centroids.
5. Standardize analysis sampling, retain raw and reconstructed geometry separately, and validate on other APC propellers plus performance measurements before making the inverse model a default.

The original Data/10x7E.pkl and external parsers were not edited. Saved candidate dictionaries are experimental reconstructions, not recovered APC manufacturing contours.

## Files and reproduction

Run from the repository root:

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python validation/apc_pe0_geometry/decoding_study/explore.py
MPLCONFIGDIR=/tmp/lfprop-mpl .venv/bin/python validation/apc_pe0_geometry/decoding_study/plot.py
MPLCONFIGDIR=/tmp/lfprop-mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python validation/apc_pe0_geometry/decoding_study/check_bemt.py
```

`explore.py --data /path/to/propgen` selects another checkout containing the source APC Data and Base Airfoils directories. The script currently studies 10x7E specifically. `summary.csv` includes separate physical-hub-exposed, root-transition, outer and held-out masks; `sections.csv` gives all section metrics. `fit_parameters.csv` and `smooth_fit_parameters.csv` record reconstruction parameters. `settings.json` identifies training/omitted stations; `volume_regions.json` separates root and outer volumes. Candidate pickle filenames identify the reconstruction method. PNG/PDF plots use the repository's SciencePlots/no-LaTeX, 12-pt, Set1 and German-label conventions.

An independent closed-polygon audit of the saved full-fit, camber-bump and interpolated candidates agrees with the integration-based area/ZHIGH metrics to floating-point precision. Maximum centroid differences between the two integration methods are approximately 2.01e-7 in (0.0000051 mm), negligible at the reported precision; see `polygon_crosscheck.csv`. Maximum thickness is the maximum of the piecewise-linear thickness field at vertices; a separate dense-grid scan can miss that vertex by up to 3.85e-7 chord units. The experiment does not yet smooth the root-to-fitted-section join or constrain TE gap separately; those are additional requirements for a production solid reconstruction.
