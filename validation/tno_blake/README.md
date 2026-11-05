# APC 10×7E: Amiet–Chase–Howe / Amiet–TNO–Blake

This exploratory comparison uses actual radial airfoil sections from
`Data/10x7E.pkl`, at 7000 RPM and zero freestream velocity. Both source closures
feed the same existing LFProp stationary Roger–Moreau strip radiation kernel.
It does **not** predict complete rotating-rotor noise, and contains no F1A noise.
The observer is 1 m normal to the local trailing edge; each section retains its
actual chord and radial strip width. Frequency integration covers 100–10000 Hz.

Run from the repository root:

```bash
MPLCONFIGDIR=/tmp/lfprop-mpl .venv/bin/python validation/tno_blake/compare_sections.py
```

`--geometry`, `--rpm`, `--v-inf` and `--output` support other blade geometries
and operating points. The four selected stations are the nearest aerodynamic
stations to r/R=0.35, 0.60, 0.80, 0.95. Selected profiles are not replaced by
NACA approximations. NeuralFoil internally uses its normal airfoil fit.

## Shared aerodynamic inputs

BEMT with NeuralFoil `small`, n_crit=9, upper/lower trips at x/c=0.05.
Both models use the exact same near-trailing-edge displacement thickness,
momentum thickness, edge speed, and reconstructed wall shear already consumed
by LFProp Amiet. These are NeuralFoil-derived quantities, **not XFOIL results**.
LFProp evaluates the boundary-layer state at x/c=0.984375. The additional
pressure gradient is a quadratic fit to pressure at the same last five
NeuralFoil stations, evaluated at the last station and divided by local chord.
Pressure is inferred with the existing provider's p-p_inf=q*(1-(Ue/Uinf)^2).

The existing Amiet face-validity mask is preserved. At this operating point,
34 of 92 aerodynamic blade faces pass; all four selected upper faces fail.
A missing face is never silently treated as a prediction of zero physical noise.

## TNO–Blake reconstruction and departures from the paper

Reference: Kou et al., *Aeroacoustic airfoil shape optimization enhanced by
autoencoders*, published DOI [10.1016/j.eswa.2023.119513](https://doi.org/10.1016/j.eswa.2023.119513).
The implementation follows the accessible [author manuscript, Appendix A,
equations 14–20](https://arxiv.org/html/2210.00101#A1): Drela layer thickness,
log-law plus Coles wake, Alfredsson turbulence-intensity fit, mixing-length
scale, anisotropic von Kármán spectrum, and integration across the layer.
It is an exploratory standalone implementation, not a validated production solver
or an exact replication of the paper's XFOIL workflow.

Explicit conventions and regularizations:

- The pressure-gradient parameter uses dimensional `delta_star*dp/dx/tau_w`.
  Substituting a dimensionless Cp derivative directly into that expression would
  be dimensionally inconsistent; the manuscript's printed expression is ambiguous.
- Viscous and log laws join at their continuous intersection (y+ approximately 11),
  rather than the manuscript's discontinuous join at y+=5. No delta-function
  derivative is inserted at that join.
- The main pressure-gradient reconstruction uses Pi=0.8*(beta+0.5)**0.75.
  Invalid fractional powers, edge-speed overshoots, and non-positive reconstructed
  speeds or shear are rejected and recorded in `summary.csv`.
- A separately labelled **edge-matched sensitivity variant** instead infers Pi
  from U(delta)=Ue. It retains the same tau_w and Drela thickness, but does not
  enforce agreement with the input displacement or momentum thickness. Its
  reconstructed displacement-thickness ratio is exported; it is not a substitute
  for successful reconstruction using the paper's pressure-gradient prescription.
- Local turbulence convection is Uc(y)=0.8 U(y). The far-field transfer uses the
  same Uc=0.8 Ue for both models, so only the source closure changes. A 0.6 U(y)
  source-convection sensitivity is exported separately.
- Both closures use the existing correlation-length convention 1.6*Uc/omega.
  This holds the transfer/correlation assumptions fixed, rather than switching
  to the manuscript's Corcos constant 1.4 and mean convection 0.6 Uinf.
- Equation 15's single-point angular-frequency spectrum is treated as the same
  native Phi_pp used by LFProp. The shared conversions are Sqq=l_r*Phi_pp/pi and
  physical one-sided observer PSD=8*pi*S_BB. Absolute TNO–Blake normalization
  has not been checked against an independent implementation or measurements;
  these levels must not be interpreted as independently validated accuracy.

## Results

Only lower-face levels are shown below, for stationary individual strips.
All quantities are A-weighted levels integrated over 100–10000 Hz, at 1 m.

| r/R | Chase–Howe, dBA | TNO–Blake, edge-matched sensitivity, dBA | Difference, dB |
|---|---:|---:|---:|
| 0.340 | 24.07 | 19.34 | -4.73 |
| 0.608 | 38.05 | 21.71 | -16.35 |
| 0.804 | 40.70 | 19.47 | -21.22 |
| 0.949 | 39.05 | rejected | — |

The pressure-gradient reconstruction gives **no admissible profiles** on the
four selected lower faces. At r/R=0.340 and 0.608, beta is -1.627 and -0.612,
so beta+0.5 is negative. At r/R=0.804 and 0.949 the reconstructed edge speed is
1.253 and 1.375 times its input value. The edge-matched variant also fails at
r/R=0.949 because it produces non-positive shear.

Even the three edge-matched sensitivity profiles reconstruct displacement
thicknesses of approximately 1.181, 0.566 and 0.477 times the input value.
Their differences from Chase–Howe therefore reflect substantial profile-closure
uncertainty, not a demonstrated correction to LFProp noise predictions.
Changing local source-convection ratio from 0.8 to 0.6 changes their integrated
levels by +3.78, +4.67 and +4.86 dB, respectively.

The useful finding is that the paper's reconstruction cannot be transferred
blindly to arbitrary APC blade sections at this static operating point.
Reliable quantitative model assessment needs consistent attached turbulent
boundary-layer profiles and independent spectral validation. The reported
sensitivity levels do not establish that TNO–Blake is quieter or more accurate.

## Verification and artifacts

The script checks finite positive spectra and existing kernel input contracts.
Doubling wall-normal nodes from 1024 to 2048 changes the accepted TNO–Blake
spectra by at most 0.022 dB over 100–10000 Hz. This checks quadrature convergence,
not closure accuracy. Independent numerical checks also passed for density-squared
source scaling (at fixed kinematics and kinematic viscosity) and linear acoustic
transfer scaling, to relative tolerance 1e-12. Ruff check and format pass.

- `results/section_spectra.png` and `.pdf`: unweighted spectral levels;
  dashed curves are the edge-matched sensitivity, not paper-reproduction results.
- `results/summary.csv`: levels, inputs, profile diagnostics and rejection reasons.
- `results/spectra.csv`: full single-point and far-field spectra.
- `results/checks.json`: operating point and numerical/convection checks.

No production acoustic models or optimization defaults are changed.

## Repeat with direct XFOIL boundary-layer data

Run:

```bash
MPLCONFIGDIR=/tmp/lfprop-mpl .venv/bin/python validation/tno_blake/compare_xfoil.py
```

Use `--reuse` to postprocess saved runs without invoking XFOIL again. The
executable and floating-point trap shim are configurable through `--xfoil` and
`--preload`; their defaults are the existing local XFOIL 6.99 installation
used by the other repository validations. The shim only disables the packaged
build's floating-point traps. All raw coordinates, commands, logs, converged
polar rows, surface Cp, and boundary-layer dumps are retained in
`xfoil_results/sectionXX/`.

The XFOIL repeat uses the **same sections (15, 26, 34, 40), angles of attack,
actual local Reynolds and Mach numbers** from the original 7000 RPM static
BEMT solution. It uses the original stored airfoil coordinates, XFOIL's default
160-node re-paneling, Ncrit=9, trips at x/c=0.05 on both faces, 400 iterations,
VACC=0, and continuation in alpha before the exact target. This holds section
operating conditions fixed; it does not recompute BEMT induction using XFOIL
polars. Nor does XFOIL provide resolved turbulence profiles across the layer:
the same TNO–Blake profile reconstructions remain necessary.

All four exact target solutions were saved to XFOIL polar files (not inferred
from the existence of a dump). The polar parser accepts the nine-column XFOIL
format. Surface extraction excludes wake points, interpolates at x/c=0.984375,
and uses dimensional displacement/momentum thicknesses and wall shear. The
pressure-gradient fit uses the surface Cp samples in 0.859375<=x/c<=0.984375.
XFOIL defines Cf using freestream dynamic pressure, so
`tau_w=0.5*rho*U_relative**2*Cf_XFOIL`; using Ue there would be incorrect.
The edge-based Cf for attached-flow screening is Cf_XFOIL/(Ue/U_relative)^2.

All upper faces have negative near-TE Cf and shape factors between 4.96 and
14.59, so they are excluded as separated. Convergence alone does not establish
accuracy of XFOIL's separated-flow solution, especially at the inner section's
21.2° angle of attack and Re about 50400.

Lower-face stationary-strip results, 1 m, 100–10000 Hz:

| r/R | Chase–Howe with XFOIL, dBA | XFOIL minus NeuralFoil, dB | TNO–Blake edge-matched sensitivity with XFOIL, dBA |
|---|---:|---:|---:|
| 0.340 | 33.06 | +8.99 | rejected |
| 0.608 | 37.69 | -0.36 | 21.57 |
| 0.804 | 38.88 | -1.81 | 21.41 |
| 0.949 | 36.11 | -2.95 | 16.74 |

The **pressure-gradient reconstruction still fails at all four lower faces**:
beta values are -0.678, -0.843, -0.759 and -0.764. Consequently beta+0.5 is
negative, outside the real domain of the fractional-power wake expression.
This is a domain limitation of the specific reconstruction used here, not a
failure of the general TNO–Blake theory or proof that no alternative physical
profile reconstruction could work.

The edge-matched sensitivity variant fails at r/R=0.340 due to non-positive
reconstructed shear. At the other three sections, reconstructed displacement
thicknesses are only 0.593, 0.637 and 0.625 times their XFOIL input values.
Their large source-level differences therefore remain unsuitable as evidence
of improved prediction accuracy. The absolute-normalization caveat above
continues to apply. Doubling wall-normal quadrature nodes changes these spectra
by at most 0.036 dB, which checks integration accuracy only.

Outputs: `xfoil_results/section_spectra.png`, `.pdf`, `summary.csv`, `spectra.csv`,
`runs.json`, and `checks.json`. Two focused tests pass for nine-column polar
parsing and dimensional surface extraction, including freestream-based wall
shear and exclusion of wake rows. Run them with:

```bash
MPLCONFIGDIR=/tmp/lfprop-mpl .venv/bin/python -m pytest -q validation/tno_blake/test_xfoil_comparison.py
```
