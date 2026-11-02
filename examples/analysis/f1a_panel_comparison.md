Use `F1APanel` alongside the existing compact model:

```python
from LFProp.Analyze import F1A, F1APanel

compact = F1A(propeller, bemt)
panel = F1APanel(propeller, bemt, panels_per_side=32)
for model in (compact, panel):
    model.run(observers, propeller.simulation.duration, observer_batch_size=1)
# Both expose p_m, p_d, p_tot, frequencies, spl, ospl and oaspl.
```

`F1APanel` subclasses F1A. It uses the existing pressure provider from structural
analysis and the existing loading kernel, exact rigid-body rotation, retarded-time
interpolation, observer batching and spectral processing. Only source preparation
and the surface thickness integral are new. The surface thickness equation is
Farassat's equation 67 in [NASA/TM-2007-214853](https://ntrs.nasa.gov/citations/20070010579).
The candidate batch API also accepts panel models, using the scalar runner for
their surface thickness calculation.

Each active radial station becomes a strip with cosine-spaced chordwise panels
on both surfaces and a closing panel at a blunt trailing edge. The source lies
at each panel centroid. Pressures come from the existing NeuralFoil estimate
`q * (1 - (ue/vinf)**2)`, interpolated in x/c with constant endpoint extension.
Panel forces follow the existing BEMT F1A force-on-blade sign convention.
They are not rescaled to reproduce BEMT lift and drag. Optional `pressure` and
`pressure_x` inputs accept frozen dimensional pressure in the shared structural
format `(all stations, upper/lower, x)`.

This resolves chordwise pressure, finite thickness and acoustic phase differences.
It remains a steady strip approximation: radial end caps, spanwise surface slopes,
viscous traction and unsteady pressure fluctuations are omitted. Collective pitch
must currently be zero and surface motion must remain subsonic. Higher spatial
resolution alone does not establish improved experimental accuracy.

Reproduce the figures and NumPy data with:

```sh
MPLCONFIGDIR=/tmp/mpl .venv/bin/python examples/analysis/plot_f1a_panel_comparison.py
```

The example uses APC 10x7E at 7000 RPM in static conditions, four rotations
with 1440 samples per revolution and 19 observers at 1.88 m.
Use `--rotations` and `--steps` to change the main time grid;
`--skip-temporal-check` omits the additional temporal convergence study.
`--plot-only` redraws existing NumPy/JSON results without running the solvers. It compares 8, 16 and 32 panels per side.
The maximum overall-level changes away from the axial cancellation nulls are
0.907 dB (8 to 16) and 0.205 dB (16 to 32). Integrated axial force per blade is
3.993 N for compact BEMT loading and 4.061 N for panel pressure loading; the
corresponding tangential components are -0.901 N and -0.936 N. Thus the comparison
includes both source-distribution effects and pressure-integrated load differences.
Axial nulls are dominated by floating-point cancellation and are excluded from
refinement statistics and the level-difference curve.

![Richtcharakteristik und Spektrum: kompakte F1A und Oberflächenpaneele bei 7000 min⁻¹.](plots/f1a_panel_directivity_spectrum.png)

![Schalldruckverlauf bei 30° und Pegeldifferenz zwischen Oberflächenpaneelen und kompakter F1A.](plots/f1a_panel_pressure_difference.png)

Both figures are also exported as PDF. `plots/f1a_panel_comparison.npz` stores
angles, frequency bins, spectra, overall levels, pressure histories, observer
times, panel counts and the source/observer time-grid settings.

The temporal study compares the compact and 32-panel formulations at −30°,
+30° and +70°. It includes 1 × 360, 1 × 1440, 4 × 720, 4 × 1440 and
4 × 2880 (rotations × samples per revolution). The one-rotation 1440 case
isolates rotation-count effects, while the four-rotation cases check timestep
refinement. Overall levels and nearest-bin levels of the solver's default padded spectrum
are saved in `plots/f1a_panel_temporal_convergence.json`. The latter are explicitly
named `nearest_padded_bin_spl_db`: individual padded-bin levels depend on record
length and are not suitable for comparing absolute tonal levels across durations.

The harmonic comparison figure instead uses the native, unpadded FFT of the
saved pressure histories. Complete rotor revolutions put every blade-passing
harmonic exactly on a native FFT bin, avoiding record-length-dependent padding
and nearest-bin effects.

At the three checked angles, increasing from 1440 to 2880 samples per revolution
changes the overall level by at most 0.000039 dB and the panel-minus-compact
difference by at most 0.000008 dB. Increasing from one to four rotations at
1440 samples per revolution changes overall levels by less than 0.000008 dB.
These checks establish temporal convergence for overall levels at the selected
angles; they do not establish spatial or aerodynamic accuracy.

For the main four-rotation, 1440-step comparison:

| Winkel | Kompakte F1A [dB] | 32 Paneele je Seite [dB] | Differenz [dB] |
| --- | ---: | ---: | ---: |
| −30° | 67.008 | 67.257 | +0.249 |
| +30° | 57.256 | 57.874 | +0.618 |
| +70° | 31.247 | 27.948 | −3.298 |

At +30°, panel-minus-compact native harmonic differences are +0.614, +1.430
and +1.893 dB at the first three blade-passing harmonics. The maximum overall
level over the full observer arc is 67.434 dB for compact F1A and 67.719 dB for
the 32-panel formulation.

![Zeitliche Konvergenz: Formulierungsunterschied und Abweichung vom feinsten Zeitgitter.](plots/f1a_panel_temporal_convergence.png)
