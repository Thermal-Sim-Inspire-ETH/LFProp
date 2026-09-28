# TBL-noise validation status

Validation date: 2026-09-24.

## External references

- Brooks, Pope, and Marcolini, *Airfoil Self-Noise and Prediction*,
  [NASA RP-1218](https://ntrs.nasa.gov/citations/19890016302).
- [UCI Airfoil Self-Noise dataset](https://archive.ics.uci.edu/dataset/291/airfoil+self+noise),
  1,503 measurements derived from the NASA NACA 0012 tests.
- Roger and Moreau, *Back-scattering correction and further extensions of
  Amiet's trailing-edge noise model. Part I: theory*, JSV 286 (2005), 477--506.
- [OpenFAST AeroDyn-AeroAcoustics](https://openfast.readthedocs.io/en/dev/source/user/aerodyn-aeroacoustics/02-noise-models.html),
  used as an independent public implementation reference for BPM.

## Numerical experiment

`aeroacoustic_naca0012_validation.py` selects all 329 zero-incidence records
from the UCI/NASA dataset and applies the NASA RP-1218 scaling

```text
scaled SPL_1/3 = SPL_1/3 - 10 log10(M^5 delta* L / r_e^2).
```

At zero incidence, the measured suction-side displacement thickness can be
used on both faces. Thus BPM requires no unmeasured boundary-layer quantity.
Amiet needs wall shear, which UCI does not distribute. The comparison uses the
turbulent flat-plate correlation `Cf=0.0592 Re^(-1/5)`, so its errors measure
both closure and acoustic-model error.

| Model | Samples | RMSE (dB) | MAE (dB) | Bias (dB) | Interpretation |
|---|---:|---:|---:|---:|---|
| BPM | 329 | 4.151 | 2.342 | -1.606 | Direct experimental validation |
| Amiet | 329 | 7.896 | 6.937 | +6.931 | Closure-dependent comparison |

The BPM scalar kernel also agrees with an independent transcription of the
NASA/OpenFAST correlations to a relative error of `1.9e-15` at a nontrivial
test point.

## Equation-level checks

- The Amiet transfer function includes the Roger--Moreau `I1` and finite-chord
  leading-edge back-scattering correction `I2`. Its Fresnel building blocks
  and limiting cases are tested, but no maintained public implementation with
  matching conventions was found for code-to-code comparison.

## Conclusion

BPM is independently and experimentally validated for the NACA 0012 domain.
The Amiet equations are implemented consistently with the cited formulation,
but the complete LFProp prediction remains closure-dependent because the
public dataset does not contain wall shear. Fitting an offset to the NASA data
would conceal that missing input and is not justified.

Artifacts:

- `Figures/naca0012_tbl_validation.png`
- `Figures/naca0012_tbl_validation_metrics.csv`
