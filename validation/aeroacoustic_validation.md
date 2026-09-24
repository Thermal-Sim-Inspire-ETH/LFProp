# TBL-noise validation status

Validation date: 2026-09-24.

## External references

- Brooks, Pope, and Marcolini, *Airfoil Self-Noise and Prediction*,
  [NASA RP-1218](https://ntrs.nasa.gov/citations/19890016302).
- [UCI Airfoil Self-Noise dataset](https://archive.ics.uci.edu/dataset/291/airfoil+self+noise),
  1,503 measurements derived from the NASA NACA 0012 tests.
- Fischer, Bertagnolio, and Madsen, *Improvement of TNO type trailing edge
  noise models*,
  [author manuscript](https://backend.orbit.dtu.dk/ws/files/192235286/385.Fischer2016.pdf).
- Roger and Moreau, *Back-scattering correction and further extensions of
  Amiet's trailing-edge noise model. Part I: theory*, JSV 286 (2005), 477--506.
- [OpenFAST AeroDyn-AeroAcoustics](https://openfast.readthedocs.io/en/dev/source/user/aerodyn-aeroacoustics/02-noise-models.html),
  used as an independent public implementation reference for BPM. Its TNO
  option is the older Parchen/Moriarty thin-layer model and is not a reference
  implementation of Fischer's M2I model.

## Numerical experiment

`aeroacoustic_naca0012_validation.py` selects all 329 zero-incidence records
from the UCI/NASA dataset and applies the NASA RP-1218 scaling

```text
scaled SPL_1/3 = SPL_1/3 - 10 log10(M^5 delta* L / r_e^2).
```

At zero incidence, the measured suction-side displacement thickness can be
used on both faces. Thus BPM requires no unmeasured boundary-layer quantity.
Roger--Moreau and TNO need additional inputs that UCI does not distribute. For
those two models the comparison uses `H=1.4`, the turbulent flat-plate
correlation `Cf=0.0592 Re^(-1/5)`, and LFProp's equilibrium profile
reconstruction. Their errors measure both closure and acoustic-model error.

| Model | Samples | RMSE (dB) | MAE (dB) | Bias (dB) | Interpretation |
|---|---:|---:|---:|---:|---|
| BPM | 329 | 4.151 | 2.342 | -1.606 | Direct experimental validation |
| Roger--Moreau | 329 | 7.896 | 6.937 | +6.931 | Closure-dependent comparison |
| TNO M2I | 329 | 12.978 | 10.698 | -10.338 | Closure-dependent comparison |

The BPM scalar kernel also agrees with an independent transcription of the
NASA/OpenFAST correlations to a relative error of `1.9e-15` at a nontrivial
test point.

## Equation-level checks

- The M2I implementation retains Fischer et al. equations 27--33, including
  the double wall-normal integral, geometric-mean length scale,
  arithmetic-mean convection velocity, and Bessel-function vertical
  correlation. The tabulated correlation agrees with direct SciPy Bessel
  evaluation within `1.5e-5` relative tolerance, and the nested quadrature is
  stable to 3.5% between orders 20 and 28 at the regression point.
- The Roger--Moreau transfer function includes both `I1` and the finite-chord
  leading-edge back-scattering correction `I2`. Its Fresnel building blocks
  and limiting cases are tested, but no maintained public implementation with
  matching conventions was found for code-to-code comparison.

## Conclusion

BPM is independently and experimentally validated for the NACA 0012 domain.
The Roger--Moreau and M2I equations are implemented consistently with their
papers, but their complete LFProp predictions are not yet experimentally
validated: the public dataset does not contain the wall-shear and turbulence
profiles needed to isolate the acoustic kernels. In particular, the present
equilibrium M2I closure underpredicts the NASA dataset by about 10 dB on
average. A strict M2I validation requires the BANC III measured/RANS `U(y)`,
`k(y)`, and `epsilon(y)` profiles used by Fischer et al.; fitting an offset to
the NASA data would conceal the missing-profile problem and is not justified.

Artifacts:

- `Figures/naca0012_tbl_validation.png`
- `Figures/naca0012_tbl_validation_metrics.csv`
