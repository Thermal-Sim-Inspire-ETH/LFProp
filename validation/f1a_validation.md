# Farassat-1A validation status

Validation date: 2026-09-28.

## Scope

LFProp uses a **compact rotating line-source** implementation of Farassat
Formulation 1A.  Validation must therefore keep three questions separate:

1. Is the expanded F1A acoustic kernel mathematically correct?
2. Are retarded time, interpolation, blade phasing, and spectral processing
   numerically converged?
3. Do the geometry and aerodynamic loads reproduce a measured rotor?

Agreement with an experiment alone cannot isolate these questions.  In
particular, a comparison driven by BEMT also tests BEMT, while a comparison to
an impermeable-surface FW-H calculation includes a different thickness-source
representation.

## Checks implemented in this repository

`tests/test_f1a_validation.py` contains two equation-level checks:

- An independent forward-mode automatic-differentiation oracle evaluates the
  compact thickness and loading potentials for a circular source with a
  nontrivial rotating force.  It does not reuse LFProp's expanded expressions
  for the distance and radial-Mach derivatives.  Both pressure terms agree
  with LFProp within `2e-12` relative and absolute tolerance in float64.
- A stationary point force recovers the exact near-field dipole result,
  including its direction and inverse-square distance scaling.  A stationary
  compact thickness source produces zero acoustic pressure.

`f1a_numerical_validation.py` exercises the complete BEMT-to-F1A path with the
bundled APC 10x7E geometry at 7000 RPM in hover.  The finest result below uses
720 source and observer samples per revolution.

| Samples/rev | Maximum pressure-history relative L2 error | Maximum OSPL error | Azimuthal-symmetry OSPL error |
|---:|---:|---:|---:|
| 90 | 3.163e-3 | 0.01206 dB | 0.00088 dB |
| 180 | 7.661e-4 | 0.00277 dB | 0.00000 dB |
| 360 | 1.669e-4 | 0.00055 dB | 0.00000 dB |
| 720 | reference | reference | 0.00000 dB |

Run the checks with:

```powershell
uv run python -m unittest tests.test_f1a_validation -v
uv run --extra examples python validation/f1a_numerical_validation.py
uv run --extra examples python validation/f1a_validation_figures.py
```

Generated artifacts are written to `Figures/acoustic_validation/`.
The complete eight-part visual verification suite is written to
`Figures/acoustic_validation/f1a/` in both PNG and PDF format.  It covers the
automatic-differentiation oracle, stationary-dipole scaling, temporal
convergence, rotational symmetry, blade-number harmonic cancellation,
far-field spreading, observer batching, and retarded-time inversion.

## External code-to-code validation

The recommended reference is PSU-WOPWOP because it implements time-domain
Farassat 1A and is widely used for rotor-noise validation.  The comparison
must use identical source coordinates, velocities, force per unit span,
section widths, density, sound speed, blade phases, emission-time sampling,
and observer coordinates.  Compare loading and thickness pressure separately
before comparing total pressure.

Use the following acceptance criteria after removing only a constant time
origin (no fitted amplitude offset):

| Quantity | Acceptance criterion |
|---|---:|
| Periodic pressure history | relative L2 error <= 0.5% |
| BPF harmonics 1--10 | amplitude difference <= 0.10 dB |
| BPF harmonics 1--10 | phase difference <= 1 degree |
| Observer-time arrival | <= one output time step |
| 2x observer distance, acoustic far field | harmonic pressure ratio near 0.5 |

PSU-WOPWOP is distributed by its Penn State developers rather than as an
open-source dependency.  FLOWUnsteady documents a tested PSU-WOPWOP workflow:
<https://github.com/byuflowlab/flowunsteady/blob/master/docs/src/examples/rotorhover-acoustics.md>.
The public VSP2WOPWOP Boeing Model 360 test case includes WOPWOP outputs and
measured pressure histories and is useful as a secondary integration
benchmark: <https://github.com/DanWeitsman/VSP2WOPWOP/tree/master/TestCase>.

## Experimental validation ladder

Use experimental comparisons only after the identical-input code comparison
passes.

1. **Boeing Model 360 hover case.**  The VSP2WOPWOP repository provides a
   public, reproducible starting point with geometry, aerodynamic setup,
   PSU-WOPWOP results, and measured pressure histories.  First drive LFProp
   with the same distributed loads; using LFProp BEMT instead would confound
   acoustic and aerodynamic errors.
2. **NASA DJI Phantom 2 isolated rotor.**  NASA compared OVERFLOW2 plus
   PSU-WOPWOP predictions with five microphones at 10 rotor radii for a
   two-bladed rotor at 5400 RPM.  The BPF was 180 Hz.  This is a relevant small
   rotor validation, but the paper's plots are not a machine-readable raw-data
   release: <https://ntrs.nasa.gov/citations/20160006429>.
3. **NASA F31/A31 open-rotor database.**  NASA reports tone-separated far-field
   acoustic measurements intended for prediction-code validation.  It is a
   demanding later-stage benchmark, not the first compact-source check:
   <https://ntrs.nasa.gov/citations/20150008245>.

For measured data, report BPF harmonic amplitude and phase, directivity at
each harmonic, pressure-history error, and uncertainty.  Do not compare F1A
total OSPL with broadband-inclusive measured OSPL; extract synchronous tones
from the microphone data first.  Motor tones, room cut-on, atmospheric
absorption, microphone response, RPM variation, and spectral leakage must be
handled explicitly.

## Current conclusion

The compact F1A kernel and its in-repository numerical pipeline now pass
independent equation, limiting-case, convergence, and rotational-symmetry
checks.  This is strong **verification**, but it is not yet an independent
code-to-code or experimental **validation**.  That final claim requires either
a PSU-WOPWOP run using LFProp's exact source inputs or import of a public case's
distributed loads and microphone data.  No such tonal reference input is
currently stored in this repository.
