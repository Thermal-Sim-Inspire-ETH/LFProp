# LFProp centrifugal correction and structural fidelity

Implemented directly in `/home/dpusino/LFProp` on 2026-10-23. Existing user edits outside the structural files were preserved. No commits were created.

## Fast beam path

- Integrate the piecewise-linearly lofted polygonal volume with three radial Gauss points. This is exact for its polynomial volume moments, not a claim of exact real-blade geometry.
- Retain intrinsic segment couples as well as resultant centrifugal forces. In particular, the radial couple contains rho omega² integral(x z)dV. Using only a center-of-mass point force loses it.
- Correct the bending sign so that integrated normal stress reproduces Mx = −integral(z sigma_yy)dA and Mz = integral(x sigma_yy)dA.
- Integrate aerodynamic strips over their midpoint control volumes, with exact piecewise-linear quarter-chord lever arms. This fixes nonuniform-grid weights, retains all root loading and leaves a genuinely unloaded free tip.
- Vectorize suffix accumulation and reuse section properties within the full calculation. Public beam return shapes remain unchanged.

For APC 10×7E at 7000 RPM the critical radial torque changes from −0.00586159 to −0.02892373 N m. The beam peak changes from 134.718 to 158.345 MPa. These are physical load/sign corrections, not a calibration toward the FEM peak. The corrected equivalent-ellipse beam still cannot reproduce the neck's nonaffine 3D stress field.

## Timing

Paired, randomized-order, same-process measurements: 60 batches, 8 full evaluations per batch or 80 kernel evaluations. Structural calculation only; identical already-computed aerodynamic DataFrame; geometry is rebuilt on every full call. Median wall time:

| Calculation | Time |
|---|---:|
| Old centrifugal kernel | 0.00842 ms |
| Exact centrifugal force/couple kernel | 0.49925 ms |
| Original complete beam stress | 9.257 ms |
| Only centrifugal correction, otherwise old implementation | 10.459 ms |
| Final corrected/vectorized complete beam stress | 4.949 ms |

The isolated centrifugal correction adds about 13.0% to the old full path. The final implementation is about 46.5% faster than the original full path because redundant section calculations and Python resultants loops were removed. These are measurements on this machine, not portable performance guarantees. `benchmark.json` retains percentile ranges. `benchmark.py` preserves the original source snapshot and constructs the centrifugal-only variant to isolate that change. A small difference (<4.4e−7 N m) from the previous diagnostic arises because the production strip lever-arm integration now splits exactly at the station instead of applying Gaussian quadrature across an interpolation kink.

## Optional solid path

`BladeStressCalculator.compute_solid_stress()` now exposes full 3D linear elasticity through a local DOLFINx Docker worker. It uses quadratic displacement tetrahedra, actual body-force distribution, normal surface pressure, a clamped innermost plane, and full 3D tensor stress. This represents warping, section deformation, transverse stresses and actual-profile torsion without the beam's affine stress or equivalent-ellipse assumptions.

```python
result = calculator.compute_solid_stress(
    1700.0,
    bemt,
    youngs_modulus=21.37e9,
    poisson_ratio=0.35,
    output_directory="validation/my_solid_case",
    mesh_scale=0.7,
)
peak_mpa = result.von_mises_stress.max() / 1e6
```

The default geometry retains all radial stations and every second profile point, including the actual minimum-x leading-edge point. The old validation used every second radial station and every fourth profile point. Pressure interpolation likewise uses the actual leading-edge index, rather than assuming it is always index 100. This creates a tiny pressure-resultant difference on the reused reference mesh (<0.01% per component), even with identical supplied pressures.

Measured integration results:

| Case | Cells | Peak von Mises | Total call time |
|---|---:|---:|---:|
| New API, saved finest reference mesh | 237,607 | 98.99102 MPa | 111.83 s |
| New API, its own default geometry, mesh scale 0.7 | 191,553 | 100.70054 MPa | 51.78 s |
| Previously saved reference | 237,607 | 98.99103 MPa | — |

The native-geometry result is 1.73% above the stored reference. Algebraic relative residuals are 3.54e−8 and 3.09e−8. The reference-mesh run verifies implementation agreement with the same FEM formulation, not an independent physical validation. Geometry/mesh differ in the native run. Neither run certifies convergence of the local neck peak; `peak_converged` is explicitly false.

The default pressure exporter was exercised separately and reproduced the frozen NeuralFoil reference pressure to rtol=1e−9, atol=1e−8 Pa. It honors BEMT's NeuralFoil model and transition configuration. Precomputed pressure plus chordwise coordinates can be supplied to freeze the aerodynamic input. Pressure reconstruction lacks viscous wall shear and does not enforce exact equivalence to the BEMT CL/CD/CM resultants. Applied load quadrature and actual section resultants are saved so that those differences can be checked.

The backend requires Docker access and an already present `dolfinx/dolfinx:stable` image; no image is pulled. It runs as the current UID/GID. Ordinary beam imports/calculations do not require Docker or DOLFINx. It remains a small-strain, homogeneous isotropic, frozen-load model; it is not coupled aeroelasticity or a composite material failure model. Nonzero collective pitch is rejected explicitly until structural geometry is rotated consistently.

## Files and verification

Production changes: `src/LFProp/Analyze/stress.py`, `solid.py`, `_solid_worker.py`, lazy exports in `Analyze/__init__.py`, structural tests, and the repository README. `solid_result.npz` contains unaveraged skin tensor stresses and displacement; `solid_load_quadrature.npz` retains actual loads; `solid_mesh.xdmf`/HDF5 permit mesh reuse; metrics include runtime and residual.

The structural regression tests cover the intrinsic couple of a rotated rectangle, independently integrated tapered-rod centrifugal loading, force/moment equilibrium of an asymmetric bending section, nonuniform uniform-load strips/free-tip behavior, and invalid solid materials/collective pitch. The unittest discovery run passed 29 tests. The project test suite (`pytest tests -q -p no:cacheprovider`) passed 44 tests and 5 subtests; Ruff and `git diff --check` also passed. A root-level pytest discovery additionally collects the pre-existing Docker-only `validation/stress/solid_fem/patch_test.py` and fails in the host environment because UFL is not installed there; validation scripts are separate from the project test suite.

The original beam source, benchmark script, frozen operating point and benchmark metrics are stored in this directory. Run from the LFProp root with `OPENBLAS_NUM_THREADS=1 .venv/bin/python validation/stress/archive/beam_fidelity/benchmark.py`.

Integration scripts, full solver outputs, pressure-export verification and plotting script are retained under `/home/dpusino/PropGen/Artifacts/lfprop_implementation/`. The two integration result directories are `solid_existing_mesh/` and `solid_native_geometry/`.

![Radiale Spannungsverläufe](fidelity_comparison.png)
