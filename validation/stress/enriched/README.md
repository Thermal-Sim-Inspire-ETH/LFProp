# Coupled section enrichment in LFProp

Implemented on 2026-10-23 for the requested warping, actual-profile torsion/shear and full tensor stress recovery. The existing fast beam calculation remains available. The new model is **semi-analytical**: polynomial cross-section deformation modes coupled by quadratic span interpolation, with numerical sparse solution. It is not a fitted correction factor and does not use FEM stress data for training or assembly.

## Main comparison: APC 10×7E, 7000 RPM

Same stored NeuralFoil pressure distribution, rho=1700 kg/m³, E=21.37 GPa, nu=0.35, linear small-strain kinematics, inner radial plane clamped.

| Model/settings | Surface-sampled peak | Geometry preparation | Cached structural call |
|---|---:|---:|---:|
| Corrected original beam | 158.34 MPa | included in call | 4.95 ms (previous benchmark) |
| Enriched: order 4, 2 subdivisions/span (default) | 95.30 MPa | 2.44 s | 9.65 ms |
| Enriched: order 4, 4 subdivisions/span | 99.10 MPa | 4.76 s | 18.26 ms |
| Enriched: order 4, 8 subdivisions/span | 101.14 MPa | 9.53 s | 38.26 ms |
| Enriched: order 6, 4 subdivisions/span | 101.94 MPa | 9.79 s | 35.98 ms |
| Saved finest solid FEM | 98.99 MPa | — | about 112 s including solver container (previous measurement) |
| Latest native-geometry solid FEM | 100.70 MPa | included in call | 51.8 s including meshing/container (previous measurement) |

Cached timings are medians of 21 public API calls with frozen pressures, including geometry fingerprint checking, force assembly, sparse solve and tensor stress recovery. They exclude fresh aerodynamics and geometry preparation. The default is about twice the corrected beam call time; the four-subdivision setting is about 3.7 times. They remain milliseconds rather than seconds for repeated load cases. A **new geometry still costs seconds** to prepare; there is no claim that geometry optimization has the same amortized cost as a load sweep on one geometry.

Reconstructing a new pressure field from an already solved BEMT state took about **0.100 s** median, separately from the structural call. BEMT solution time itself is not included. The pressure exporter still reproduces the frozen reference to rtol=1e−9, atol=1e−8 Pa.

## What changed physically

1. The displacement in each section uses a complete polynomial basis in local chord/thickness coordinates. Its coefficients vary along the span through quadratic interpolation. Derivatives include the changing section frame, taper and twist. Higher modes allow radial warping and section deformation instead of imposing plane sections. Shared radial degrees of freedom couple neighbouring sections.
2. The elastic energy and load integrals use the **actual polygonal profile**. Polynomial area moments are integrated exactly by Green's theorem and edge Gaussian rules. Torsional and transverse shear stresses follow from the coupled 3D displacement field, without an equivalent ellipse. A separate unit-twist variational calculation on each actual section supplies its torsion constant from the same section basis.
3. The constitutive law recovers all normal/shear tensor components. Von Mises stress is calculated from that full tensor, retaining transverse normal stress and Poisson coupling.

At the critical section, the order-4 actual-profile torsion constant is **2.68079e−12 m⁴**, compared with **2.66587e−12 m⁴** from the prior independent, refined Prandtl solve (difference +0.56%). Order 6 gives **2.66904e−12 m⁴** (+0.12%). The previous equivalent ellipse was **9.08694e−12 m⁴**.

Preparation stores the pressure-to-generalized-force operator, centrifugal load vector and sparse stiffness factorization. Density, RPM and the entire pressure field can change without repeating preparation. Cached data is invalidated on geometry, pressure-grid, material or resolution changes. A small BLAS thread limit prevents oversubscription during many small matrix operations and restores the previous thread setting afterward.

## Surface field comparison, not just peaks

At the **same physical FEM surface quadrature points**, using the saved FEM area weights:

| Model | Absolute stress RMSE | Normalized stress RMSE | High-stress-area Jaccard overlap |
|---|---:|---:|---:|
| Corrected original beam | 13.58 MPa | 0.1652 | 0.000 |
| Enriched order 4, 2 subdivisions | 2.30 MPa | 0.0285 | 0.660 |
| Enriched order 4, 4 subdivisions | 2.26 MPa | 0.0236 | 0.758 |

Stress means von Mises here. Normalized errors use each field's own sampled maximum. High stress is >=80% of each model's own maximum. These thresholds affect the overlap. The new field is recovered directly from the polynomial displacement at the physical FEM points. The legacy spline CAD and polygonal loft do not have exactly identical boundary traces, so this comparison involves nearby cross-model geometry rather than an exact common discretization.

On those FEM points, the four-subdivision enriched peak is **97.76 MPa**, versus **98.99 MPa** from the FEM. Its own section-boundary-node sampling gives **99.10 MPa**. The different samplings should not be confused with a change in the underlying solution.

![Radiale Spannungsverläufe](../figures/mesh_independence.png)

![Spannungen auf beiden Blattseiten](../figures/surface_comparison.png)

## Equilibrium and refinement limits

The model passes rigid-body and uniform-strain patch checks. Algebraic residuals are of order 1e−9 for the practical resolutions; normalized rigid-mode energy errors are below 3e−16 in the APC runs. Those checks do not establish local stress convergence.

Independent cut integrals of the recovered stress are retained alongside applied outboard forces/moments. They expose the error of the C0 quadratic span discretization. At r/R=0.24212, the force/moment errors are approximately:

| Order / subdivisions | Force error | Moment error |
|---|---:|---:|
| 4 / 2 | 4.70% | 16.10% |
| 4 / 4 | 1.13% | 4.95% |
| 4 / 8 | 0.26% | 1.37% |

At the exact neck kink r/R=0.22 these errors are larger: the 4/4 case gives about 3.73% force error and 14.01% moment error; the 4/8 case gives 1.16% and 4.12%. The full FEM also has unresolved local equilibrium/peak errors at that kink. Therefore, **neither the enriched peak nor the reference FEM peak is certified converged**, even where peak values agree well. Results explicitly retain `peak_converged=False`.

The actual integrated pressure force of the enriched polygonal loft is approximately [0.93191, 0.26693, 4.05564] N, and its centrifugal force [-4.15545, 172.21552, 0] N. The native-geometry FEM gives pressure [0.92241, 0.26896, 4.01831] N and centrifugal [-4.15682, 172.06434, 0] N. Thus its dominant pressure component differs by about 0.93%, and radial centrifugal force by 0.088%. Frozen aerodynamic data are common, but surface interpolation/quadrature and geometry are not identical. No pressure normalization was used to force agreement.

## API

```python
result = calculator.compute_enriched_stress(
    material_density=1700.0,
    bemt=bemt,
    youngs_modulus=21.37e9,
    poisson_ratio=0.35,
    order=4,
    span_subdivisions=4,
    # Optional: pressure=pressure_pa, pressure_x=x_over_c,
)
```

The first call prepares the model; subsequent calls with unchanged geometry/material/resolution reuse it. Without explicit pressure arrays, pressure is reconstructed from BEMT/NeuralFoil on every call. For repeated externally supplied pressure cases:

```python
prepared = calculator.prepare_enriched_stress(
    21.37e9,
    0.35,
    pressure_x=x_over_c,
    order=4,
    span_subdivisions=4,
)
result = prepared.solve(1700.0, 7000.0, pressure_pa)
```

Pressure is in Pa with shape `[original radial station, upper/lower, chordwise point]`. `result.stress_tensor` is in global structural coordinates (tangential x, radial y, propeller-axis z); stresses are Pa and coordinates/displacements are m. `section_force`/`section_moment` integrate the recovered stress; `applied_section_force`/`applied_section_moment` integrate external outboard loads about the same `section_reference_points` (interpolated contour-vertex means, not area centroids). At knots, unaveraged stress values from both neighbouring span elements are retained in the default surface output. `prepared.recover_stress(points, result.generalized_displacement)` evaluates arbitrary points for detailed comparisons.

This semi-analytical formulation is now the optimization default (`stress_model = "enriched"`); `stress_model = "beam"` selects the legacy model. It requires no Docker. It assumes homogeneous isotropic linear elasticity and frozen loads; it does not add geometric nonlinearity, composite material failure or a hub-contact model. Nonzero collective pitch is currently rejected consistently with the existing solid backend.

## Verification and reproduction

The complete project suite passes **50 tests and 5 subtests**. New independent checks cover area moments in both polygon orientations, rotated-ellipse torsion, rotating-rod load integrals, a manufactured uniform-strain full stress tensor, linear load scaling, geometry-cache invalidation, and restoration of BLAS thread counts. Arbitrary-point recovery agrees with the built-in recovery at within-element sampling points. Ruff and the offline dependency-lock check pass. The refactored shared pressure-input path still reproduces the original solid-backend frozen-pressure export.

`validate_and_benchmark.py` records refinement and cold/warm timings in `validation_results.json`; `compare_fields.py` compares tensors on the saved FEM skin; `compare_beam.py` records the original corrected-beam field error; `../plot_results.py` generates the maintained figures. Historical plots and the recovered original plotting source are retained in `../archive/`.
