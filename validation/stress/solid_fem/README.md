> Historical solid-FEM audit (2026-10-23). Statements about the old beam
> implementation describe that audit. Current model selection, figures and
> validation status are documented in [the stress overview](../README.md).

# APC 10x7E: independent solid FEM comparison at 7000 RPM

## Conclusion

**The current analytical peak stress and detailed high-stress surface areas are not validated by this comparison.** The models identify the same inner-blade radial region, but their magnitudes and chordwise stress patterns differ. These are numerical model comparisons, not experimental validation or a material failure assessment.

LFProp predicts **134.72 MPa**. The finest quadratic solid FEM predicts **98.99 MPa** at **r/R = 0.2206**, or **73.5%** of the analytical peak. The peak changes by **4.65%** between the two finest meshes. A sampled surface maximum near a geometric kink/edge is not certified as the continuum maximum; the source geometry is a ruled loft through discrete radial stations.

The beam recovered from the actual FEM pressure/body-load quadrature predicts **132.99 MPa**. Thus the mismatch persists with matched integrated loading. The supplied NeuralFoil data has low confidence at some inboard stations (minimum active confidence 1.82e-22); it is deliberately retained as requested for a shared aerodynamic baseline.

At an explicitly defined high-stress threshold of **80% of each model's own sampled peak**, the FEM zone spans r/R = 0.2162–0.2687, and the analytical zone spans 0.2154–0.2635. Their area-weighted surface Jaccard overlap is **0.0000**. Similar radial locations therefore do not establish agreement across the actual surface. Both upper and lower surfaces enter this metric; the two-dimensional map overlays them.

## Model and common operating point

- APC 10x7E from `Data/10x7E.pkl`, 7000 RPM, hover (`v_inf=0`), default LFProp environment. Hover is the stated assumption because no flight speed was supplied.
- One full blade including the repository's root geometry, clamped at its innermost plane r=0; free tip. This checks the blade idealization, not a detailed hub/shaft assembly or a contact model.
- Isotropic solid: density 1700 kg/m³, Young's modulus 21.37 GPa, Poisson ratio 0.35, matching the existing LFProp validation/deformation material assumptions. APC composite anisotropy and manufacturing details are not represented.
- DOLFINx 0.11.0.post0 from the locally available `dolfinx/dolfinx:stable` Docker image, Gmsh tetrahedra, quadratic Lagrange displacement, PETSc/MUMPS direct solve. The local Docker image ID is recorded in `provenance.json`.
- Reference-frame centrifugal body force is rho omega² (x,y,0), consistent with LFProp's structural axes (tangential, radial, axial).
- Surface gauge pressure is reconstructed from NeuralFoil upper/lower boundary-layer edge speeds using Cp = 1 - (Ue/Uinf)² and the BEMT local dynamic pressure. The true `neuralfoil.bl_x_points` array is exported, and the section query uses `xxxlarge`, matching the default LFProp model. Pressure acts as -p n on the skin, with no pressure on the end caps. Continuous linear interpolation supplies the FEM boundary trace.
- The beam module itself consumes integrated NeuralFoil/BEMT strip forces and pitching moments, rather than a pressure field. Shared aerodynamic data does not imply identical resultants: pressure alone omits viscous skin friction and need not recover NeuralFoil's viscous lift/drag/moment exactly. The pressure-matched beam comparison isolates this difference without rescaling the pressure arbitrarily.

## Mesh study

Surface von Mises stress is computed from the full three-dimensional stress tensor on the undeformed skin at three interior quadrature points per facet, without nodal stress averaging. Each mesh has the same CAD loft. Sampling at facet quadrature points avoids reporting an extrapolated nodal maximum but can miss an edge maximum. The raw surface arrays are retained for further study.

| Tetrahedra | Displacement DOFs | Peak [MPa] | Peak r/R | Sampled maximum displacement [mm] | Area-weighted 99th percentile [MPa] |
|---:|---:|---:|---:|---:|---:|
| 14,976 | 88,545 | 85.46 | 0.2191 | 11.263 | 79.39 |
| 37,383 | 208,095 | 89.87 | 0.2211 | 11.562 | 81.66 |
| 94,766 | 493,188 | 94.60 | 0.2193 | 11.604 | 82.19 |
| 237,607 | 1,167,228 | 98.99 | 0.2206 | 11.603 | 82.33 |

LFProp's peak is 134.72 MPa at r/R=0.2200. Its equivalent-ellipse torsional contribution is small relative to bending at that operating point.

![Radiale Spannungsverläufe](../archive/previous_figures/solid_fem/radial_stress.png)

![Vergleich der Oberflächenspannungen](../archive/previous_figures/solid_fem/stress_map.png)

## Load integration and verification

The finest FEM integrates a per-blade pressure force of **[0.9308548796638275, 0.25890430270447257, 3.962255675464374] N**, with axial component 3.96226 N versus the BEMT per-blade thrust 3.99319 N. The centrifugal force is **[-4.108076678463609, 171.42264017784353, 0.0] N**. `matched_beam.npz` contains beam stresses reconstructed using the actual FEM load quadrature. The sectional quadrature classification uses the load-point radius; it approximates cuts through elements and can converge with mesh refinement.

The finest constrained linear-system relative residual is 3.54e-08. The independent quadratic manufactured-displacement test, including analytically derived body forces and boundary traction, has relative L2 displacement error **8.54e-15**. Small algebraic residuals verify the solve, not mesh convergence or physical accuracy.

### Analytical bending sign diagnostic

On a +y section with traction sigma dot e_y, the normal-stress bending resultants are Mx = -integral(z sigma_yy)dA and Mz = integral(x sigma_yy)dA, with x,z measured from the section centroid. LFProp accumulates outboard applied force/moment, then its current bending-stress formula reconstructs **the negative of those bending moments**. The relative discrepancy is 2, while the error against the negative supplied moment is 9.78e-15. See `beam_equilibrium.py` and `beam_equilibrium.json`.

This matters when adding tensile axial/centrifugal stress to signed bending stress. Reversing the bending sign for diagnostic purposes gives a beam peak of **157.84 MPa**; it does not remove the solid-FEM discrepancy. **Production LFProp code was left unchanged.** The original model is the baseline throughout the figures and mesh comparison.

## Separate loads and finite deformation

| Model/load case | Peak [MPa] | Peak r/R | Sampled maximum displacement [mm] |
|---|---:|---:|---:|
| p1_s1_combined | 53.16 | 0.2594 | 3.947 |
| p2_s0.7_centrifugal | 68.77 | 0.2208 | 1.348 |
| p2_s0.7_pressure | 118.37 | 0.2205 | 10.486 |

The linear solution's roughly 11–12 mm displacement is appreciable relative to the 127 mm radius. The nonlinear cross-check uses a compressible neo-Hookean solid with the same small-strain constants, centrifugal loading at the deformed position, and follower pressure through the surface Piola transform. Loads ramp in ten steps. Its reported stress is Cauchy von Mises stress, sampled through a discontinuous linear interpolation of the nonlinear stress tensor. Pressure remains attached to the original material coordinates: this is structural geometric nonlinearity with frozen aerodynamic data, not a coupled aeroelastic re-evaluation.

The nonlinear meshes form a sensitivity check rather than a certified converged nonlinear peak. Separate linear centrifugal/pressure cases quantify the stress drivers; their von Mises maxima must not be added because tensor superposition, not scalar maxima, governs the combined case. The cut-plane integrals in those linear cases provide a further force/moment equilibrium diagnostic.

## Reproduction and artifacts

All new work is isolated in `validation/stress/solid_fem`; existing user work and the analytical module are untouched. Scripts accept a result/input directory where indicated. From the LFProp root:

```bash
MPLCONFIGDIR=/tmp/mpl-lfprop OPENBLAS_NUM_THREADS=1 .venv/bin/python validation/stress/solid_fem/prepare.py "$PWD" "$PWD/validation/stress/solid_fem"
docker run --rm -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=1 -v "$PWD/validation/stress/solid_fem:/work" -w /work dolfinx/dolfinx:stable python3 solve.py --scale 0.5 --degree 2
# Other mesh factors: 1.5, 1, 0.7. Use --degree 1 for the P1 stiffness diagnostic.
# Separate loads: --load centrifugal or --load pressure.
docker run --rm -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=1 -v "$PWD/validation/stress/solid_fem:/work" -w /work dolfinx/dolfinx:stable python3 solve_nonlinear.py --scale 1
docker run --rm -v "$PWD/validation/stress/solid_fem:/work" -w /work dolfinx/dolfinx:stable python3 patch_test.py
MPLCONFIGDIR=/tmp/mpl-lfprop OPENBLAS_NUM_THREADS=1 .venv/bin/python validation/stress/solid_fem/beam_equilibrium.py "$PWD/validation/stress/solid_fem" "$PWD"
MPLCONFIGDIR=/tmp/mpl-lfprop OPENBLAS_NUM_THREADS=1 .venv/bin/python validation/stress/solid_fem/analyze.py "$PWD/validation/stress/solid_fem" "$PWD"
.venv/bin/python validation/stress/solid_fem/report.py "$PWD/validation/stress/solid_fem"
```

Per-run `solution.npz` retains surface coordinates, tensors, von Mises stress, displacement, integration weights and load quadrature. `stress.xdmf`/`stress.h5` can be opened in ParaView; that visualization stores cell-centroid von Mises values, so its displayed peak may differ from the surface-sampled report. Exact source-grid probe arrays contain NaNs for points outside the coarsely sampled CAD loft; they are diagnostic only and **are not used for conclusions or maps**. `summary.json`, logs and the manufactured-solution/sign diagnostics document the numerical checks.

The earlier `validation/stress/archive/linear_tetra/README.md` and P1 fan-mesh artifacts are historical preliminary work. Their approximately 7 MPa result should not be used as a validated solid stress reference. The present study uses an independent solver and quadratic elements to reduce bending stiffness error.

The requested OpenFOAM images were inspected. OpenFOAM's displacement solvers use finite volumes, so the available DOLFINx image was selected for an actual finite-element comparison. No CFD pressure solution was substituted for the requested NeuralFoil pressure data.

## References

- [DOLFINx elasticity formulation and centrifugal body force](https://docs.fenicsproject.org/dolfinx/main/python/demos/demo_elasticity.html).
- [NeuralFoil source and output definitions](https://github.com/peterdsharpe/NeuralFoil/blob/master/neuralfoil/main.py).
