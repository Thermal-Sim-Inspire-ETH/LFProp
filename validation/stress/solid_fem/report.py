"""Write a self-contained validation report from completed solver artifacts."""

import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
s = json.loads((root / "summary.json").read_text())
runs = sorted(s["runs"], key=lambda z: z["cells"])
finest = runs[-1]
previous = runs[-2]
change = 100 * abs(finest["peak_surface_MPa"] / previous["peak_surface_MPa"] - 1)


def metrics(pattern):
    return [json.loads(p.read_text()) for p in sorted(root.glob(pattern))]


nonlinear = metrics("nonlinear_p*/metrics.json")
other = metrics("p1_*/metrics.json")
loadcases = metrics("p2_*_centrifugal/metrics.json") + metrics(
    "p2_*_pressure/metrics.json"
)
eq = (
    json.loads((root / "beam_equilibrium.json").read_text())
    if (root / "beam_equilibrium.json").exists()
    else {}
)
patch = (
    json.loads((root / "patch_test.json").read_text())
    if (root / "patch_test.json").exists()
    else {}
)
table = "\n".join(
    f"| {m['cells']:,} | {m['dofs']:,} | {m['peak_surface_MPa']:.2f} | {m['peak_r_R']:.4f} | {m['max_sample_displacement_mm']:.3f} | {m['area_weighted_p99_MPa']:.2f} |"
    for m in runs
)
more = "\n".join(
    f"| {m['name']} | {m['peak_surface_MPa']:.2f} | {m['peak_r_R']:.4f} | {m['max_sample_displacement_mm']:.3f} |"
    for m in other + loadcases + nonlinear
)
report = f"""# APC 10x7E: independent solid FEM comparison at 7000 RPM

## Conclusion

**The current analytical peak stress and detailed high-stress surface areas are not validated by this comparison.** The models identify the same inner-blade radial region, but their magnitudes and chordwise stress patterns differ. These are numerical model comparisons, not experimental validation or a material failure assessment.

LFProp predicts **{s["analytical_peak_MPa"]:.2f} MPa**. The finest quadratic solid FEM predicts **{finest["peak_surface_MPa"]:.2f} MPa** at **r/R = {finest["peak_r_R"]:.4f}**, or **{100 * s["peak_ratio_fem_to_analytical"]:.1f}%** of the analytical peak. The peak changes by **{change:.2f}%** between the two finest meshes. A sampled surface maximum near a geometric kink/edge is not certified as the continuum maximum; the source geometry is a ruled loft through discrete radial stations.

The beam recovered from the actual FEM pressure/body-load quadrature predicts **{s["pressure_matched_beam_peak_MPa"]:.2f} MPa**. Thus the mismatch persists with matched integrated loading. The supplied NeuralFoil data has low confidence at some inboard stations (minimum active confidence {s["neuralfoil_min_confidence_active"]:.3g}); it is deliberately retained as requested for a shared aerodynamic baseline.

At an explicitly defined high-stress threshold of **80% of each model's own sampled peak**, the FEM zone spans r/R = {s["fem_hot_r_R"][0]:.4f}–{s["fem_hot_r_R"][1]:.4f}, and the analytical zone spans {s["beam_hot_r_R"][0]:.4f}–{s["beam_hot_r_R"][1]:.4f}. Their area-weighted surface Jaccard overlap is **{s["area_weighted_hotspot_jaccard"]:.4f}**. Similar radial locations therefore do not establish agreement across the actual surface. Both upper and lower surfaces enter this metric; the two-dimensional map overlays them.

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
{table}

LFProp's peak is 134.72 MPa at r/R=0.2200. Its equivalent-ellipse torsional contribution is small relative to bending at that operating point.

![Radiale Spannungsverläufe](radial_stress.png)

![Vergleich der Oberflächenspannungen](stress_map.png)

## Load integration and verification

The finest FEM integrates a per-blade pressure force of **{finest["pressure_force_N"]} N**, with axial component {finest["pressure_force_N"][2]:.5f} N versus the BEMT per-blade thrust {s["bemt_per_blade_thrust_N"]:.5f} N. The centrifugal force is **{finest["body_force_N"]} N**. `matched_beam.npz` contains beam stresses reconstructed using the actual FEM load quadrature. The sectional quadrature classification uses the load-point radius; it approximates cuts through elements and can converge with mesh refinement.

The finest constrained linear-system relative residual is {finest["relative_residual"]:.3g}. The independent quadratic manufactured-displacement test, including analytically derived body forces and boundary traction, has relative L2 displacement error **{patch.get("relative_L2_displacement_error", float("nan")):.3g}**. Small algebraic residuals verify the solve, not mesh convergence or physical accuracy.

### Analytical bending sign diagnostic

On a +y section with traction sigma dot e_y, the normal-stress bending resultants are Mx = -integral(z sigma_yy)dA and Mz = integral(x sigma_yy)dA, with x,z measured from the section centroid. LFProp accumulates outboard applied force/moment, then its current bending-stress formula reconstructs **the negative of those bending moments**. The relative discrepancy is {eq.get("relative_moment_error", float("nan")):.3g}, while the error against the negative supplied moment is {eq.get("relative_error_against_negative_moment", float("nan")):.3g}. See `beam_equilibrium.py` and `beam_equilibrium.json`.

This matters when adding tensile axial/centrifugal stress to signed bending stress. Reversing the bending sign for diagnostic purposes gives a beam peak of **{eq.get("sign_corrected_beam_peak_MPa", float("nan")):.2f} MPa**; it does not remove the solid-FEM discrepancy. **Production LFProp code was left unchanged.** The original model is the baseline throughout the figures and mesh comparison.

## Separate loads and finite deformation

| Model/load case | Peak [MPa] | Peak r/R | Sampled maximum displacement [mm] |
|---|---:|---:|---:|
{more}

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
"""
(root / "README.md").write_text(report)
print(root / "README.md")
