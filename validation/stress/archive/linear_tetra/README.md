# APC 10x7E stress comparison at 7000 RPM

Run `MPLCONFIGDIR=/tmp/mpl-lfprop OPENBLAS_NUM_THREADS=1 .venv/bin/python validation/stress/archive/linear_tetra/solve.py --radial-step 1 --boundary-step 2` from the repository root. The script writes the FEM and analytical von Mises stress arrays, pressure, mesh, displacement, and total applied force to an NPZ file. Two coarser runs are also retained for a mesh sensitivity check.

## Models and loads

- The operating point is hover (`v_inf=0`) at 7000 RPM, with the repository's APC 10x7E geometry and BEMT solution. The analytical result is `BladeStressCalculator.compute_full_stress` at 1700 kg/m³.
- The independent FEM model uses linear tetrahedra, 3D small strain isotropic elasticity, 1700 kg/m³, 21.37 GPa Young's modulus, and Poisson ratio 0.35. The root plane at `r=0` is clamped. Centrifugal acceleration acts in the tangential and radial directions.
- The aerodynamic surface pressure is inferred from NeuralFoil's 32 upper and lower edge velocity ratios at each converged BEMT section: `Cp = 1 - (Ue/Uinf)^2`, `p = 0.5 rho Vrel² Cp`. It is interpolated along the airfoil and applied normal to the triangulated blade skin. This approximates inviscid gauge pressure; it omits skin friction and does not force exact agreement with BEMT sectional lift, drag, or moment.
- BEMT predicts 7.986 N thrust for both blades. Integrated FEM surface pressure gives about 3.99 N axial force for one blade on the finest mesh, a 0.05% difference from half the BEMT thrust.

## Results

| Radial stations | Surface points | Tetrahedra | FEM peak von Mises | FEM peak r/R | Analytical peak von Mises | Analytical peak r/R |
|---:|---:|---:|---:|---:|---:|---:|
| 26 | 50 | 11,250 | 5.45 MPa | 0.266 | 134.72 MPa | 0.220 |
| 51 | 50 | 22,500 | 7.88 MPa | 0.388 | 134.72 MPa | 0.220 |
| 51 | 100 | 45,000 | 7.16 MPa | 0.242 | 134.72 MPa | 0.220 |

At the finest resolution, FEM locations exceeding 80% of its peak span `r/R = 0.220–0.364`. The analogous analytical zone spans `r/R = 0.220–0.242`. Both flag the inner blade near `r/R ≈ 0.22`, but FEM spreads the high stress farther outboard. Their peak magnitudes differ by a factor of 18.8. The FEM peak changes appreciably across these meshes, so this is **not a mesh converged peak stress**. The present comparison does **not validate** the analytical peak magnitude. A stronger conclusion needs a mesh quality and convergence study and an independent check of the analytical bending resultant and section stress recovery around `r/R ≈ 0.22`.

The solid FEM model assumes isotropy even though the APC blade is glass fiber reinforced. Its results are a check on geometric beam assumptions under matched density and approximate surface pressure, not a material failure assessment.
