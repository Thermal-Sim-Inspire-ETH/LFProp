# APC 10×7E hover comparison at 7000 RPM

The tables below record the earlier root-selection policy. With the new
closest-to-zero policy, LFProp scalar/vectorized thrust is 8.105055 N and torque
0.14165731 N m, versus hover-adapted pyBEMT's 8.104999 N and 0.14165735 N m.
The difference in thrust is 0.00068%. At section 21 LFProp now chooses the lower
root near phi = 9.62063°, alpha = 15.00327°. The new outputs are in
`closest_zero/`, preserving the original `results/` comparison. This is agreement
for this case, not a claim that upstream pyBEMT always chooses the nearest root.

The bundled `Data/10x7E.pkl` geometry is run at 7000 RPM and J = 0 with
rho = 1.225 kg/m³, mu = 1.81e-5 Pa s, and speed of sound 343 m/s. Both
external codes receive the actual section-specific xxxlarge NeuralFoil CL/CD
polars used by the current LFProp CPU BEMT, including Reynolds bins of 1000,
Mach bins of 0.01, 121 alpha points from −20° to 40°, and default transition.
LFProp and pyBEMT use 46 active radial sections; zBEMT interpolates these
polars and the geometry onto its own radial grid. Hub and tip Prandtl losses
are on and optional 3D/extra compressibility corrections are off.

| Method | Thrust [N] | Torque [N m] |
| --- | ---: | ---: |
| LFProp vectorized | 8.201827 | 0.142180 |
| LFProp scalar | 8.201828 | 0.142180 |
| pyBEMT with independent root selection | 8.104999 | 0.141657 |
| pyBEMT forced to select the LFProp branch | 8.201767 | 0.142180 |
| zBEMT, 960 radial nodes | 8.776550 | 0.154803 |
| LFProp no-swirl diagnostic | 8.744954 | — |

pyBEMT's unmodified `Section` supplies its aerodynamic coefficients and
Prandtl losses. The diagnostic adapter uses a dimensional hover residual
because the upstream axial-induction formulation is singular at zero freestream,
scans for roots, and uses stable-root/radial continuation. Thus it is not an
unmodified `Solver.run()` call. Its independent selection disagrees with LFProp
at section 21 (r/R = 0.48614). pyBEMT selects phi = 9.62050°, alpha = 15.0034°,
CL = 0.88649 and section thrust = 0.150902 N; LFProp selects phi = 12.23153°,
alpha = 12.39237°, CL = 1.38600 and section thrust = 0.247675 N. The 0.09677 N
section difference accounts for virtually all of the 0.09683 N total
thrust difference. At this station the pyBEMT root scan finds three roots:
9.6205°, 11.2003°, and 12.2313°; both outer roots meet its numerical
fixed-point stability criterion. LFProp reports NeuralFoil confidence of
approximately 0.202 and 0.632 for the lower and upper roots. Confidence is not
proof of physical stability. Both scalar and vectorized LFProp choose the upper
root. The branch-matched pyBEMT run is an equation check, not an independent
branch prediction: the LFProp result guides pyBEMT's root choice. Its maximum
sectional phi difference is 0.00242°.

Native zBEMT solves an axial-only inflow model, omits induced tangential swirl,
and uses its own radial discretization and interpolation. It converged at all
nodes for 60, 120, 240, 480 and 960 nodes; respective thrusts are 8.75959,
8.76338, 8.78124, 8.78111 and 8.77655 N. The modest, non-monotonic grid
variation is consistent with the branch transition. At most radii its alpha,
phi, and CL closely match the other solvers, but its loading per unit radius
is greater. An LFProp diagnostic with swirl disabled and confidence filtering
disabled gives 8.74495 N, supporting swirl and branch policy as major sources
of the zBEMT difference. This is not a controlled proof of the exact
contribution of each difference.

These are solver comparisons with common NeuralFoil polars, not independent
experimental validation of the polars or the selected root. `results/` contains
full sectional tables, pyBEMT's roots, all zBEMT grid results, the summary JSON,
and a German-labeled radial comparison plot (PNG/PDF).

Reproduce using the local audited checkouts at pyBEMT commit
`c5c7b6bb990f26e7fddafb8dca1199f1b5649bde` and zBEMT commit
`9cc41b255384a8644eb58c5a9a30f83994ffeae7`, installed at the paths listed in
`compare.py`, then run:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python validation/apc_10x7e_hover/compare.py
MPLCONFIGDIR=/tmp/lfprop-mpl .venv/bin/python validation/apc_10x7e_hover/plot.py
```
