# APC 10x7E: localized 2% trailing-edge XFOIL check

Run `MPLCONFIGDIR=/tmp/mpl-te .venv/bin/python validation/te_xfoil/check.py` from the repository root.

XFOIL 6.99 checks four sections at the rounded Reynolds numbers used by LFProp's 7000 RPM static BEMT polar tables. Mach = 0 matches the current solver's rounded polar queries; Ncrit = 9, free transition, 160 panel nodes, 150 iterations, VACC = 0. Sweeps run from 0 to 16 degrees in 0.25 degree increments. Only saved polar rows are treated as converged. Logs, coordinates, commands, metadata and CSV polars are retained per case; missing polar rows are gaps in the figure.

The executable and floating-point trap shim are the existing `/tmp/lfprop-xfoil/usr/bin/xfoil` and `/tmp/lfprop_xfoil_fpe.so` described in `../bemt_crosscheck/README.md`. The shim disables runtime floating-point traps; it does not change the XFOIL equations.

Variants: original stored coordinates; the current smoothstep TE helper evaluated at those same coordinate nodes; and an eight-weight normalized Kulfan fit of the modified profile, matching the representation used by NeuralFoil. XFOIL re-panels each input. The geometry illustration in the analysis example uses additional nodes for drawing; this validation uses the actual stored sampling passed to the solver.

At alpha = 8 degrees, XFOIL CL increases from 1.2620 to 1.3831 at r/R = 0.58; 1.2479 to 1.3553 at 0.71; 1.2410 to 1.3474 at 0.83; and 1.2271 to 1.3436 at 0.95. All eight of these values are converged saved rows. Thus the lift increase persists with direct XFOIL on the modified coordinates; the Kulfan fit adds a further increase at these four stations. See `comparison_at_8deg.csv` for drag and NeuralFoil comparisons.

These are sectional polar comparisons, not a full XFOIL-polar BEMT thrust integration. They support the direction of the aerodynamic change, not the exact 8.742 N integrated thrust. Near-stall results and convergence are sensitive; this is a numerical cross-check, not experimental validation.
