# Tip inflow root correction

The solver previously used signed axial disk velocity in the momentum transport term. When a lightly loaded section required negative axial flow, this made the momentum force sign inconsistent with the blade-element force. A local root could disappear even with Prandtl losses disabled. Unbounded Newton iteration could then report roots many revolutions outside the intended interval.

With axial disk velocity `Va = V_inf + u`, tangential relative velocity `Vt = omega*r - v`, and annular width `dr`, the balances are

- `dT = 4*pi*rho*F*r*dr*abs(Va)*u`
- `dQ = 4*pi*rho*F*r**2*dr*abs(Va)*v`

Using `Va = W*sin(phi)` and `Vt = W*cos(phi)` requires `4*F*abs(sin(phi))*cos(phi)` in both induction terms. The signs of thrust and torque remain in `Cn` and `Ct`. This preserves the original positive-flow formula exactly, while making negative-flow sections consistent with the signed momentum balance.

The absolute transport-speed convention is described in [ECN/TNO, chapter 5.2, equations 5.1–5.2](https://publications.tno.nl/publication/34628279/4XkI02/c03025.pdf). Robust treatment of hover and angle brackets is also discussed in [Ning, Using Blade Element Momentum Methods with Gradient-Based Design Optimization](https://flowlab.groups.et.byu.net/preprints/Ning2020.pdf).

The root search now tries its original signed interval first, then both half-intervals with logarithmic resolution near zero and samples at polar interpolation knots. It never brackets across zero, validates the final residual and velocity triangle, rejects poles, and uses tighter convergence tolerances. Failed sections still remain NaN rather than fabricated values. The same change set also changed Mach rounding for polar tables from whole numbers to two decimal places; it was not unchanged from the previous GitHub revision.

For the bundled 10x7E at 7000 RPM in hover, the previous revision (`4966f5b`) gives 7.9863773 N on CPU, while the updated CPU solver gives 8.2018273 N. Running the updated solver with the previous whole-number Mach rounding gives 7.9863776 N. Thus the Mach-bin change explains essentially all of this particular thrust difference; this comparison does not establish experimental accuracy.

Validation on the SDSC archive:

- All 243 records whose first BEMT failure was at the last or penultimate section: the originally failing section converged at all six tested conditions (3000/15000 RPM times J=0/0.3/0.6): 1458/1458 section solves. These were independent section checks, not complete evaluations.
- Full load-only BEMT on 44 flagged geometries at the same six conditions: 264 operating points and 7920 active section cases, zero unsolved sections.
- Independent axial/angular momentum conservation tests, positive-flow formula regression, scalar/vectorized reverse-flow agreement, near-zero-root recovery, and rejection of singularities.

This fixes the internal equation and root-search errors. It does not experimentally validate three-dimensional tip recirculation, and it changes predictions where the old negative-flow branch was inconsistent. The archive has not been regenerated.

## Integration with evaluation performance changes

Root selection now chooses the valid residual root with the smallest absolute
inflow angle. NeuralFoil confidence, fixed-point iteration slope, and the previous
radial section no longer rank roots. Both scalar and vectorized paths check for
closer roots on either side of zero, with polar knots and logarithmic sampling
near zero; a converged accelerated iteration only provides a search bound.
Physical angle, residual, and velocity-triangle checks still reject poles.
This numerical selection convention does not establish physical stability.

For the APC 10×7E at 7000 RPM in hover, thrust becomes 8.105055 N instead of
8.201827 N. The hover-adapted pyBEMT comparison gives 8.104999 N (a difference
of 0.00068%). Results under this policy are saved separately in
`validation/apc_10x7e_hover/closest_zero/`; the earlier comparison remains intact.

The scalar section solver, radial vector iteration, and vectorized residual scan
share the induction equations in `src/LFProp/Analyze/_bemt_physics.py`. Scan and
Brent/Newton fallback roots share the same finite-residual, physical-angle, and
velocity-triangle validation. Scalar and vectorized blade solves both retain NaN
rows after failed sections and attempt the remaining sections.

The performance changes retain these equations and recovery searches. The main
optimization configurations default to eight meridian Gauss–Legendre observers,
with axisymmetric integration over azimuth. The aerodynamic cache shares each
section's prepared airfoil geometry across advance ratios and RPM trials. Polar
tables still depend on Reynolds number, Mach rounded to two decimal places, and
NeuralFoil configuration; they are not operating-point-independent results.
Cache probes and table queries use the same key construction. Tables are released
at the end of the RPM-selection search.

Reconciliation validation includes the complete test suite and repeat solves of
blades 350, 458, 1025, and 7825 at both RPM endpoints and three advance ratios:
720 section cases converge, with bitwise identical section tables before and
after the cleanup and between cold and warm cache runs. This comparison uses
the already-corrected signed-flow solver as its baseline, rather than the
historical dataset's faulty equations. See
[`validation/problem_evaluation_performance`](../validation/problem_evaluation_performance/README.md)
for the evaluation timings and saved comparisons. Historical datasets and the
ZIP archive are unchanged.
