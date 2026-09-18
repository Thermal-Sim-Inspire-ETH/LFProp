# LFProp

LFProp evaluates PropGen blade designs with the current FastBEMT API.

The checkout expects `FastBEMT`, `PropGen`, and `LFProp` to be sibling
directories. Install the editable local dependencies and LFProp with:

```powershell
uv sync
```

Run the optimizer from the checked-in config instead of launching it from a
notebook:

```powershell
uv run python run_optimization.py
```

`run_optimization.py` takes no command line arguments. Edit
`optimization_config.toml` to change the GAN checkpoint, simulation setup,
problem settings, Pymoo algorithm, generation count, number of runs, seeds, or
output directory. The `[plotting]` section controls the progress image. When enabled,
it appends every processed candidate to the downward-hemisphere-acoustic-
intensity/FoM objective space and redraws that candidate's 3D blade, chord
distribution, and twist distribution. The intensity axis rescales after each
candidate with a hard upper limit of `1e-4 W/m^2`; the FoM axis remains fixed
to 0-1 so outlier candidates do not distort the objective-space view.
Feasible, infeasible, and failed evaluations use separate markers, and the
current feasible Pareto front is overlaid. The image is rendered headlessly and
overwritten after every candidate; no plotting window is opened. `filename`
sets its name inside the optimization output directory. `airfoil_points`
controls only the 3D preview resolution; it does not alter the geometry sent to
FastBEMT. Relative paths in the config are resolved from the repository root.

The current evaluation setup is:

```python
import torch

from FastBEMT import Environment, Simulation
from LFProp import ProblemOutputs
from PropGen.GAN.GAN import GAN

device = "cuda" if torch.cuda.is_available() else "cpu"
gan = GAN(latent_dim=4, noise_dim=0, device=device)

problem = ProblemOutputs(
    environment=Environment(),
    simulation=Simulation(
        revolutions=1,
        timesteps_per_revolution=100,
        device=device,
    ),
    rpm=7000,
    rpm_bounds=(5000, 15000),
    rpm_search_tolerance=1,
    gan=gan,
    n_downward_hemisphere_observers=400,
    sphere_radius=5,
    min_thrust=8,
    material_density=1700,
    material_strength=227.5,
    r_hub=0.02794,
    r_tip=0.127,
    r_tip_bounds=(0.1016, 0.1524),
    parametrization="area_spline",
    parametrization_kwargs={
        "n_spline_control_points": 6,
        "reference_blade_path": "../PropGen/Data/APC Dicts/10x7E.pkl",
        "nurbs_degree": 3,
        "nurbs_tip_closure_start_fraction": 0.8,
        "nurbs_tip_closure_p": 1.0,
        "nurbs_tip_closure_q": 2.0,
    },
    n_airfoils=5,
    airfoil_interpolation="coordinates",  # or "latent"
)
```

Providing `rpm_bounds` enables an inner BEMT-only binary search for every
candidate. RPM is not an outer optimization variable: LFProp selects the
smallest RPM in the interval that satisfies `min_thrust`, to within
`rpm_search_tolerance`, before running acoustics and stress once at that RPM.
If the upper bound cannot produce enough thrust, that RPM is used and the
candidate remains thrust-infeasible. Omitting `rpm_bounds` preserves fixed-RPM
behavior. For parametrizations other than `apc_bezier`, providing
`r_tip_bounds` appends tip radius after the shape parameters. The checked-in
`apc_bezier` setup instead derives radius from its selected nondimensional
chord distribution and fixed planform area.

The `area_spline` parametrization replaces the root/tip chord and twist formulas
with smooth B-splines. Its positive chord controls increase to one selectable
interior peak and then decrease toward the tip. The twist controls decrease
monotonically from root to tip. LFProp rescales the chord curve so its one-blade
planform area `integral(chord dr)`, evaluated only between the first and last
optimized stations, exactly matches the APC 10x7E area over the corresponding
normalized `r/R` interval. The target area is therefore recomputed when tip
radius changes. The twist curve remains within the minimum and maximum
aerodynamic twist found in that reference (approximately 12.62-46.61 degrees).
No absolute chord bounds are used. Generated sections are stacked through their
geometric midchord after twist.

The `apc_bezier` parametrization fits and optimizes chord nondimensionally as
`c/R` versus `r/R`. Its degree-9 curve uses a peak location, peak `c/R`,
root/peak and tip/peak ratios, and seven bounded shape coordinates. After a
candidate selects that curve, LFProp solves for the physical tip radius `R`
such that `integral(chord dr)` exactly equals the one-blade APC 10x7E target
area, then converts the curve to metres with `c = R (c/R)`. Consequently,
larger `c/R` values naturally produce shorter, wider blades at the same area;
tip radius is not an independent variable in this mode. The hub radius scales
with each candidate tip radius using the nominal configured `r_hub/r_tip`
ratio. The checked-in peak
`c/R` range starts at the APC-corpus 5th percentile and extends to four times
its 95th percentile (`0.16370313` to `1.25419788`) to explore that regime.

The checked-in material model represents the standard APC long-glass-fiber/PA6
composite used by the 10x7E: `1700 kg/m^3` representative density and APC's
published `33 ksi` (`227.5 MPa`) tensile strength. The stress constraint
currently uses that ultimate strength directly, without a fatigue or design
safety factor.

`ProblemOutputs` passes the design vector to PropGen, which builds the smooth
spanwise distributions, multi-anchor airfoil interpolation, tip closure, and
blade-dictionary assembly. LFProp then aligns sections through their midchords,
and enforces the reference planform area. Coordinate mode linearly interpolates
decoded anchor coordinates; latent mode SLERPs adjacent anchor codes and
decodes every blade section. LFProp then runs BEMT, evaluates F1A and
BPM at equal-area points on the downward `y < 0` hemisphere, adds their
unweighted mean-square pressures as incoherent sources, and computes
`I_a,down = integral_(S_down)(p_rms^2 dS) / (4 pi r^2 rho c)` before computing
blade stress. The denominator remains the full-sphere `4 pi r^2`; only the
integration surface is restricted. The second maximization objective returned
by `ProblemOutputs` is `-I_a,down` in `W/m^2`; Pymoo therefore minimizes the
downward contribution directly. A separate planar observer grid restores the
legacy console diagnostic `Weighted Acoustic Area @ contour_level dB(A)`. It
mirrors the computed half-grid and applies `downwards_surface_weight` exactly
as before; this reported area is not an optimization objective. Legacy
`airfoil`/`COM_shift` dictionaries are not supported.
