# Stress model and validation

This is the single entry point for the structural work. Production code lives
in `src/LFProp/Analyze/`; geometry-specific cases, results and figures live here.

| Location | Contents / status |
|---|---|
| `figures/` | Current presentation figures, PNG and PDF, plus provenance |
| `plot_results.py` | Reproducible figure generator using frozen loads |
| `enriched/` | Analytical model refinement, field comparison and timing |
| `analytical_refinement/` | Latest section/span/order sweep with recorded preparation and repeated-call times |
| `apc_sweep/` | 55 APC blade/RPM cases: FEM/enriched peak-stress scatter, 3D peak-location distance histogram, data and batch timings |
| `solid_fem/` | Independent DOLFINx quadratic solid FEM; four mesh levels |
| `openfoam/` | Existing OpenFOAM cases and stopped, incomplete work; see its README |
| `batch/` | Structural batching benchmark and historical baselines |
| `archive/` | Earlier beam checks, preliminary linear tetrahedra, old plots and recovered plotting source |

## Production formulation

Optimization defaults to `stress_model = "enriched"`: coupled polynomial
section deformation and warping on the actual airfoil polygons, quadratic
span interpolation and full isotropic 3D stress recovery. It uses order 4 and
two subdivisions per original span interval. Set `stress_model = "beam"` for
the legacy equivalent-ellipse beam formulation. Material defaults are
1700 kg/m³, E = 21.37 GPa and nu = 0.35; E and nu are configurable.

The thrust check precedes structural preparation in both scalar and population
evaluation. Any failed operating condition skips stress and acoustics.
Reference calibration uses the same selected stress formulation as candidates.
With the APC reference configuration, feasibility requires peak von Mises
stress no greater than the reference at **every** operating condition:
`max_j(sigma_candidate,j / sigma_reference,j - 1) <= 0`.
The constraint uses all unaveraged recovery samples, including both traces at
span knots; preview stress is mapped separately onto the native section grid.

## Presentation figures

- [Surface comparison](figures/surface_comparison.png): analytical (left) and
  solid FEM (right); upper surface (top) and lower surface (bottom), one shared
  stress scale and a colourbar spanning the full plot height. The analytical
  model uses order 4/four subdivisions here.
- [Surface stress](figures/surface_stress.png): both sides of the analytical blade.
- [Deformed blade](figures/deformed_blade.png): orthographic section contours,
  undeformed (grey dashed) and deformed (blue), displacement scale **1**.
- [Pressure distribution](figures/pressure_distribution.png): undeformed
  section contours coloured by frozen surface gauge pressure in kPa, with
  green centrifugal-stress arrows. The pressure colour scale is capped at
  −2 to +2 kPa; colourbar extensions indicate values beyond these limits.
  Arrow lengths are schematic and scaled
  by the outboard centrifugal force divided by the section area.
- [Static deformation](figures/static_deformation.png): undeformed/deformed
  leading and trailing edges in side view, displacement scale **1**.
- [Mesh refinement](figures/mesh_independence.png): solid FEM mesh refinement
  and analytical polynomial/span refinement, clearly separated.
- [Analytical refinement and timing](analytical_refinement/plots/analytical_refinement.png):
  14 settings covering polynomial orders 2–8 and 51–401 structural section
  planes, with current preparation and repeated-call timings. See the
  [recorded study](analytical_refinement/README.md) and its CSV/JSON tables.
  The refined sampled peak reaches 109.11 MPa; peak mesh independence is
  not established.

*Oberflächenspannungen: APC 10×7E bei 7000 min⁻¹ im Schwebeflug; analytisches
Modell und quadratische Volumen-FEM unter eingefrorenen aerodynamischen Lasten.*

*Statische Verformung: analytisches Modell, Verformungsfaktor 1; gestrichelt die
unverformten Querschnitte, blau die verformten Querschnitte.*

Regenerate all current figures from the repository root:

```bash
MPLCONFIGDIR=/tmp/lfprop-mpl .venv/bin/python validation/stress/plot_results.py
```

Requires the project environment plus `scienceplots` (the `examples` extra).
No Docker, meshing or new aerodynamic solve is used for figure generation.
The script uses `solid_fem/loads.npz`, the saved finest solid solution and the
production enriched API. It records settings in `figures/provenance.json`.

*Druckverteilung: eingefrorener Oberflächendruck relativ zum Umgebungsdruck
in kPa; grüne Pfeile zeigen die schematisch skalierte Zentrifugalspannung.*

## Interpretation and refinement

At 7000 RPM, order 4/four span subdivisions gives a sampled analytical peak of
99.10 MPa and maximum displacement of 11.67 mm. The finest saved quadratic
solid FEM gives 98.99 MPa and a sampled maximum displacement of 11.60 mm.
Agreement of those values does not certify local stress convergence: the
sharp neck transition and unaveraged span traces remain refinement-sensitive.
The refinement figure is evidence of mesh sensitivity, not a claim of proven
mesh independence. See [the detailed study](enriched/README.md) for equilibrium
errors and limitations. Both models assume homogeneous isotropic linear
elasticity and frozen loads; the large deflection is a linear prediction.

The FEM comparison is interpolated in radius/chord coordinates onto the
connected analytical surface for display. The FEM quadrature cloud does not
reach the exact geometric edge, so boundary colours use nearest sample
extension. This display interpolation is **not** used for peak/error metrics;
those retain the original FEM quadrature samples and area weights.

## Original figure provenance and edge correction

The old `surface_comparison.png` came from
`Artifacts/lfprop_enriched/plot_results.py`, executed on 2026-10-23 at
16:03:54 UTC. That file was omitted when artifacts were copied into validation.
Its source was recovered from session history and saved as
`archive/original_plot_results.py` for provenance; it is not the current entry
point and retains its original paths.

The original surface plot used `scatter(..., s=2)` at FEM surface quadrature
points. Individual marker coverage created the apparent trailing-edge notches.
The current script uses explicit span/contour connectivity, draws the actual
boundary, and keeps separate stress traces at shared span knots. Historical
figures are under `archive/previous_figures/`; `figures/` contains the maintained
presentation set.
