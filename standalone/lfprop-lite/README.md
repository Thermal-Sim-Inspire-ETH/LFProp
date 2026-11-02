# Propeller analysis

Generate blades and analyze aerodynamics, noise and stress. Includes eleven APC
models and an example notebook. Requires Python
3.12 or newer and runs on CPU.

## Install and open the notebooks

First, install [uv](https://docs.astral.sh/uv/getting-started/installation/),
which manages the Python environment and dependencies.

On Windows, open PowerShell and run:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

On macOS or Linux, open a terminal and run:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Close and reopen the terminal after installation, then check that uv is available:

```bash
uv --version
```

Run these commands from the package folder:

```bash
uv sync --frozen --extra notebooks
uv run jupyter lab notebooks
```

Keep the terminal running. Open the complete URL printed by JupyterLab in your
browser, including its `?token=...` value.

- `analysis.ipynb`: sectional aerodynamics, blade pressure, stress and noise.

Run the notebook cells in order.

## Analyze blades

```python
from lfprop_lite import Material, available_apc, load_apc, analyze

print(available_apc())
blades = load_apc("10x7E")
# Or select several models:
# blades = load_apc(["10x5E", "10x7E", "12x6E"])

result = analyze(blades, rpm=7000, v_inf=0)
print(result.summary)
result.plot_sections()
result.plot_pressure(full_propeller=True)
result.plot_stress(full_propeller=True)
```

`analyze` accepts one blade dictionary, a list, or a named collection such as
`{"Baseline": blade_a, "Candidate": blade_b}`. Collections share plot scales and
keep their labels in the result tables. Use `result[0]` or `result["Baseline"]`
to inspect one blade in a collection.

Set material properties with `Material(density=1200, allowable_stress=40e6)` and
pass it as `material=...` to `analyze`. Density is in kg/m³ and allowable stress
is in Pa, including your safety factor. These values are examples.

Results include a performance summary, sectional data, noise levels, surface
pressure estimates and stress. Set `acoustics=False` to skip noise calculations.
Plotting methods return a Matplotlib figure and axes.

Available APC models: `8x4E`, `8x6E`, `9x45E` (9 × 4.5 inch), `9x6E`, `10x5E`,
`10x6E`, `10x7E`, `10x8E`, `11x7E`, `12x6E`, and `12x8E`. Geometries are based on
[APC geometry data](https://www.apcprop.com/technical-information/file-downloads/)
and are included in the package.

## Generate or load geometry

```python
from lfprop_lite import generate, load_blades

blade = generate(tip_radius=0.127, root_twist=35, tip_twist=10)
blades = load_blades("/path/to/SDSC/blades.pkl")
result = analyze(blades[:3], rpm=7000)
```

Generation uses a NACA 4412 airfoil with linear chord and twist by default.
Pickle files must be trusted. The SDSC file contains 10,000 blades and loads
fully into memory, so start with a small selection.

Custom blades use these fields:

| Field | Meaning |
| --- | --- |
| `r` | Increasing radial stations in metres; at least three |
| `chord` | Positive chord at each station, metres |
| `twist` | Pitch at each station, degrees |
| `airfoils` | One normalized `(points, 2)` contour per station, x/c and y/c |
| `hub_radius`, `tip_radius` | Hub and tip radii, metres |
| `n_blades` | Number of blades |
| `sweep`, `rake` | Optional tangential and axial offsets, metres; default zero |

Stations lie between hub and tip. Contours run from the trailing edge along the
upper surface to the leading edge, then back along the lower surface.

## Models and units

- **Aerodynamics:** steady BEMT with Prandtl losses and NeuralFoil section data.
  Sectional lift and drag are per blade. Use figure of merit for static operation.
- **Pressure:** a Bernoulli estimate from NeuralFoil surface-edge velocities,
  `Cp = 1 - (Ue/Uinf)**2`. Surface colors show gauge pressure in Pa, or Cp with
  `coefficient=True`. Inactive hub and tip stations are omitted.
- **Stress:** a homogeneous solid beam with centrifugal loading, aerodynamic
  bending and approximate torsion. Surface colors show von Mises stress in MPa.
- **Noise:** F1A tonal and BPM broadband predictions, combined by energy addition.
  Observer positions are in metres, with rotation about x. Surface renders use
  structural coordinates: tangential x, radial y and axial z.

Lengths are in metres, angles in degrees and rotational speed in RPM. Summary
column names include their units. `stress_margin` is allowable stress divided
by peak stress. Material properties and model suitability must match your blade.

## Tests

```bash
uv sync --frozen --extra notebooks --extra dev
uv run pytest
```
