# LFProp

LFProp provides propeller aerodynamics, aeroacoustics, beam stress evaluation,
and generative design optimization in a Python package. The bundled APC 10x7E
reference is `Data/APC Dicts/10x7E.pkl`.

## Installation

Python 3.12 or newer is required. Create the locked environment with:

```sh
uv sync --frozen --extra examples
```

Launch Jupyter using the project environment and open either maintained notebook:

- [Conventional workflow](examples/conventional_workflow.ipynb): Cl/Cd-based
  BEMT performance, reconstructed pressure fields, compact Farassat 1A tonal
  noise, and centrifugal and bending stress.
- [Surface traction workflow](examples/surface_traction_workflow.ipynb):
  reconstructed pressure and signed shear, integrated thrust and torque,
  traction-driven tonal noise, and beam stress.

The surface traction workflow retains the converged BEMT inflow. Integrated
tractions do not feed back into induction. Shear reconstruction is experimental;
missing shear segments are omitted and surface coverage is reported. The
notebooks compute tonal noise; broadband models remain available in the package.

## Python API

```python
from LFProp import Propeller
from LFProp.Analyze import BEMT, BladeStressCalculator

propeller = Propeller.from_file("Data/APC Dicts/10x7E.pkl")
bemt = BEMT(propeller, rpm=7000, v_inf=0)
print(bemt.performance_for())
stress = BladeStressCalculator(propeller).compute_full_stress(1200.0, bemt)

pressure, shear = bemt.surface_fields_for()
loads = bemt.surface_loads_for()
print(loads.summary())
print(loads.noise([[1.0, 0.0, -1.0]]))
traction_stress = loads.stress()
```

`LFProp.Analyze` also includes BPM and Amiet broadband noise, surface-panel
and spherical-multipole tonal noise, section analysis, and deformation helpers.
Observer coordinates use metres, with rotation about the acoustic x-axis.

## Generative optimization

Configure the external airfoil checkpoint in `optimization_config.toml`, then run:

```sh
uv run lfprop-optimize optimization_config.toml
```

Geometry generation and optimization live in `LFProp.Optimize`. The bundled
configuration supports analytical planform parametrizations and multi-objective
optimization. Generated results and research utilities are kept locally.
