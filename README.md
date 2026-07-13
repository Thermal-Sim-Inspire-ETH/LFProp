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
output directory. The `[plotting]` section controls the live view. When enabled,
it appends every processed candidate to the physical contour-area/FoM objective
space and redraws that candidate's full 3D propeller. Feasible, infeasible, and
failed evaluations use separate markers, and the current feasible Pareto front
is overlaid. Close the window at any time to stop graphical updates without
stopping the optimization. `airfoil_points` controls only the 3D preview
resolution; it does not alter the geometry sent to FastBEMT. Relative paths in
the config are resolved from the repository root.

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
    gan=gan,
    n_observers_per_side=16,
    size=5,
    min_thrust=8,
    material_strength=35,
    contour_level=60,
    downwards_surface_weight=5,
)
```

`ProblemOutputs` consumes the new-format dictionaries returned directly by
`PropGen.DictGenerator.generate_blade_dict`, runs BEMT, combines F1A and BPM
OASPL levels, evaluates the contour area, and computes blade stress. Legacy
`airfoil`/`COM_shift` dictionaries are not supported.
