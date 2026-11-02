# Transfer to another computer

Clone the repository, then run from its root:

```sh
git clone https://github.com/Thermal-Sim-Inspire-ETH/LFProp.git
cd LFProp
uv sync --frozen --extra dev --extra examples
uv run --frozen pytest -q
```

Install Git and uv first. Python 3.12 or newer is required. Recreate `.venv`
on the destination; virtual environments contain machine-specific paths.

## GAN–FFD

GAN–FFD now includes its PropGen model code, mesh converter, and V9B checkpoint.
After cloning or pulling LFProp, run:

```sh
uv sync --frozen --extra gan-ffd
uv run --frozen GAN-FFD/run.py --mode alternating
```

No sibling PropGen checkout or external CAD program is needed for this workflow.
The separate airfoil-based `optimization_config.toml` still needs its configured
airfoil checkpoint, which is available in the dependency archive below.

## Local data snapshot (2 November 2026)

Git includes the source, tests, configurations, compact reference geometry,
examples, and tracked validation studies. These additional files were prepared
on the source computer under `/tmp`; copy them before clearing temporary files:

- `LFProp-local-data-2026-11-02.tar.gz`: ignored datasets, optimization results,
  figures, and FEM solution outputs from LFProp.
- `LFProp-local-data-2026-11-02.json`: the archive inventory, original file sizes,
  and file count.
- `LFProp-PropGen-dependencies-2026-11-02.tar.gz`: a snapshot of the sibling
  PropGen source and setup files plus both configured model checkpoints.

These archives are separate from GitHub. They omit environments, caches,
build products, and temporary external solver installations.

Extract the local data archive **inside the new LFProp checkout**:

```sh
tar -xzf /path/to/LFProp-local-data-2026-11-02.tar.gz -C /path/to/LFProp
```

Extract the PropGen archive into the directory **containing** LFProp so that
`LFProp/` and `PropGen/` are siblings:

```sh
tar -xzf /path/to/LFProp-PropGen-dependencies-2026-11-02.tar.gz -C /path/to/projects
cd /path/to/projects/PropGen
uv sync --frozen
```

The generative config uses
`../PropGen/Models/Airfoils/large_camber_thickness_cst_v3/latent4/checkpoint_50000.pth`.
The archived V9B checkpoint is also included directly in the current LFProp
checkout under `GAN-FFD/models/`; GAN–FFD does not use this archive.
The PropGen archive is a dependency snapshot, not a backup of that separate
repository's Git history or other research data.

## Verification and optional workflows

From the LFProp root:

```sh
uv run --frozen --extra dev ruff check .
uv run --frozen --extra dev ruff format --check .
uv run --frozen --extra dev pytest -q
uv run --frozen --extra dev pytest -q GAN-FFD/tests
```

The standalone package has its own lockfile and environment:

```sh
cd standalone/lfprop-lite
uv sync --frozen --extra dev --extra notebooks
uv run --frozen pytest -q
```

FEM, OpenFOAM, XFOIL, GPU, and external BEMT studies need their separately
installed solvers. Follow the relevant `validation/` README files; historical
XFOIL studies use temporary executable paths that must be adapted on the new
computer. CPU regression tests do not validate these external installations.
