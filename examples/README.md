# Examples

Install with `uv sync --frozen --extra examples`, then launch Jupyter in the
repository environment. Both notebooks locate the repository automatically.

- [Conventional workflow](conventional_workflow.ipynb): Cl/Cd-based BEMT,
  reconstructed surface pressure, compact F1A tonal noise, and beam stress.
- [Surface traction workflow](surface_traction_workflow.ipynb): reconstruct
  pressure and shear, integrate surface loads, and compute tonal noise and stress.
  The induction state remains the converged BEMT state; traction loads do not
  feed back into induction. Shear reconstruction is experimental.

Both use APC 10x7E at 7000 RPM in hover and include English plots without titles.
