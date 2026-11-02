# Examples

Run notebooks from the repository root so the checked-in `Data` paths and
generated `Datasets` and `Figures` paths resolve consistently.

- `analysis/` demonstrates the `LFProp.Propeller` and `LFProp.Analyze`
  workflow for BEMT, efficiency maps, acoustics, stress, section export, and
  VPM loading comparisons.
- `optimization/` demonstrates `LFProp.Optimize` design sampling and result
  post-processing.

For compact versus surface-panel F1A acoustics, see
[the comparison example](analysis/f1a_panel_comparison.md).

Install and launch the notebook environment with:

```powershell
uv sync --frozen --extra examples
uv run --extra examples jupyter lab
```
