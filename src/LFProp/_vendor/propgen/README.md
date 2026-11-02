# PropGen compatibility snapshot

This private snapshot preserves the model implementation needed to load the
V9B checkpoint and encode/decode blades for `GAN-FFD/`. It includes the inherited
V5–V9 model classes and their codec helpers. Imports use the private
`LFProp._vendor.propgen` namespace to avoid depending on a sibling repository.

Source: the local PropGen working tree on 2 November 2026, based on commit
`611721a` with local changes. `PROVENANCE.json` records source paths and original
SHA-256 hashes. Formatting and imports were normalized after copying.

`geometry_converter.py` includes only the mesh slicing/reconstruction functions
from PropGen's `GeometryConverter.py`; STEP/CAD export and their program/library
dependencies are excluded. No PropGen training workflow is exposed by LFProp.
