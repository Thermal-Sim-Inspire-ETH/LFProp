# PropGen compatibility snapshot

This private snapshot preserves the model implementation needed to load the
APC-trained V9D checkpoint and encode/decode blades for `GAN-FFD/`. It includes
the inherited V5–V9D model classes and their codec helpers. Imports use the private
`LFProp._vendor.propgen` namespace to avoid depending on a sibling repository.

Source: the local PropGen working tree on 2 November 2026, based on commit
`611721a` with local changes. `PROVENANCE.json` records source paths and original
SHA-256 hashes. Formatting and imports were normalized after copying.

The V9C and V9D model/codec implementations were added from the local PropGen
working tree on 6 November 2026, based on the same commit with local changes.
`GAN/curve_fitting.py` contains only `_fit_root_constrained_curve` from V10,
which V9D uses for encoding; its import was redirected to that helper subset.

`geometry_converter.py` includes only the mesh slicing/reconstruction functions
from PropGen's `GeometryConverter.py`; STEP/CAD export and their program/library
dependencies are excluded. No PropGen training workflow is exposed by LFProp.
