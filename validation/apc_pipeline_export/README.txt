APC Pipeline STLs

410 counterclockwise, two-blade, non-folding APC propellers. Rotation is
counterclockwise viewed from the front, as for APC's standard tractor rotation.

The source is LFProp's local Data/APC Data and Data/APC Dicts catalog. Each decoded
section is scaled in thickness about its unchanged camber to the interpolated
PE0 thickness ratio. No area/centroid fitting is applied. The output is a
Boolean union of two blades and the cylindrical hub. Units
are metres; the rotation axis is Y after the -90 degree export rotation.

Each blade begins with 100 uniformly distributed spanwise stations. The part
of the grid in the final 10% of the span is subdivided fivefold, yielding 141
stations; each section has 250 cosine-spaced chord coordinates per surface.
At the LE/TE, coincident zero-area samples are omitted from triangulation.
Boolean operations may modify the triangulation at the hub and may simplify
very small junction triangles; see per-model simplification tolerances.

The PE0 files for some W models report negative t/c at a buried root. For those
models only, the sampled blade starts inside the hub at a positive t/c; the
hub encloses this cap. See per-model manifest fields.

Files are Propellers/APC<model>.stl and Features/APC<model>_{le,te,tip,hub}.obj.
Each STL was verified as a closed, oriented volume after float32 STL conversion
with vertex merging at 1e-10 m and checked for self-intersecting faces. Models
with initial intersection errors were retriangulated without moving section
vertices, or had their hidden root cap moved inside the hub. The manifest
records these recovery methods and excluded source models.

Excluded: 17 folding models; 17 three/four-blade models; six LH models
found in the official February 2026 archive; 20x15(WCAR-T6) and
20x18(F1-GT), at the user's request because source airfoil data are missing.
15x12E is omitted because its PE0 has no rake column and the existing
dictionary misreads its columns; no guessed rake or root was substituted.
The official February 2026 APC archive has 453 source files; the six
additional files beyond the 447 local files are all left-hand models.
manifest.json records all exclusions, the source failure and per-model details.

The original source dictionary station, chord, sweep, rake and twist columns
were checked against the corresponding modern-format PE0 table for every one
of the 410 exported models; all matched after unit conversion.

Run independently of PropKit
--------------------------
Install from the LFProp repository root:

    uv sync --frozen --extra pipeline

Generate with the desired hub heights in the FIRST export. The CSV needs a
model identifier column and a hub_thickness_mm column. Mapping uses the local
PE0 catalog, so no prior export or manifest is needed:

    uv run --frozen python validation/apc_pipeline_export/prepare_hub_heights.py heights.csv --output hub_heights_mm.json
    uv run --frozen python validation/apc_pipeline_export/export.py --hub-heights-json hub_heights_mm.json --out /tmp/apc_export --jobs 4

Or supply a JSON mapping directly, e.g. {"10x7E": 10.16}. Heights are full hub
thicknesses in millimetres. Models absent from a supplied mapping use the
E-family default of 10.16 mm; the manifest records the value and its source.
Without a height mapping, the legacy family-specific hub dimensions are used.
Add --only 10x7E to export a single model. Input files remain in Data/; no
sibling checkout or PropKit environment is used. Missing dictionaries are
parsed from PE0 and local Data/Base Airfoils, when those profiles are available.

regenerate_hubs.py is an optional batch rerun/retry tool for an existing export,
not a required second step. It uses the current Python environment and needs
an existing export manifest plus a height mapping:

    uv run --frozen python validation/apc_pipeline_export/regenerate_hubs.py --manifest /tmp/apc_export/manifest.json --heights-json hub_heights_mm.json --output /tmp/apc_revised

The catalog and output counts above describe the historical release. The
current local catalog may contain fewer source files. Historical JSON manifests
retain their original provenance paths. The old geometry audit is not maintained
by this migration and still refers to its original external source.
