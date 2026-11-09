APC Pipeline STLs

410 counterclockwise, two-blade, non-folding APC propellers. Rotation is
counterclockwise viewed from the front, as for APC's standard tractor rotation.

The source is the local PropKit APC PE0 and dictionary catalog. Each decoded
section is scaled in thickness about its unchanged camber to the interpolated
PE0 thickness ratio. No area/centroid fitting is applied. The output is a
Boolean union of two blades and the standard PropKit cylindrical hub. Units
are metres; the rotation axis is Y after PropKit's -90 degree export rotation.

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
