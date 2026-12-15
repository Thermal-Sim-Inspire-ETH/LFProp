# APC geometry compatibility snapshot

This private snapshot contains the parser, blade geometry, and STL meshing
helpers required by `validation/apc_pipeline_export/`. It was copied from the
local PropKit working tree on 16 November 2026. Original source SHA-256 hashes
are recorded in `PROVENANCE.json`; no source commit was available.

Internal relative imports remain local to this package. APCParser now reads
only LFProp's `Data/Base Airfoils` or an explicitly supplied profile directory;
it does not search sibling repositories. No PropKit installation is required.
Install the optional `pipeline` dependencies for STL generation. Parsing alone
does not import the optional mesh libraries.
