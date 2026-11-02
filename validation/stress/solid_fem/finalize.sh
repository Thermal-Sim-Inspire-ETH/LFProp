#!/usr/bin/env bash
set -u
stage=/tmp/lfprop_stress_validation
repo=/home/dpusino/LFProp
dest="$repo/validation/stress/solid_fem"
export MPLCONFIGDIR=/tmp/mpl-lfprop OPENBLAS_NUM_THREADS=1
printf 'Waiting for detached FEM containers\n' > "$stage/status.txt"
linear_code=$(docker wait lfprop-fem-study)
nonlinear_code=$(docker wait lfprop-fem-nonlinear)
printf 'Linear exit: %s; nonlinear exit: %s\n' "$linear_code" "$nonlinear_code" > "$stage/status.txt"
"$repo/.venv/bin/python" "$stage/beam_equilibrium.py" "$stage" "$repo" > "$stage/beam_equilibrium.log" 2>&1
"$repo/.venv/bin/python" "$stage/analyze.py" "$stage" "$repo" > "$stage/analysis.log" 2>&1
analysis_code=$?
"$repo/.venv/bin/python" "$stage/audit_cuts.py" "$stage" > "$stage/cut_equilibrium.log" 2>&1
"$repo/.venv/bin/python" "$stage/report.py" "$stage" > "$stage/report.log" 2>&1
report_code=$?
printf 'Analysis exit: %s; report exit: %s\n' "$analysis_code" "$report_code" >> "$stage/status.txt"
mkdir -p "$dest"
cp -r "$stage"/. "$dest"/
printf 'Results copied to %s\n' "$dest" >> "$dest/status.txt"
