"""Reproduce the OpenFOAM v2512 study on three meshes; preserve all logs.

Requires local microfluidica/openfoam:2512 and dolfinx/dolfinx:stable images.
No image pulls or deletion of existing results. Use --output for a fresh run.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STRESS = HERE.parent
REPO = STRESS.parents[1]


def run(command, log):
    print("Running", " ".join(map(str, command)), flush=True)
    with log.open("w") as stream:
        subprocess.run(
            list(map(str, command)), stdout=stream, stderr=subprocess.STDOUT, check=True
        )


def foam(case, command, log, solver=False):
    mounts = ["-v", f"{case}:/case", "-w", "/case"]
    if solver:
        mounts += ["-v", f"{HERE / 'solver'}:/case-solver"]
    run(
        [
            "docker",
            "run",
            "--rm",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            *mounts,
            "--entrypoint",
            "/bin/bash",
            "microfluidica/openfoam:2512",
            "-lc",
            "source /usr/lib/openfoam/openfoam2512/etc/bashrc; " + command,
        ],
        log,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scales", type=float, nargs="+", default=[2.0, 1.5, 1.0])
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--output", type=Path, default=HERE / "mesh_study")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    foam(
        args.output, "cd /case-solver && wmake", args.output / "build.log", solver=True
    )
    rows = []
    for scale in args.scales:
        case = args.output / f"s{scale:g}"
        if case.exists():
            raise FileExistsError(f"Use a fresh output directory: {case}")
        for sub in ("0", "constant", "system"):
            (case / sub).mkdir(parents=True, exist_ok=True)
        template = HERE / "cases/gmsh"
        for sub in (
            "system/fvSchemes",
            "system/fvSolution",
            "constant/mechanicalProperties",
            "constant/thermalProperties",
        ):
            shutil.copy2(template / sub, case / sub)
        (case / "system/fvSchemes").write_text(
            (case / "system/fvSchemes")
            .read_text()
            .replace("Gauss cubic", "Gauss linear")
            .replace("default cubic", "default linear")
            .replace("uncorrected", "corrected")
        )
        (case / "system/fvSolution").write_text(
            (case / "system/fvSolution")
            .read_text()
            .replace("relTol 0.1", "relTol 0.01")
            .replace("accelerationFactor 0.01", "accelerationFactor 0.1")
        )
        header = "FoamFile { format ascii; class dictionary; object controlDict; }\n"
        (case / "system/controlDict").write_text(
            header
            + f"""application apcSolidEquilibriumFoam;
startFrom startTime;
startTime 0;
stopAt endTime;
endTime {args.iterations};
deltaT 1;
writeControl timeStep;
writeInterval 100;
writeFormat ascii;
writePrecision 12;
purgeWrite 2;
runTimeModifiable false;
"""
        )
        run(
            [
                "docker",
                "run",
                "--rm",
                "--user",
                f"{os.getuid()}:{os.getgid()}",
                "-v",
                f"{STRESS}:/stress",
                "-w",
                "/stress",
                "dolfinx/dolfinx:stable",
                "python3",
                "/stress/openfoam/scripts/mesh_case.py",
                "--geometry",
                "/stress/solid_fem/blade.geo",
                "--output",
                f"/stress/{case.relative_to(STRESS)}/blade.msh",
                "--scale",
                str(scale),
            ],
            case / "mesh.log",
        )
        foam(case, "gmshToFoam blade.msh", case / "convert.log")
        run(
            [
                sys.executable,
                HERE / "scripts/map_pressure.py",
                "--case",
                case,
                "--loads",
                STRESS / "solid_fem/loads.npz",
            ],
            case / "pressure.log",
        )
        foam(case, "checkMesh", case / "checkMesh.log")
        foam(
            case,
            "/case-solver/bin/apcSolidEquilibriumFoam",
            case / "solve.log",
            solver=True,
        )
        log = (case / "solve.log").read_text()

        def values(name):
            return [float(x) for x in re.findall(name + r"\s*=\s*([-+\deE.]+)", log)]

        peaks = values("Max sigmaEq")
        correction = values("Validation relativeCorrection")
        change = abs(peaks[-1] / peaks[-2] - 1) if len(peaks) > 1 else None
        accepted = bool(
            correction
            and correction[-1] < 1e-6
            and change is not None
            and change < 0.005
        )
        row = {
            "scale": scale,
            "cells": int(values("Validation cells")[-1]),
            "peak_cell_MPa": peaks[-1] / 1e6,
            "max_displacement_mm": values("Validation maxDisplacement")[-1] * 1000,
            "relative_correction": correction[-1],
            "last_peak_change": change,
            "iteration_converged": accepted,
            "mesh_independent": False,
            "iterations": args.iterations,
            "case": str(case.relative_to(STRESS)),
            "check_mesh_passed": "Mesh OK." in (case / "checkMesh.log").read_text(),
            **json.loads((case / "pressure_mapping.json").read_text()),
        }
        (case / "metrics.json").write_text(json.dumps(row, indent=2) + "\n")
        rows.append(row)
        (args.output / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
