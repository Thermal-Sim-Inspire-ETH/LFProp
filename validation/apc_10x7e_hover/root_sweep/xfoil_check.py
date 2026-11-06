"""Run XFOIL section-polar checks at the hover multi-root region.

Only saved XFOIL polar points are treated as converged. XFOIL and NeuralFoil
are related models: this is not independent experimental or 3-D validation.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from LFProp import Propeller

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "results" / "xfoil"
XFOIL = Path("/tmp/lfprop-xfoil/usr/bin/xfoil")
PRELOAD = Path("/tmp/lfprop_xfoil_fpe.so")


def run(ratio):
    propeller = Propeller.from_file(ROOT / "Data/10x7E.pkl")
    g = propeller.geometry
    radius = ratio * g["tip_radius"]
    index = int(
        np.clip(np.searchsorted(g["r"], radius, side="right") - 1, 0, len(g["r"]) - 2)
    )
    t = (radius - g["r"][index]) / (g["r"][index + 1] - g["r"][index])
    coords = (1 - t) * g["airfoils"][index] + t * g["airfoils"][index + 1]
    chord = (1 - t) * g["chord"][index] + t * g["chord"][index + 1]
    omega = 7000 * np.pi / 30
    re = round(
        propeller.environment.rho * omega * radius * chord / propeller.environment.mu,
        -3,
    )
    mach = round(omega * radius / propeller.environment.a_inf, 2)
    work = OUT / f"rR_{ratio:.6f}"
    work.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        work / "foil.dat", coords, header="APC 10x7E interpolated section", comments=""
    )
    polar = work / "polar.txt"
    if polar.exists():
        polar.unlink()
    commands = (
        f"PLOP\nG\n\nLOAD foil.dat\nPANE\nOPER\nVISC {re:.0f}\n"
        f"MACH {mach:.2f}\nITER 160\nVPAR\nN 9\nVACC 0\n\n"
        "PACC\npolar.txt\n\nASEQ 0 22 0.25\n\nQUIT\n"
    )
    env = dict(os.environ, LD_PRELOAD=str(PRELOAD))
    try:
        result = subprocess.run(
            [str(XFOIL)],
            input=commands,
            text=True,
            cwd=work,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=60,
        )
        log, status = result.stdout, result.returncode
    except subprocess.TimeoutExpired as exc:
        log = exc.stdout or b""
        if isinstance(log, bytes):
            log = log.decode(errors="replace")
        status = "timeout"
    (work / "run.log").write_text(log)
    rows = []
    if polar.exists():
        for line in polar.read_text().splitlines():
            try:
                values = [float(v) for v in line.split()]
            except ValueError:
                continue
            if len(values) >= 7:
                rows.append(values[:7])
    table = pd.DataFrame(
        rows, columns=["alpha", "CL", "CD", "CDp", "CM", "Top_Xtr", "Bot_Xtr"]
    )
    table.to_csv(work / "polar.csv", index=False)
    report = {
        "r_over_R": ratio,
        "reynolds_bin": re,
        "mach_bin": mach,
        "exit_code": status,
        "saved_points": len(table),
        "near_roots_11_16_deg": table[
            (table.alpha >= 11) & (table.alpha <= 16)
        ].alpha.tolist(),
    }
    (work / "metadata.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    p = Propeller.from_file(ROOT / "Data/10x7E.pkl")
    ratios = [
        0.478,
        0.482,
        float(p.geometry["r"][21] / p.geometry["tip_radius"]),
        0.490,
        0.498,
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        reports = list(pool.map(run, ratios))
    (OUT / "summary.json").write_text(json.dumps(reports, indent=2) + "\n")
    for report in reports:
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
