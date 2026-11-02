"""Generate section XFOIL polars at LFProp's actual polar query conditions.

Run baseline.py first. All paths can be overridden on the command line.
Only rows saved by XFOIL (converged solutions) are accepted.
"""

import argparse
import concurrent.futures
import json
import os
import pickle
import subprocess

import numpy as np
import pandas as pd
from baseline import BLADE, OUT


def read_polar(path):
    if not path.exists():
        return pd.DataFrame(
            columns=["alpha", "CL", "CD", "CDp", "CM", "Top_Xtr", "Bot_Xtr"]
        )
    lines = path.read_text().splitlines()
    rows = []
    for line in lines:
        values = line.split()
        if len(values) < 7:
            continue
        try:
            rows.append([float(v) for v in values[:7]])
        except ValueError:
            pass
    return pd.DataFrame(
        rows, columns=["alpha", "CL", "CD", "CDp", "CM", "Top_Xtr", "Bot_Xtr"]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xfoil", default="/tmp/lfprop-xfoil/usr/bin/xfoil")
    parser.add_argument("--preload", default="/tmp/lfprop_xfoil_fpe.so")
    args = parser.parse_args()
    blade = pickle.loads(BLADE.read_bytes())
    rpm = blade["design_rpm"]
    omega = rpm * np.pi / 30
    jobs = []
    for j in (0.0, 0.3, 0.6):
        frame = pd.read_csv(OUT / f"lfprop_vectorized_J{j:.1f}.csv")
        v_inf = j * rpm / 60 * 2 * blade["tip_radius"]
        for row in frame.itertuples():
            if not np.isfinite(row.inflow_angle_deg):
                continue
            re = round(1.225 * np.hypot(v_inf, omega * row.r) * row.chord / 1.81e-5, -3)
            jobs.append((j, row.section, re))

    def run(job):
        j, section, re = job
        work = OUT / "xfoil" / f"J{j:.1f}_section{section:02d}"
        work.mkdir(parents=True, exist_ok=True)
        if (work / "metadata.json").exists():
            return json.loads((work / "metadata.json").read_text())
        np.savetxt(
            work / "foil.dat",
            blade["airfoils"][section],
            header=f"blade01_section{section:02d}",
            comments="",
        )
        status = []
        for name, start, stop, step in [
            ("positive", 0, 40, 0.5),
            ("negative", 0, -40, -0.5),
        ]:
            polar_path = work / f"{name}.txt"
            # Separate processes prevent a stalled positive sweep contaminating
            # the negative sweep. PANE uses 160 nodes, Ncrit=9, free transition.
            if polar_path.exists():
                polar_path.unlink()
            commands = (
                f"PLOP\nG\n\nLOAD foil.dat\nPANE\nOPER\nVISC {re:.0f}\n"
                f"MACH 0\nITER 120\nVPAR\nN 9\nVACC 0\n\n"
                f"PACC\n{name}.txt\n\nASEQ {start} {stop} {step}\n\nQUIT\n"
            )
            env = dict(os.environ, LD_PRELOAD=args.preload)
            try:
                result = subprocess.run(
                    [args.xfoil],
                    input=commands,
                    text=True,
                    cwd=work,
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    timeout=45,
                )
                log, code = result.stdout, result.returncode
            except subprocess.TimeoutExpired as error:
                log = error.stdout or b""
                if isinstance(log, bytes):
                    log = log.decode(errors="replace")
                code = "timeout"
            (work / f"{name}.log").write_text(log)
            status.append(code)
        table = pd.concat(
            [read_polar(work / f"{s}.txt") for s in ("positive", "negative")]
        )
        table = table.drop_duplicates("alpha").sort_values("alpha")
        table.to_csv(work / "polar.csv", index=False)
        meta = dict(
            J=j,
            section=int(section),
            Re=re,
            Mach=0.0,
            ncrit=9,
            panels=160,
            vacc=0,
            converged_rows=len(table),
            attempted_unique_rows=161,
            exit_codes=status,
        )
        (work / "metadata.json").write_text(json.dumps(meta, indent=2))
        return meta

    metadata = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for i, meta in enumerate(pool.map(run, jobs), 1):
            metadata.append(meta)
            print(
                f"{i}/{len(jobs)} J={meta['J']} section={meta['section']}: "
                f"{meta['converged_rows']}/161 points; {meta['exit_codes']}",
                flush=True,
            )
    pd.DataFrame(metadata).to_csv(OUT / "xfoil_coverage.csv", index=False)


if __name__ == "__main__":
    main()
