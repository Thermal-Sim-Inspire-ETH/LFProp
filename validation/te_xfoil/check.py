"""XFOIL checks of APC 10x7E sections at 7000 RPM, static conditions."""

import concurrent.futures
import json
import os
import subprocess
from pathlib import Path

import aerosandbox as asb
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from LFProp import Propeller
from LFProp.Analyze import BEMT
from LFProp.geometry import load_propeller_geometry, with_trailing_edge_thickness

OUT = Path(__file__).resolve().parent


def read(path):
    rows = []
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                v = [float(x) for x in line.split()]
                if len(v) >= 7:
                    rows.append(v[:7])
            except ValueError:
                pass
    return pd.DataFrame(
        rows, columns=["alpha", "CL", "CD", "CDp", "CM", "Top_Xtr", "Bot_Xtr"]
    )


def main():
    raw = load_propeller_geometry("Data/10x7E.pkl")
    smooth = with_trailing_edge_thickness(raw)
    baseline = BEMT(Propeller(raw), rpm=7000, v_inf=0, calculate_boundary_layer=False)
    jobs = []
    for i in [25, 30, 35, 40]:
        section = dict(baseline._build_sections(7000.0))[i]
        re = round(section.re, -3)
        mach = round(section.ma, 0)
        for name, g in [("original", raw), ("smooth", smooth)]:
            p = np.asarray(g["airfoils"][i])
            jobs.append((i, name, p, re, mach))
        p = (
            asb.Airfoil(coordinates=smooth["airfoils"][i])
            .normalize()
            .to_kulfan_airfoil(n_weights_per_side=8, normalize_coordinates=False)
            .to_airfoil()
            .coordinates
        )
        jobs.append((i, "smooth_kulfan", p, re, mach))

    def run(job):
        i, name, p, re, mach = job
        work = OUT / f"section{i}_{name}"
        work.mkdir(exist_ok=True)
        np.savetxt(work / "foil.dat", p, header=f"{name}_{i}", comments="")
        polar = work / "polar.txt"
        if (work / "run.log").exists():
            table = read(polar)
            table.to_csv(work / "polar.csv", index=False)
            meta = json.loads((work / "metadata.json").read_text())
            meta["converged"] = len(table)
            (work / "metadata.json").write_text(json.dumps(meta, indent=2))
            return meta
        if polar.exists():
            polar.unlink()
        commands = f"PLOP\nG\n\nLOAD foil.dat\nPANE\nOPER\nVISC {re}\nMACH {mach}\nITER 150\nVPAR\nN 9\nVACC 0\n\nPACC\npolar.txt\n\nASEQ 0 16 0.25\n\nQUIT\n"
        (work / "commands.txt").write_text(commands)
        try:
            r = subprocess.run(
                ["/tmp/lfprop-xfoil/usr/bin/xfoil"],
                input=commands,
                text=True,
                cwd=work,
                env=dict(os.environ, LD_PRELOAD="/tmp/lfprop_xfoil_fpe.so"),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=40,
            )
            log = r.stdout
            status = r.returncode
        except subprocess.TimeoutExpired as e:
            log = e.stdout or b""
            log = log.decode(errors="replace") if isinstance(log, bytes) else log
            status = "timeout"
        (work / "run.log").write_text(log)
        table = read(polar)
        table.to_csv(work / "polar.csv", index=False)
        meta = dict(
            section=i,
            variant=name,
            Re=re,
            Mach=mach,
            status=status,
            converged=len(table),
        )
        (work / "metadata.json").write_text(json.dumps(meta, indent=2))
        print(meta, flush=True)
        return meta

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        metadata = list(pool.map(run, jobs))
    pd.DataFrame(metadata).to_csv(OUT / "coverage.csv", index=False)
    plt.style.use(["science", "no-latex"])
    plt.rcParams.update(
        {"font.size": 12, "axes.prop_cycle": plt.cycler(color=plt.cm.Set1.colors)}
    )
    fig, axes = plt.subplots(2, 4, figsize=(15, 7), layout="constrained")
    comparisons = []
    labels = ["Original", "Glatter Übergang", "Glatter Übergang: Kulfan"]
    for col, i in enumerate([25, 30, 35, 40]):
        sec = dict(baseline._build_sections(7000.0))[i]
        re = round(sec.re, -3)
        ma = round(sec.ma, 0)
        for name, label, color in zip(
            ["original", "smooth", "smooth_kulfan"], labels, plt.cm.Set1.colors
        ):
            table = (
                pd.read_csv(OUT / f"section{i}_{name}" / "polar.csv")
                .set_index("alpha")
                .sort_index()
            )
            for row, key in enumerate(["CL", "CD"]):
                curve = table[key].reindex(np.arange(0, 16.001, 0.25))
                axes[row, col].plot(
                    curve.index, curve, ".-", ms=2, label=label, color=color
                )
            # Compare direct NeuralFoil with XFOIL at exactly 8 degrees.
            if 8.0 in table.index:
                g = raw if name == "original" else smooth
                nf = asb.Airfoil(coordinates=g["airfoils"][i]).get_aero_from_neuralfoil(
                    alpha=8, Re=re, mach=ma, n_crit=9
                )
                comparisons.append(
                    dict(
                        section=i,
                        r_R=raw["r"][i] / raw["tip_radius"],
                        variant=name,
                        Re=re,
                        alpha=8,
                        XFOIL_CL=table.loc[8, "CL"],
                        XFOIL_CD=table.loc[8, "CD"],
                        NeuralFoil_CL=float(np.asarray(nf["CL"]).item()),
                        NeuralFoil_CD=float(np.asarray(nf["CD"]).item()),
                    )
                )
        axes[0, col].text(
            0.04,
            0.94,
            f"$r/R={raw['r'][i] / raw['tip_radius']:.2f}$\n$Re={re:.0f}$",
            transform=axes[0, col].transAxes,
            va="top",
        )
        for row in range(2):
            ax = axes[row, col]
            ax.set_xlabel("Anstellwinkel [°]")
            ax.set_ylabel(["Auftriebsbeiwert $C_L$", "Widerstandsbeiwert $C_D$"][row])
            ax.grid(alpha=0.2)
    axes[0, 0].legend(loc="upper left", bbox_to_anchor=(0, 1.3), ncol=3)
    fig.savefig(OUT / "polars.png", dpi=170)
    fig.savefig(OUT / "polars.pdf")
    pd.DataFrame(comparisons).to_csv(OUT / "comparison_at_8deg.csv", index=False)
    print(pd.DataFrame(comparisons).to_string(index=False))


if __name__ == "__main__":
    main()
