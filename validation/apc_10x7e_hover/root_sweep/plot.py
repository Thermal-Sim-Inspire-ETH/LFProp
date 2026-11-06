"""Plot radial root branches, confidence, and the midspan XFOIL polar."""

from pathlib import Path

import aerosandbox as asb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scienceplots  # noqa: F401
from cycler import cycler
from threadpoolctl import threadpool_limits

from LFProp import Propeller

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "results"
r = pd.read_csv(OUT / "roots.csv")
a = pd.read_csv(OUT / "outward.csv")
b = pd.read_csv(OUT / "inward.csv")
xroots = pd.read_csv(OUT / "xfoil_roots.csv")
p = Propeller.from_file(ROOT / "Data/10x7E.pkl")
g = p.geometry
section = 21
radius = g["r"][section] / g["tip_radius"]
xfoil = pd.read_csv(OUT / "xfoil" / f"rR_{radius:.6f}" / "polar.csv")
alpha = np.linspace(8, 20, 121)
with threadpool_limits(1, user_api="blas"):
    nf = asb.Airfoil(coordinates=g["airfoils"][section]).get_aero_from_neuralfoil(
        alpha=alpha,
        Re=79000,
        mach=0.13,
        model_size="xxxlarge",
        n_crit=9,
        xtr_upper=1,
        xtr_lower=1,
    )
pd.DataFrame(
    {
        "alpha": alpha,
        "CL": nf["CL"],
        "CD": nf["CD"],
        "confidence": nf["analysis_confidence"],
    }
).to_csv(OUT / "neuralfoil_section21_polar.csv", index=False)
style = {
    "font.size": 12,
    "axes.labelsize": 12,
    "legend.fontsize": 9,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "axes.prop_cycle": cycler(color=plt.get_cmap("Set1").colors),
}
with plt.style.context(["science", "no-latex", style]):
    fig, axs = plt.subplots(3, 1, figsize=(8, 9.5), constrained_layout=True)
    axs[0].scatter(
        r.r_over_R, r.phi_deg, c="0.68", s=6, label="Alle Nullstellen", zorder=1
    )
    axs[0].plot(a.r_over_R, a.phi_deg, label="Fortsetzung nach außen", lw=1.6)
    axs[0].plot(b.r_over_R, b.phi_deg, label="Fortsetzung nach innen", ls="--", lw=1.6)
    axs[0].scatter(
        xroots.r_over_R,
        xroots.phi_deg,
        marker="D",
        s=22,
        c="#984ea3",
        label="XFOIL-Polaren",
        zorder=5,
    )
    axs[0].axvline(radius, c="0.4", lw=0.6, ls=":")
    axs[0].set_ylabel(r"Anströmwinkel $\varphi$ [°]")
    axs[0].legend(ncol=2, loc="lower right")
    axs[1].scatter(r.r_over_R, r.confidence, c="0.68", s=6)
    axs[1].plot(a.r_over_R, a.confidence, lw=1.6)
    axs[1].plot(b.r_over_R, b.confidence, ls="--", lw=1.6)
    axs[1].axvline(radius, c="0.4", lw=0.6, ls=":")
    axs[1].set_ylabel("NeuralFoil-Konfidenz [–]")
    axs[1].set_xlabel(r"Normierter Radius $r/R$ [–]")
    axs[2].plot(alpha, nf["CL"], label="NeuralFoil", lw=1.6)
    # Marker-only display avoids hiding missing XFOIL angles by line interpolation.
    axs[2].plot(
        xfoil.alpha, xfoil.CL, ls="none", marker=".", ms=3, label="XFOIL, konvergiert"
    )
    mid = r[np.isclose(r.r_over_R, radius, atol=1e-9)]
    for i, row in enumerate(mid.itertuples()):
        axs[2].axvline(
            row.alpha_deg, c="0.4", lw=0.7, ls=":" if not row.stable_iteration else "--"
        )
    axs[2].set_xlim(10, 18)
    axs[2].set_xlabel(r"Anstellwinkel $\alpha$ [°]")
    axs[2].set_ylabel(r"Auftriebsbeiwert $c_l$ [–]")
    axs[2].legend(loc="best")
    for ax in axs:
        ax.grid(True, alpha=0.2)
    fig.savefig(OUT / "root_branches.png", dpi=180)
    fig.savefig(OUT / "root_branches.pdf")
    plt.close(fig)
