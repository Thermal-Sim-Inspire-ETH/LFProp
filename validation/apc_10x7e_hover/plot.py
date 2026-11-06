"""Plot the matched APC 10x7E hover comparison."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import scienceplots  # noqa: F401
from cycler import cycler

OUT = Path(__file__).resolve().parent / "results"
lf = pd.read_csv(OUT / "lfprop.csv").dropna(subset=["inflow_angle_deg"])
py = pd.read_csv(OUT / "pybemt_J0.0.csv")
z = pd.read_csv(OUT / "zbemt_960.csv")
settings = {
    "font.size": 12,
    "axes.labelsize": 12,
    "legend.fontsize": 10,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "axes.prop_cycle": cycler(color=plt.get_cmap("Set1").colors),
}
with plt.style.context(["science", "no-latex", settings]):
    fig, axs = plt.subplots(2, 2, figsize=(10, 7), sharex=True, constrained_layout=True)
    rows = [
        ("inflow_angle_deg", r"Anströmwinkel $\varphi$ [°]"),
        ("angle_of_attack_deg", r"Anstellwinkel $\alpha$ [°]"),
        ("lift_coefficient", r"Auftriebsbeiwert $c_l$ [–]"),
        ("section_thrust", r"Schub pro Radius $\mathrm{d}T/\mathrm{d}r$ [N/m]"),
    ]
    for ax, (field, label) in zip(axs.flat, rows, strict=True):
        lf_values = lf[field] / lf.dr if field == "section_thrust" else lf[field]
        py_values = py[field] / py.dr if field == "section_thrust" else py[field]
        zfield = "thrust_per_radius" if field == "section_thrust" else field
        ax.plot(lf.r / 0.127, lf_values, label="LFProp", linewidth=1.6)
        ax.plot(py.r / 0.127, py_values, label="pyBEMT", linestyle="--", linewidth=1.4)
        ax.plot(z.r / 0.127, z[zfield], label="zBEMT", linestyle="-.", linewidth=1.1)
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.18)
    for ax in axs[-1]:
        ax.set_xlabel(r"Normierter Radius $r/R$ [–]")
    axs[0, 0].legend(loc="best")
    fig.savefig(OUT / "sectional_comparison.png", dpi=180)
    fig.savefig(OUT / "sectional_comparison.pdf")
    plt.close(fig)
