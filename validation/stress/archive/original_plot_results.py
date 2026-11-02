from pathlib import Path

import matplotlib
import numpy as np
import scienceplots  # noqa: F401 - registers Matplotlib styles

matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = Path(__file__).resolve().parent
root = Path(__file__).resolve().parents[1] / "solid_fem"
d = np.load(root / "loads.npz")
r = d["r"]
R = float(d["tip_radius"])
fem = np.load(root / "p2_s0.5_combined/solution.npz")
points = fem["points"]
beam = np.load(out / "beam_on_skin.npz")["vm"]
fast = np.load(out / "comparison_skin_s2.npz")["vm"]
enriched = np.load(out / "comparison_skin_s4.npz")["vm"]
plt.style.use(["science", "no-latex"])
plt.rcParams.update(
    {
        "font.size": 12,
        "axes.labelsize": 12,
        "legend.fontsize": 12,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "axes.prop_cycle": plt.cycler(color=plt.cm.Set1.colors),
    }
)
edges = np.r_[r[0], (r[:-1] + r[1:]) / 2, r[-1] + 1e-8]
fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
for z, key, label, ls in [
    (
        np.load(out.parent / "lfprop_implementation/corrected_beam.npz"),
        "vm",
        "Korrigiertes Balkenmodell",
        "--",
    )
]:
    ax.plot(r / R, z[key].max(axis=1) / 1e6, label=label, ls=ls)
for values, label in [
    (fast, "Erweitertes Modell: schnelle Einstellung"),
    (enriched, "Erweitertes Modell: feinere Einstellung"),
    (fem["vm"], "Volumen-FEM"),
]:
    bins = np.clip(np.digitize(points[:, 1], edges) - 1, 0, len(r) - 1)
    env = np.array(
        [
            values[bins == i].max() / 1e6 if np.any(bins == i) else np.nan
            for i in range(len(r))
        ]
    )
    ax.plot(r / R, env, label=label)
ax.set(
    xlabel="Relativer Radius $r/R$",
    ylabel="Maximale von-Mises-Spannung [MPa]",
    xlim=(0, 1),
)
ax.legend()
for ext in ["png", "pdf"]:
    fig.savefig(out / f"radial_comparison.{ext}", dpi=190, bbox_inches="tight")
plt.close(fig)
y = points[:, 1]
theta = np.deg2rad(np.interp(y, r, d["twist"]))
chord = np.interp(y, r, d["chord"])
x = points[:, 0] + np.interp(y, r, d["sweep"])
z = points[:, 2] - np.interp(y, r, d["rake"])
xc = (np.cos(theta) * x - np.sin(theta) * z) / chord
zc = (np.sin(theta) * x + np.cos(theta) * z) / chord
lo = np.clip(np.searchsorted(r, y, side="right") - 1, 0, len(r) - 2)
frac = (y - r[lo]) / (r[lo + 1] - r[lo])
camber = np.zeros(len(y))
for i in np.unique(lo):
    ids = np.flatnonzero(lo == i)
    for k, w in [(i, 1 - frac[ids]), (i + 1, frac[ids])]:
        af = d["airfoils"][k]
        le = int(np.argmin(af[:, 0]))
        upper = np.interp(xc[ids], af[: le + 1, 0][::-1], af[: le + 1, 1][::-1])
        lower = np.interp(xc[ids], af[le:, 0], af[le:, 1])
        camber[ids] += w * (upper + lower) / 2
upper = zc >= camber
fig, axes = plt.subplots(
    3, 2, figsize=(13, 5), sharex=True, sharey=True, layout="constrained"
)
for row, (values, label) in enumerate(
    [
        (beam, "Korrigiertes Balkenmodell"),
        (enriched, "Erweitertes Modell"),
        (fem["vm"], "Volumen-FEM"),
    ]
):
    for col, (side, face) in enumerate(
        [
            (upper, "Oberseite: Ansicht von außen"),
            (~upper, "Unterseite: Ansicht von außen"),
        ]
    ):
        ax = axes[row, col]
        ids = np.flatnonzero(side)
        ids = ids[np.argsort(values[ids])]
        im = ax.scatter(
            y[ids] * 1000,
            (-1 if col == 0 else 1) * points[ids, 0] * 1000,
            c=values[ids] / 1e6,
            s=2,
            cmap="inferno",
            vmin=0,
            vmax=160,
            rasterized=True,
        )
        ax.set_aspect("equal")
        ax.set_xlim(0, R * 1000)
        ax.text(
            0.98,
            0.97,
            label + "\n" + face,
            transform=ax.transAxes,
            ha="right",
            va="top",
            bbox=dict(facecolor="white", alpha=0.85, edgecolor="none"),
        )
        ax.set_ylabel("$x_B=-x$ [mm]" if col == 0 else "$x_B=x$ [mm]")
        if row == 2:
            ax.set_xlabel("Radialkoordinate $r$ [mm]")
fig.colorbar(im, ax=axes, label="Von-Mises-Spannung [MPa]", shrink=0.7)
for ext in ["png", "pdf"]:
    fig.savefig(out / f"surface_comparison.{ext}", dpi=190, bbox_inches="tight")
plt.close(fig)
