"""Compare solid FEM surface stresses with LFProp and pressure-matched beam recovery."""

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from LFProp import Propeller
from LFProp.Analyze import BladeStressCalculator, Environment, Simulation
from LFProp.geometry import load_propeller_geometry

root = Path(sys.argv[1])
repo = Path(sys.argv[2])
d = np.load(root / "loads.npz")
r = d["r"]
R = float(d["tip_radius"])
p = Propeller(
    load_propeller_geometry(repo / "Data/10x7E.pkl"),
    Environment(),
    Simulation(revolutions=1, timesteps_per_revolution=100, device="cpu"),
)
calc = BladeStressCalculator(p)
sections = calc._section_geometry()
plt.style.use(["science", "no-latex"])
plt.rcParams.update(
    {"font.size": 12, "axes.prop_cycle": plt.cycler(color=plt.cm.Set1.colors)}
)
metrics = []
datasets = []
for directory in sorted(root.glob("p2_s*_combined")):
    if not (directory / "metrics.json").exists():
        continue
    m = json.loads((directory / "metrics.json").read_text())
    with np.load(directory / "solution.npz") as archive:
        z = {key: archive[key] for key in archive.files}
    order = np.argsort(z["vm"])
    cumulative = np.cumsum(z["area_weights"][order])
    cumulative /= cumulative[-1]
    m["area_weighted_p99_MPa"] = float(
        np.interp(0.99, cumulative, z["vm"][order]) / 1e6
    )
    m["area_weighted_p95_MPa"] = float(
        np.interp(0.95, cumulative, z["vm"][order]) / 1e6
    )
    metrics.append(m)
    datasets.append((m, z))
datasets.sort(key=lambda pair: pair[0]["cells"])
finest_m, z = datasets[-1]
points = z["points"]
vm = z["vm"]
weights = z["area_weights"]


def interpolate_surface(values, points):
    radial = points[:, 1]
    theta = np.deg2rad(np.interp(radial, r, d["twist"]))
    chord = np.interp(radial, r, d["chord"])
    xx = points[:, 0] + np.interp(radial, r, d["sweep"])
    zz = points[:, 2] - np.interp(radial, r, d["rake"])
    xc = (np.cos(theta) * xx - np.sin(theta) * zz) / chord
    zc = (np.sin(theta) * xx + np.cos(theta) * zz) / chord
    lo = np.clip(np.searchsorted(r, radial, side="right") - 1, 0, len(r) - 2)
    frac = (radial - r[lo]) / (r[lo + 1] - r[lo])
    output = np.zeros(len(points))
    af = d["airfoils"]
    for i in np.unique(lo):
        sel = np.flatnonzero(lo == i)
        camber = np.zeros(len(sel))
        for station, ww in ((i, 1 - frac[sel]), (i + 1, frac[sel])):
            camber += (
                ww
                * (
                    np.interp(
                        xc[sel], af[station, :101, 0][::-1], af[station, :101, 1][::-1]
                    )
                    + np.interp(xc[sel], af[station, 100:, 0], af[station, 100:, 1])
                )
                / 2
            )
        side = zc[sel] >= camber
        for upper in (True, False):
            ids = sel[side == upper]
            ix = np.arange(101) if upper else np.arange(100, 201)
            for station, ww in ((i, 1 - frac[ids]), (i + 1, frac[ids])):
                order = np.argsort(af[station, ix, 0])
                output[ids] += ww * np.interp(
                    xc[ids], af[station, ix, 0][order], values[station, ix][order]
                )
    return output


beam_on_skin = interpolate_surface(d["beam_vm"], points)
# Independent resultants from retained solid-load quadrature.
F = np.zeros((len(r), 3))
M = np.zeros_like(F)
for i, rr in enumerate(r):
    for positions, forces in (
        (points, z["pressure_vectors"]),
        (z["body_points"], z["body_vectors"]),
    ):
        sel = positions[:, 1] >= rr
        F[i] += forces[sel].sum(axis=0)
        M[i] += np.cross(positions[sel] - sections.centroids[i], forces[sel]).sum(
            axis=0
        )
normal = F[:, 1, None] / sections.areas[:, None] + calc._bending_normal_stress(
    sections, M
)
tau = calc._torsional_shear_stress(sections, M[:, 1])
matched = np.sqrt(normal**2 + 3 * tau**2)
matched_on_skin = interpolate_surface(matched, points)
threshold = 0.8
hot_fem = vm >= threshold * vm.max()
hot_beam = beam_on_skin >= threshold * beam_on_skin.max()
union = hot_fem | hot_beam
# Radial maxima in bands centred on LFProp stations; consistent full-surface comparison.
edges = np.r_[r[0], (r[:-1] + r[1:]) / 2, r[-1] + 1e-8]
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(r / R, d["beam_vm"].max(axis=1) / 1e6, label="LFProp (BEMT-Lasten)", lw=1.6)
ax.plot(r / R, matched.max(axis=1) / 1e6, label="Balken (FEM-Lasten)", ls="--")
for m, zz in datasets:
    bins = np.clip(np.digitize(zz["points"][:, 1], edges) - 1, 0, len(r) - 1)
    env = np.array(
        [
            zz["vm"][bins == i].max() if np.any(bins == i) else np.nan
            for i in range(len(r))
        ]
    )
    ax.plot(r / R, env / 1e6, label=f"FEM, {m['cells']:,} Tetraeder", lw=1)
ax.set(
    xlabel="Relativer Radius $r/R$",
    ylabel="Maximale Vergleichsspannung [MPa]",
    xlim=(0, 1),
)
ax.legend(fontsize=12)
fig.tight_layout()
fig.savefig(root / "radial_stress.png", dpi=200)
fig.savefig(root / "radial_stress.pdf")
plt.close(fig)
# Unwrapped surface comparison: tangential coordinate versus radial coordinate.
fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharex=True, sharey=True)
vmax = max(vm.max(), beam_on_skin.max()) / 1e6
for ax, vals, label in zip(axes, (beam_on_skin, vm), ("LFProp", "FEM")):
    im = ax.scatter(
        points[:, 1] / R,
        points[:, 0] * 1000,
        c=vals / 1e6,
        s=2,
        cmap="inferno",
        vmin=0,
        vmax=vmax,
        rasterized=True,
    )
    ax.set_xlabel("Relativer Radius $r/R$")
    ax.text(0.98, 0.97, label, ha="right", va="top", transform=ax.transAxes)
axes[0].set_ylabel("Tangentialkoordinate [mm]")
fig.colorbar(im, ax=axes, label="Vergleichsspannung [MPa]", shrink=0.85)
fig.savefig(root / "stress_map.png", dpi=220, bbox_inches="tight")
fig.savefig(root / "stress_map.pdf", bbox_inches="tight")
plt.close(fig)
summary = {
    "runs": metrics,
    "finest": finest_m,
    "analytical_peak_MPa": float(d["beam_vm"].max() / 1e6),
    "pressure_matched_beam_peak_MPa": float(matched.max() / 1e6),
    "peak_ratio_fem_to_analytical": float(vm.max() / d["beam_vm"].max()),
    "high_stress_threshold_fraction": threshold,
    "area_weighted_hotspot_jaccard": float(
        weights[hot_fem & hot_beam].sum() / weights[union].sum()
    ),
    "fem_hot_r_R": [
        float(points[hot_fem, 1].min() / R),
        float(points[hot_fem, 1].max() / R),
    ],
    "beam_hot_r_R": [
        float(points[hot_beam, 1].min() / R),
        float(points[hot_beam, 1].max() / R),
    ],
    "pressure_matched_force_at_peak_N": F[10].tolist(),
    "pressure_matched_moment_at_peak_Nm": M[10].tolist(),
    "original_force_at_peak_N": d["beam_force"][10].tolist(),
    "original_moment_at_peak_Nm": d["beam_moment"][10].tolist(),
    "bemt_per_blade_thrust_N": float(d["bemt_thrust"]),
    "bemt_per_blade_torque_Nm": float(d["bemt_torque"]),
    "neuralfoil_min_confidence_active": float(
        d["confidence"][d["pressure"].any(axis=(1, 2))].min()
    ),
}
(root / "summary.json").write_text(json.dumps(summary, indent=2))
np.savez_compressed(root / "matched_beam.npz", force=F, moment=M, vm=matched)
print(json.dumps(summary, indent=2))
