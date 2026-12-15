"""Plot the updated twist law over the high-core configuration's bounds."""

import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/lfprop-matplotlib")
import tomllib
from itertools import product
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import qmc

from LFProp.Optimize.common.problem import _apc_peak_tail_twist_distribution
from LFProp.plot_style import apply_plot_style

ROOT = Path(__file__).resolve().parents[2]
with (ROOT / "optimization_high_core_config.toml").open("rb") as stream:
    config = tomllib.load(stream)
bounds = config["problem"]["parametrization_kwargs"]
keys = [
    "twist_peak_bounds",
    "twist_tip_bounds",
    "twist_peak_span_bounds",
    "twist_exponent_bounds",
]
limits = np.array([bounds[key] for key in keys] + [config["geometry"]["r_tip_bounds"]])
unit = np.vstack(
    (
        qmc.Sobol(5, scramble=True, seed=42).random_base2(14),
        list(product([0.0, 1.0], repeat=5)),
    )
)
samples = qmc.scale(unit, limits[:, 0], limits[:, 1])
x = np.linspace(0, 1, 1001)
hub = config["geometry"]["r_hub"]
curves = np.array(
    [
        _apc_peak_tail_twist_distribution(x * row[4], row[:4], r_hub=hub, r_tip=row[4])
        for row in samples
    ]
)
assert np.all(curves[:, 0] == 0.0)
assert np.isfinite(curves).all()

apply_plot_style()
fig, ax = plt.subplots(figsize=(7.2, 4.2))
color = plt.colormaps["Set1"](1)
ax.fill_between(
    x,
    curves.min(axis=0),
    curves.max(axis=0),
    color=color,
    alpha=0.23,
    label="Sampled twist envelope",
)
for i in np.linspace(0, len(curves) - 33, 30, dtype=int):
    ax.plot(x, curves[i], color=color, alpha=0.18, lw=0.65)
ax.axvspan(0, hub / limits[-1, 1], color="0.5", alpha=0.17, label="Hub (all radii)")
ax.axvspan(
    hub / limits[-1, 1],
    hub / limits[-1, 0],
    color="0.5",
    alpha=0.08,
    label="Hub edge range",
)
ax.set(
    xlabel=r"Normalized radius $r/R$",
    ylabel=r"Twist $\theta$ [deg]",
    xlim=(0, 1),
    ylim=(0, None),
)
ax.legend(frameon=False, loc="upper right", fontsize=10)
fig.tight_layout()
for suffix in ("png", "pdf"):
    fig.savefig(ROOT / "Figures" / f"twist_envelope.{suffix}", dpi=220)
print(f"{len(samples)} distributions; maximum twist: {curves.max():.2f} deg")
