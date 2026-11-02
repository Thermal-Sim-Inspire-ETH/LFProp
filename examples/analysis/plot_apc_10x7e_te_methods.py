"""Compare linear and endpoint-only 2% trailing-edge changes (no defaults changed)."""

import copy
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import aerosandbox as asb
import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # noqa: F401
from scipy.interpolate import PchipInterpolator

from LFProp import Propeller
from LFProp.Analyze import BEMT
from LFProp.geometry import load_propeller_geometry, with_trailing_edge_thickness

OUT = Path(__file__).with_name("plots")


def endpoint_only(profile):
    result = np.asarray(profile, dtype=float).copy()
    midpoint = 0.5 * (result[0, 1] + result[-1, 1])
    chord = max(result[0, 0], result[-1, 0]) - result[:, 0].min()
    result[0, 1] = midpoint + 0.01 * chord
    result[-1, 1] = midpoint - 0.01 * chord
    return result


def main():
    OUT.mkdir(exist_ok=True)
    raw = load_propeller_geometry("Data/10x7E.pkl")
    endpoints = copy.deepcopy(raw)
    for i, r in enumerate(raw["r"]):
        if r > raw["hub_radius"]:
            endpoints["airfoils"][i] = endpoint_only(raw["airfoils"][i])
    # Densify the original surfaces before applying the localized blend so the
    # five-percent transition is resolved instead of drawing five long segments.
    dense = copy.deepcopy(raw)
    profiles = []
    for profile in raw["airfoils"]:
        profile = np.asarray(profile)
        le = int(np.argmin(profile[:, 0]))
        sides = []
        for side in [profile[: le + 1][::-1], profile[le:]]:
            x, indices = np.unique(side[:, 0], return_index=True)
            grid = np.unique(np.r_[x, np.linspace(max(x[0], 0.95), x[-1], 151)])
            sides.append(
                np.column_stack((grid, PchipInterpolator(x, side[indices, 1])(grid)))
            )
        profiles.append(np.concatenate((sides[0][::-1], sides[1][1:])))
    # Section point counts may differ after adding the dense transition grid.
    dense["airfoils"] = profiles
    smooth = copy.deepcopy(dense)
    from LFProp.geometry import set_airfoil_trailing_edge_thickness

    for i, r in enumerate(raw["r"]):
        if r > raw["hub_radius"]:
            smooth["airfoils"][i] = set_airfoil_trailing_edge_thickness(
                dense["airfoils"][i]
            )
    variants = [dense, endpoints, smooth]
    labels = ["Original", "2 %: nur Endpunkte", "2 %: glatter Übergang"]
    plt.style.use(["science", "no-latex"])
    plt.rcParams.update(
        {"font.size": 12, "axes.prop_cycle": plt.cycler(color=plt.cm.Set1.colors)}
    )
    fig, axes = plt.subplots(2, 2, figsize=(12, 6), layout="constrained")
    for row, target in enumerate([0.58, 0.83]):
        i = int(np.argmin(np.abs(np.asarray(raw["r"]) / raw["tip_radius"] - target)))
        for g, label, color in zip(variants, labels, plt.cm.Set1.colors):
            p = np.asarray(g["airfoils"][i])
            for col in range(2):
                ax = axes[row, col]
                ax.plot(p[:, 0], p[:, 1], label=label, color=color)
                if col:
                    ax.plot(p[[0, -1], 0], p[[0, -1], 1], ":", color=color)
            axes[row, 1].plot(p[[0, -1], 0], p[[0, -1], 1], "o", ms=4, color=color)
        for col in range(2):
            ax = axes[row, col]
            ax.set_xlabel("Sehnenkoordinate $x/c$")
            ax.set_ylabel("Profilhöhe $y/c$")
            ax.text(
                0.03,
                0.93,
                f"$r/R = {raw['r'][i] / raw['tip_radius']:.2f}$",
                transform=ax.transAxes,
                va="top",
            )
            ax.grid(alpha=0.2)
        axes[row, 0].set_aspect("equal", adjustable="datalim")
        axes[row, 1].set_xlim(0.94, 1.003)
        axes[row, 1].set_ylim(-0.013, 0.021)
        axes[row, 1].set_aspect("equal", adjustable="box")
    axes[0, 0].legend(loc="upper center", bbox_to_anchor=(0.5, 1.55), ncol=3)
    for ext in ["png", "pdf"]:
        fig.savefig(OUT / f"apc_10x7e_te_methods.{ext}", dpi=180)
    plt.close(fig)
    # NeuralFoil sees an eight-weight Kulfan fit, rather than the raw polygon.
    i = int(np.argmin(np.abs(np.asarray(raw["r"]) / raw["tip_radius"] - 0.83)))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for g, label, color in zip(variants, labels, plt.cm.Set1.colors):
        p = np.asarray(g["airfoils"][i])
        fitted = (
            asb.Airfoil(coordinates=p)
            .normalize()
            .to_kulfan_airfoil(n_weights_per_side=8, normalize_coordinates=False)
            .to_airfoil()
            .coordinates
        )
        for ax in axes:
            ax.plot(fitted[:, 0], fitted[:, 1], label=label, color=color)
            ax.set_xlabel("Sehnenkoordinate $x/c$")
            ax.set_ylabel("Profilhöhe $y/c$")
            ax.grid(alpha=0.2)
        axes[1].plot(p[:, 0], p[:, 1], ":", color=color, alpha=0.6)
    axes[0].set_aspect("equal", adjustable="datalim")
    axes[1].set_xlim(0.85, 1.005)
    axes[1].set_ylim(-0.02, 0.045)
    axes[1].set_aspect("equal", adjustable="box")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, 1.45), ncol=3)
    for ext in ["png", "pdf"]:
        fig.savefig(OUT / f"apc_10x7e_te_kulfan.{ext}", dpi=180)
    results = {}
    for label, g in zip(labels, [raw, endpoints, with_trailing_edge_thickness(raw)]):
        b = BEMT(Propeller(g), rpm=7000, v_inf=0, calculate_boundary_layer=False)
        results[label] = b.performance.to_dict("records")[0]
    (OUT / "apc_10x7e_te_methods.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
