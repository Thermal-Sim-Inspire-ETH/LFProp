"""Create German-labelled scientific comparison figures and numerical checks."""

import pickle

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scienceplots  # noqa: F401
from baseline import BLADE, OUT
from cycler import cycler

plt.style.use(["science", "no-latex"])
plt.rcParams.update(
    {"font.size": 12, "axes.prop_cycle": cycler(color=plt.get_cmap("Set1").colors)}
)
FIGURES = OUT / "plots"
FIGURES.mkdir(exist_ok=True)


def finish(fig, name):
    for axis in fig.axes:
        axis.grid(True, linestyle=":", alpha=0.6)
        axis.spines[["top", "right"]].set_visible(False)
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"{name}.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    blade = pickle.loads(BLADE.read_bytes())
    radius = blade["tip_radius"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
    for column, j in enumerate((0.0, 0.3, 0.6)):
        for stem, label, style, color in [
            ("lfprop_vectorized", "LFProp, vektorisiert", "-", 0),
            ("lfprop_scalar", "LFProp, skalar", "--", 1),
            ("pybemt_neuralfoil", "pyBEMT + NeuralFoil", ":", 2),
            ("pybemt_xfoil", "pyBEMT + XFOIL", "-.", 3),
            ("zbemt_neuralfoil", "zBEMT, ohne Drall", ":", 4),
        ]:
            data = pd.read_csv(OUT / f"{stem}_J{j:.1f}.csv")
            x = data.r / radius
            kwargs = dict(
                label=label,
                color=plt.get_cmap("Set1")(color),
                linestyle=style,
                linewidth=1.6,
            )
            axes[0, column].plot(x, data.inflow_angle_deg, **kwargs)
            if "section_thrust" in data:
                y = data.section_thrust / data.dr
            else:
                y = data.thrust_per_radius
            axes[1, column].plot(x, y, **kwargs)
        axes[0, column].text(
            0.04,
            0.95,
            f"$J={j:.1f}$".replace(".", ","),
            transform=axes[0, column].transAxes,
            va="top",
        )
        axes[1, column].set_xlabel("Relativer Radius $r/R$ [-]")
        axes[0, column].set_xlim(0.08, 1.0)
    axes[0, 0].set_ylabel("Zuströmwinkel $\\phi$ [°]")
    axes[1, 0].set_ylabel("Schub pro Radius $\\mathrm{d}T/\\mathrm{d}r$ [N/m]")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=3,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    finish(fig, "radial_comparison")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1))
    hover = pd.read_csv(OUT / "lfprop_vectorized_J0.0.csv").set_index("section")
    for color, index in enumerate((16, 17, 18)):
        nf = pd.read_csv(OUT / f"neuralfoil_J0.0_section{index:02d}.csv")
        xf = pd.read_csv(OUT / "xfoil" / f"J0.0_section{index:02d}" / "polar.csv")
        # Show gaps rather than joining unconverged regions of the XFOIL polar.
        xf = xf.set_index("alpha").reindex(np.arange(-40, 40.01, 0.5))
        c = plt.get_cmap("Set1")(color)
        label = f"$r/R={hover.loc[index, 'r'] / radius:.3f}$".replace(".", ",")
        for axis, key in zip(axes, ("CL", "CD")):
            axis.plot(nf.alpha, nf[key], color=c, label=label + " (NeuralFoil)")
            axis.plot(
                xf.index, xf[key], color=c, linestyle="--", label=label + " (XFOIL)"
            )
            row = hover.loc[index]
            axis.scatter(
                row.angle_of_attack_deg,
                row.lift_coefficient if key == "CL" else row.drag_coefficient,
                color=c,
                s=35,
                zorder=5,
            )
            axis.set_xlim(10, 20)
            axis.set_xlabel("Anstellwinkel $\\alpha$ [°]")
    axes[0].set_ylabel("Auftriebsbeiwert $C_L$ [-]")
    axes[1].set_ylabel("Widerstandsbeiwert $C_D$ [-]")
    axes[0].set_ylim(0.65, 1.3)
    axes[1].set_ylim(0, 0.32)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.13),
        ncol=3,
        fontsize=10,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    finish(fig, "hover_stall_polars")

    # Analytic rearrangement of the independently evaluated momentum residual:
    # g=4F sin(phi)^2-sigma*Cn-lambda*(4F sin(phi)cos(phi)+sigma*Ct).
    # It has no induction-factor poles. Plot roots from each polar model.
    frame = pd.read_csv(OUT / "lfprop_vectorized_J0.3.csv").set_index("section")
    row = frame.loc[11]
    phi = np.radians(np.linspace(22, 29, 1001))
    alpha = row.twist - np.degrees(phi)
    sigma = blade["n_blades"] * row.chord / (2 * np.pi * row.r)
    f = (
        2
        / np.pi
        * np.arccos(
            np.exp(-blade["n_blades"] * (radius - row.r) / (2 * row.r * np.sin(phi)))
        )
    )
    f *= (
        2
        / np.pi
        * np.arccos(
            np.exp(
                -blade["n_blades"]
                * (row.r - blade["hub_radius"])
                / (2 * row.r * np.sin(phi))
            )
        )
    )
    lam = (0.3 * blade["design_rpm"] / 60 * 2 * radius) / (
        blade["design_rpm"] * np.pi / 30 * row.r
    )
    fig, axis = plt.subplots(figsize=(6, 3.8))
    for stem, label, c in [
        ("neuralfoil_J0.3_section11.csv", "NeuralFoil", 0),
        ("xfoil/J0.3_section11/polar.csv", "XFOIL", 1),
    ]:
        data = pd.read_csv(OUT / stem)
        cl = np.interp(alpha, data.alpha, data.CL)
        cd = np.interp(alpha, data.alpha, data.CD)
        if label == "XFOIL":
            hi = np.clip(np.searchsorted(data.alpha, alpha), 1, len(data) - 1)
            gaps = np.asarray(data.alpha)[hi] - np.asarray(data.alpha)[hi - 1]
            cl[gaps > 1.01] = np.nan
            cd[gaps > 1.01] = np.nan
        cn = cl * np.cos(phi) - cd * np.sin(phi)
        ct = cl * np.sin(phi) + cd * np.cos(phi)
        residual = (
            4 * f * np.sin(phi) ** 2
            - sigma * cn
            - lam * (4 * f * np.sin(phi) * np.cos(phi) + sigma * ct)
        )
        axis.plot(np.degrees(phi), residual, label=label, color=plt.get_cmap("Set1")(c))
    roots = pd.read_csv(OUT / "root_candidates.csv").query("J==0.3 and section==11")
    for root in roots.itertuples():
        axis.scatter(
            root.phi_deg,
            0,
            marker="o" if abs(root.slope) < 1 else "x",
            color="black",
            s=45,
            zorder=5,
        )
    axis.axhline(0, color="gray", linewidth=0.8)
    axis.set_xlabel("Zuströmwinkel $\\phi$ [°]")
    axis.set_ylabel("Impulsresiduum [-]")
    axis.legend(frameon=False)
    fig.tight_layout()
    finish(fig, "multiple_roots_J03")

    # Compare only common solved sections for incomplete XFOIL cases.
    coverage = []
    checks = []
    for j in (0.0, 0.3, 0.6):
        lf = pd.read_csv(OUT / f"lfprop_vectorized_J{j:.1f}.csv").set_index("section")
        scalar = pd.read_csv(OUT / f"lfprop_scalar_J{j:.1f}.csv").set_index("section")
        py = pd.read_csv(OUT / f"pybemt_neuralfoil_J{j:.1f}.csv").set_index("section")
        xf = pd.read_csv(OUT / f"pybemt_xfoil_J{j:.1f}.csv").set_index("section")
        valid = xf.index[xf.section_thrust.notna()]
        item = dict(
            J=j,
            solved_sections=len(valid),
            total_sections=len(xf),
            lfprop_thrust_shared=lf.loc[valid, "section_thrust"].sum(),
            xfoil_thrust_shared=xf.loc[valid, "section_thrust"].sum(),
            lfprop_torque_shared=lf.loc[valid, "section_torque"].sum(),
            xfoil_torque_shared=xf.loc[valid, "section_torque"].sum(),
            lfprop_thrust_coverage_pct=100
            * lf.loc[valid, "section_thrust"].sum()
            / lf.section_thrust.sum(),
        )
        item["thrust_difference_pct"] = 100 * (
            item["xfoil_thrust_shared"] / item["lfprop_thrust_shared"] - 1
        )
        coverage.append(item)
        error = 100 * (py.section_thrust.sum() / scalar.section_thrust.sum() - 1)
        maxphi = (
            (py.inflow_angle_deg - scalar.loc[py.index, "inflow_angle_deg"]).abs().max()
        )
        assert abs(error) < 0.002, (j, error)
        assert maxphi < 0.005, (j, maxphi)
        checks.append(
            dict(J=j, pybemt_vs_scalar_thrust_pct=error, max_phi_difference_deg=maxphi)
        )
    pd.DataFrame(coverage).to_csv(OUT / "xfoil_shared_coverage.csv", index=False)
    pd.DataFrame(checks).to_csv(OUT / "verification.csv", index=False)
    print(pd.DataFrame(coverage).to_string(index=False))
    print(pd.DataFrame(checks).to_string(index=False))
    print(f"Figures: {FIGURES}")


if __name__ == "__main__":
    main()
