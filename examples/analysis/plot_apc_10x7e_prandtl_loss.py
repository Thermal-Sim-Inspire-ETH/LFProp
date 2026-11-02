"""Plot APC 10x7E Prandtl hub and tip loss factors."""

from pathlib import Path

import numpy as np
import scienceplots  # noqa: F401 - registers the Matplotlib styles
from matplotlib import colormaps, rcParams, style
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from LFProp import Propeller
from LFProp.Analyze import BEMT, Environment, Simulation
from LFProp.geometry import load_propeller_geometry

GEOMETRY_PATH = Path("Data/10x7E.pkl")
OUTPUT_PATHS = (
    Path("Figures/apc_10x7e_prandtl_loss.png"),
    Path("Figures/apc_10x7e_prandtl_loss.svg"),
    Path("Figures/apc_10x7e_prandtl_loss.pdf"),
)
RPM = 7000.0
LINE_WIDTH = 2.4
EMPHASIZED_LINE_WIDTH = 3.0


def prandtl_factors() -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    float,
]:
    """Return r/R and the solved hub, tip, and combined loss factors."""
    geometry = load_propeller_geometry(GEOMETRY_PATH)
    propeller = Propeller(
        geometry,
        Environment(),
        Simulation(revolutions=1, timesteps_per_revolution=100, device="cpu"),
    )
    solution = BEMT(propeller, rpm=RPM, v_inf=0.0).solution_for()

    radius = solution["r"].to_numpy()
    phi = np.radians(solution["inflow_angle_deg"].to_numpy())
    valid = np.isfinite(phi)
    radius = radius[valid]
    phi = phi[valid]

    blade_count = propeller.n_blades
    tip_radius = float(geometry["tip_radius"])
    hub_radius = float(geometry["hub_radius"])
    denominator = 2.0 * radius * np.maximum(np.abs(np.sin(phi)), np.finfo(float).eps)
    tip_exponent = blade_count * (tip_radius - radius) / denominator
    hub_exponent = blade_count * (radius - hub_radius) / denominator
    tip_factor = 2.0 / np.pi * np.arccos(np.exp(-tip_exponent))
    hub_factor = 2.0 / np.pi * np.arccos(np.exp(-hub_exponent))
    return (
        radius / tip_radius,
        tip_factor,
        hub_factor,
        tip_factor * hub_factor,
        hub_radius / tip_radius,
    )


def main() -> None:
    style.use(["science", "no-latex"])
    rcParams.update(
        {
            "font.size": 12,
            "axes.labelsize": 12,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 12,
        }
    )
    (
        radius_ratio,
        tip_factor,
        hub_factor,
        combined_factor,
        hub_radius_ratio,
    ) = prandtl_factors()
    set1 = colormaps["Set1"].colors

    figure = Figure(figsize=(6.0, 4.0), facecolor="white")
    FigureCanvasAgg(figure)
    axis = figure.add_subplot(111)
    axis.plot(
        radius_ratio,
        tip_factor,
        color=set1[1],
        linewidth=LINE_WIDTH,
        label=r"$F_{tip}$",
    )
    axis.plot(
        radius_ratio,
        hub_factor,
        color=set1[0],
        linewidth=LINE_WIDTH,
        label=r"$F_{hub}$",
    )
    axis.plot(
        radius_ratio,
        combined_factor,
        color=set1[2],
        linewidth=EMPHASIZED_LINE_WIDTH,
        label=r"$F$",
    )
    axis.axvline(
        hub_radius_ratio,
        color=set1[3],
        linestyle="--",
        linewidth=1.5,
    )

    axis.set_xlabel(r"Dimensionslose Radialkoordinate $x$ [-]")
    axis.set_ylabel("Prandtl-Verlustfaktor [-]")
    axis.set_xlim(0.0, 1.0)
    axis.set_xticks(np.linspace(0.0, 1.0, 6))
    axis.set_ylim(0.2, 1.01)
    axis.set_yticks(np.linspace(0.2, 1.0, 5))
    axis.tick_params(direction="in")
    axis.spines[["top", "right"]].set_visible(True)
    axis.grid(True, linestyle=":", linewidth=0.5, alpha=0.45)
    axis.legend(frameon=False, ncols=3, loc="lower center")
    figure.tight_layout(pad=0.35)

    for output_path in OUTPUT_PATHS:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.02,
        )
    figure.clear()


if __name__ == "__main__":
    main()
