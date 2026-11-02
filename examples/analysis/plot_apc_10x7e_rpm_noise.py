"""APC 10x7E elevation directivity and downward acoustic intensity versus RPM."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # noqa: F401
from matplotlib.patches import Polygon

from LFProp import Propeller
from LFProp.Analyze import BEMT, BPM, F1A, Environment, Simulation
from LFProp.Analyze.acoustic_metrics import (
    get_downward_hemisphere_acoustic_intensity,
    spl_spectrum_to_overall_level,
)
from LFProp.Analyze.observers import fibonacci_downward_hemisphere
from LFProp.geometry import load_propeller_geometry

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path(__file__).with_name("plots")
RPMS = (5000, 7000, 10000, 15000)
COMPONENT_RPMS = (2000, 7000)
RADIUS = 1.88
N_HEMISPHERE = 200
ELEVATION = np.linspace(-90, 90, 37)
FLOOR = 20.0
LINE_WIDTH = 2.4
EMPHASIZED_LINE_WIDTH = 3.0


def overall(spl, frequencies, weighted=False):
    return (
        spl_spectrum_to_overall_level(
            spl, frequencies, weighted=weighted, frequency_dim=1
        )
        .detach()
        .cpu()
        .numpy()
    )


def calculate():
    environment = Environment(a_inf=343.0, rho=1.225, mu=1.81e-5, p_ref=20e-6)
    simulation = Simulation(revolutions=1, timesteps_per_revolution=360, device="cpu")
    propeller = Propeller(
        load_propeller_geometry(ROOT / "Data" / "10x7E.pkl"),
        environment,
        simulation,
    )
    angle = np.deg2rad(ELEVATION)
    # The global x-axis is the rotor axis. Elevation is measured from the
    # rotor disk, so 0 deg lies in the y-z plane and +/-90 deg on the axis.
    elevation_observers = RADIUS * np.column_stack(
        (np.sin(angle), np.cos(angle), np.zeros_like(angle))
    )
    hemisphere = fibonacci_downward_hemisphere(RADIUS, N_HEMISPHERE)
    observers = np.vstack((elevation_observers, hemisphere))
    results = {}
    calculation_rpms = tuple(dict.fromkeys((*RPMS, *COMPONENT_RPMS)))
    for rpm in calculation_rpms:
        print(f"Berechne {rpm} RPM", flush=True)
        bemt = BEMT(propeller=propeller, rpm=rpm, v_inf=0.0)
        f1a = F1A(propeller=propeller, bemt=bemt)
        f1a.run(
            observers,
            simulation.observer_duration,
            simulation.n_timesteps,
            observer_batch_size=25,
        )
        bpm = BPM(
            propeller=propeller,
            bemt=bemt,
            kinematics=f1a.kinematics,
            turbulence_length_scale=1.0,
            turbulence_intensity=1e-4,
        )
        bpm.run(
            observers,
            simulation.observer_duration,
            simulation.n_timesteps,
            observer_batch_size=25,
        )
        tonal = overall(f1a.spl, f1a.frequencies)
        broad = overall(bpm.spl, bpm.frequencies)
        tonal_a = overall(f1a.spl, f1a.frequencies, weighted=True)
        broad_a = overall(bpm.spl, bpm.frequencies, weighted=True)
        pressure_squared = environment.p_ref**2 * (
            10 ** (tonal_a[len(ELEVATION) :] / 10)
            + 10 ** (broad_a[len(ELEVATION) :] / 10)
        )
        intensity = get_downward_hemisphere_acoustic_intensity(
            pressure_squared, RADIUS, environment.rho, environment.a_inf
        )
        components = {
            name: overall(values, bpm.frequencies)[: len(ELEVATION)]
            for name, values in bpm.component_spl.items()
        }
        results[rpm] = (
            tonal[: len(ELEVATION)],
            broad[: len(ELEVATION)],
            components,
            intensity,
        )
    return results


def save(fig, stem):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        path = OUTPUT / f"{stem}.{suffix}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(path)
    plt.close(fig)


def save_polar_figure(fig, panel_labels, y_label):
    """Save the polar PDF in German and the requested PNG in English."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    pdf_path = OUTPUT / "apc_10x7e_rpm_elevation_polar.pdf"
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight")
    print(pdf_path)

    panel_labels[0].set_text("Tonal component (F1A)")
    panel_labels[1].set_text("Broadband component (BPM)")
    y_label.set_text("Sound pressure level [dB re 20 µPa]")
    png_path = OUTPUT / "apc_10x7e_rpm_elevation_polar.png"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    print(png_path)
    plt.close(fig)


def render_blade(axis, geometry):
    """Draw the APC blade edge-on from its trailing edge at the polar origin."""
    radius = np.asarray(geometry["r"])
    chord = np.asarray(geometry["chord"])
    airfoils = np.asarray(geometry["airfoils"])
    hub_radius = float(geometry["hub_radius"])
    tip_radius = float(geometry["tip_radius"])
    blade = (radius >= hub_radius) & (radius <= tip_radius)

    section_thickness = np.ptp(airfoils[blade, :, 1], axis=1) * chord[blade]
    span_coordinate = 0.16 * ((radius[blade] - hub_radius) / (tip_radius - hub_radius))
    half_thickness = 0.020 * section_thickness / section_thickness.max()
    origin = axis.transAxes.inverted().transform(axis.transData.transform((0.0, 0.0)))
    blade_x = origin[0] + span_coordinate
    upper_y = origin[1] + half_thickness
    lower_y = origin[1] - half_thickness
    vertices = np.vstack(
        (
            origin,
            np.column_stack((blade_x, upper_y)),
            np.column_stack((blade_x[::-1], lower_y[::-1])),
        )
    )
    axis.add_patch(
        Polygon(
            vertices,
            closed=True,
            transform=axis.transAxes,
            facecolor="0.72",
            edgecolor="0.15",
            linewidth=1.2,
            zorder=8,
            clip_on=False,
        )
    )


def main():
    plt.style.use(["science", "no-latex"])
    plt.rcParams.update(
        {"font.size": 12, "axes.prop_cycle": plt.cycler(color=plt.cm.Set1.colors)}
    )
    results = calculate()
    geometry = load_propeller_geometry(ROOT / "Data" / "10x7E.pkl")
    theta = np.deg2rad(ELEVATION)

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(9.0, 5.2),
        subplot_kw={"projection": "polar"},
    )
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.15, top=0.82, wspace=-0.45)
    panel_labels = []
    for axis, component, label in zip(
        axes,
        (0, 1),
        ("Tonaler Anteil (F1A)", "Breitbandanteil (BPM)"),
    ):
        for rpm in RPMS:
            result = results[rpm]
            axis.plot(
                theta,
                np.maximum(result[component], FLOOR) - FLOOR,
                linewidth=LINE_WIDTH,
                label=f"{rpm:,} RPM".replace(",", " "),
            )
        axis.set_thetamin(-90)
        axis.set_thetamax(90)
        axis.set_theta_zero_location("E")
        axis.set_xticks(np.deg2rad([-90, -60, -30, 0, 30, 60, 90]))
        axis.set_xticklabels([f"{value}°" for value in (-90, -60, -30, 0, 30, 60, 90)])
        axis.set_yticks(np.arange(20, 101, 20) - FLOOR)
        axis.set_yticklabels([str(value) for value in range(20, 101, 20)])
        axis.set_ylim(0, 85)
        axis.grid(alpha=0.35)
        render_blade(axis, geometry)
        panel_labels.append(
            axis.text(0.5, -0.12, label, transform=axis.transAxes, ha="center")
        )
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.55, 0.98),
        ncol=4,
        frameon=False,
    )
    y_label = fig.supylabel("Schalldruckpegel [dB re 20 µPa]", x=0.20)
    save_polar_figure(fig, panel_labels, y_label)

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(9.0, 5.2),
        subplot_kw={"projection": "polar"},
    )
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.15, top=0.76, wspace=-0.45)
    labels = {
        "tbl": "Grenzschicht/Hinterkante",
        "lbl": "Laminare Wirbelablösung",
        "teb": "Hinterkantenstumpfheit",
        "ti": "Turbulenter Zustrom",
        "tv": "Spitzenwirbel",
    }
    component_floor = -150.0
    radial_levels = np.asarray([-140, -100, -60, -20, 20, 60])
    for axis, rpm in zip(axes, COMPONENT_RPMS, strict=True):
        _, broad, components, _ = results[rpm]
        axis.plot(
            theta,
            broad - component_floor,
            label="Breitband gesamt (BPM)",
            linewidth=EMPHASIZED_LINE_WIDTH,
        )
        for name, level in components.items():
            axis.plot(
                theta,
                level - component_floor,
                label=labels.get(name, name),
                linewidth=LINE_WIDTH,
                alpha=0.85,
            )
        axis.set_thetamin(-90)
        axis.set_thetamax(90)
        axis.set_theta_zero_location("E")
        axis.set_xticks(np.deg2rad([-90, -60, -30, 0, 30, 60, 90]))
        axis.set_xticklabels([f"{value}°" for value in (-90, -60, -30, 0, 30, 60, 90)])
        axis.set_yticks(radial_levels - component_floor)
        axis.set_yticklabels([str(value) for value in radial_levels])
        axis.set_ylim(0, 225)
        axis.grid(alpha=0.3)
        render_blade(axis, geometry)
        rpm_label = f"{rpm:,} RPM".replace(",", " ")
        axis.text(0.5, -0.12, rpm_label, transform=axis.transAxes, ha="center")
    handles, component_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        component_labels,
        loc="upper center",
        bbox_to_anchor=(0.55, 0.98),
        ncol=3,
        frameon=False,
    )
    fig.supylabel("Schalldruckpegel [dB re 20 µPa]", x=0.20)
    save(fig, "apc_10x7e_noise_component_directivity")

    fig, axis = plt.subplots(figsize=(6, 4), constrained_layout=True)
    axis.plot(
        RPMS,
        [results[rpm][3] for rpm in RPMS],
        "o-",
        linewidth=EMPHASIZED_LINE_WIDTH,
        markersize=7,
    )
    axis.set_yscale("log")
    axis.set_xlabel("Drehzahl [RPM]")
    axis.set_ylabel("A-bewertete Schallintensität nach unten [W/m²]")
    axis.grid(alpha=0.3, which="both")
    save(fig, "apc_10x7e_downward_intensity_vs_rpm")


if __name__ == "__main__":
    main()
