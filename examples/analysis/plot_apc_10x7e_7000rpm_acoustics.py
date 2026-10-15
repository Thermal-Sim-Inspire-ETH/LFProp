"""Compare digitized APC 10x7E measurements with BEMT/F1A/BPM at 7000 RPM.

The measurement markers were digitized from the supplied raster figure. Their
expected reading uncertainty is approximately 0.5 dB.

The overall model level combines F1A and BPM incoherently over 0--5 kHz. BPM
is broadband, so the discrete blade-passing-frequency panels remain F1A-only.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # noqa: F401
import torch

from LFProp import Propeller
from LFProp.Analyze import (
    BEMT,
    BPM,
    F1A,
    Environment,
    Simulation,
    semicircular_observer_array,
    spl_spectrum_to_overall_level,
)
from LFProp.geometry import load_propeller_geometry

ROOT = Path(__file__).resolve().parents[2]
RPM = 7000.0
RADIUS = 1.88
N_OBSERVERS = 37
FLOOR_DB = 30.0
OUTPUT_DIRECTORY = Path(__file__).with_name("plots")
OUTPUT_STEM = "apc_10x7e_measurement_vs_bemt_f1a_bpm_polar"
MAX_OVERALL_FREQUENCY_HZ = 5000.0
BPM_TURBULENCE_LENGTH_SCALE = 1.0
BPM_TURBULENCE_INTENSITY = 1.0e-4


def calculate_acoustics():
    environment = Environment(a_inf=343.0, rho=1.225, mu=1.81e-5, p_ref=20e-6)
    simulation = Simulation(
        revolutions=1,
        timesteps_per_revolution=360,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    propeller = Propeller(
        load_propeller_geometry(ROOT / "Data" / "10x7E.pkl"),
        environment,
        simulation,
    )
    bemt = BEMT(propeller=propeller, rpm=RPM, v_inf=0.0)
    f1a = F1A(propeller=propeller, bemt=bemt)
    observers = semicircular_observer_array(radius=RADIUS, n_points=N_OBSERVERS)
    f1a.run(
        observers=observers,
        observer_duration=simulation.observer_duration,
        n_observer_times=simulation.n_timesteps,
    )
    bpm = BPM(
        propeller=propeller,
        bemt=bemt,
        kinematics=f1a.kinematics,
        turbulence_length_scale=BPM_TURBULENCE_LENGTH_SCALE,
        turbulence_intensity=BPM_TURBULENCE_INTENSITY,
    )
    bpm.run(
        observers=observers,
        observer_duration=simulation.observer_duration,
        n_observer_times=simulation.n_timesteps,
    )

    angles = np.linspace(-90.0, 90.0, N_OBSERVERS)
    frequencies = f1a.frequencies.cpu().numpy()
    spl = f1a.spl.cpu().numpy()
    bpf = RPM * propeller.n_blades / 60.0
    harmonic_indices = [
        int(np.argmin(np.abs(frequencies - order * bpf))) for order in (1, 2)
    ]
    f1a_band = f1a.frequencies <= MAX_OVERALL_FREQUENCY_HZ
    bpm_band = bpm.frequencies <= MAX_OVERALL_FREQUENCY_HZ
    f1a_ospl = spl_spectrum_to_overall_level(
        f1a.spl[:, f1a_band],
        f1a.frequencies[f1a_band],
        frequency_dim=1,
    )
    bpm_ospl = spl_spectrum_to_overall_level(
        bpm.spl[:, bpm_band],
        bpm.frequencies[bpm_band],
        frequency_dim=1,
    )
    total_ospl = 10.0 * torch.log10(
        torch.pow(10.0, f1a_ospl / 10.0) + torch.pow(10.0, bpm_ospl / 10.0)
    )
    return angles, np.column_stack(
        (
            total_ospl.cpu().numpy(),
            spl[:, harmonic_indices[0]],
            spl[:, harmonic_indices[1]],
        )
    )


def configure_axis(axis, panel_label):
    axis.set_theta_zero_location("E")
    axis.set_theta_direction(1)
    axis.set_thetamin(-90)
    axis.set_thetamax(90)
    axis.set_xticks(np.deg2rad([-90, -60, -30, 0, 30, 60, 90]))
    axis.set_xticklabels(
        [rf"{angle}$^\circ$" for angle in (-90, -60, -30, 0, 30, 60, 90)]
    )
    ticks = np.arange(30.0, 81.0, 10.0)
    axis.set_yticks(ticks - FLOOR_DB)
    axis.set_yticklabels([f"{tick:.0f}" for tick in ticks])
    axis.set_ylim(0.0, 50.0)
    axis.grid(alpha=0.35)
    axis.text(
        0.5,
        -0.16,
        panel_label,
        transform=axis.transAxes,
        ha="center",
        va="top",
    )


def main():
    measurements = np.genfromtxt(
        Path(__file__).with_name("apc_10x7e_7000rpm_measurements.csv"),
        delimiter=",",
        names=True,
    )
    model_angles, model_levels = calculate_acoustics()

    plt.style.use(["science", "no-latex"])
    plt.rcParams.update(
        {"font.size": 12, "axes.prop_cycle": plt.cycler(color=plt.cm.Set1.colors)}
    )
    figure, axes = plt.subplots(
        1,
        3,
        figsize=(12.0, 4.8),
        subplot_kw={"projection": "polar"},
        constrained_layout=True,
    )
    columns = ("ospl_db", "bpf1_db", "bpf2_db")
    panel_labels = (
        "(a) Gesamtpegel (0–5 kHz)",
        "(b) 1. Harmonische (1× BPF)",
        "(c) 2. Harmonische (2× BPF)",
    )
    model_lines = []
    measurement_line = None
    for index, (axis, column, panel_label) in enumerate(
        zip(axes, columns, panel_labels, strict=True)
    ):
        (measurement_line,) = axis.plot(
            np.deg2rad(measurements["angle_deg"]),
            measurements[column] - FLOOR_DB,
            "o-",
            linewidth=1.8,
            markersize=4,
            label="Messung (digitalisiert)",
        )
        model_label = "BEMT–F1A+BPM" if index == 0 else "BEMT–F1A"
        (model_line,) = axis.plot(
            np.deg2rad(model_angles),
            np.maximum(model_levels[:, index], FLOOR_DB) - FLOOR_DB,
            "s-",
            linewidth=1.8,
            markersize=3,
            markevery=2,
            label=model_label,
        )
        model_lines.append(model_line)
        configure_axis(axis, panel_label)

    figure.supylabel("Pegel [dB re 20 µPa]")
    axes[-1].legend(
        [measurement_line, model_lines[0], model_lines[1]],
        ["Messung (digitalisiert)", "BEMT–F1A+BPM", "BEMT–F1A"],
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        frameon=False,
    )
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    outputs = [
        OUTPUT_DIRECTORY / f"{OUTPUT_STEM}.png",
        OUTPUT_DIRECTORY / f"{OUTPUT_STEM}.pdf",
    ]
    for output in outputs:
        figure.savefig(output, dpi=300, bbox_inches="tight")
        print(output)
    plt.close(figure)


if __name__ == "__main__":
    main()
