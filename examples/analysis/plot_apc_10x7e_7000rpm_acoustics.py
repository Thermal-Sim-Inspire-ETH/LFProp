"""Compare digitized APC 10x7E measurements with BEMT/F1A at 7000 RPM.

The measurement markers were digitized from the supplied raster figure. Their
expected reading uncertainty is approximately 0.5 dB.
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
    F1A,
    Environment,
    Simulation,
    semicircular_observer_array,
)
from LFProp.geometry import load_propeller_geometry

ROOT = Path(__file__).resolve().parents[2]
RPM = 7000.0
RADIUS = 1.00
N_OBSERVERS = 37
FLOOR_DB = 30.0


def calculate_f1a():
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

    angles = np.linspace(-90.0, 90.0, N_OBSERVERS)
    frequencies = f1a.frequencies.cpu().numpy()
    spl = f1a.spl.cpu().numpy()
    bpf = RPM * propeller.n_blades / 60.0
    harmonic_indices = [
        int(np.argmin(np.abs(frequencies - order * bpf))) for order in (1, 2)
    ]
    return angles, np.column_stack(
        (
            f1a.ospl.cpu().numpy(),
            spl[:, harmonic_indices[0]],
            spl[:, harmonic_indices[1]],
        )
    )


def configure_axis(axis, title):
    axis.set_title(title, fontsize=12)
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
    axis.set_ylabel("Pegel [dB re 20 µPa]", labelpad=34)
    axis.grid(alpha=0.35)


def main():
    measurements = np.genfromtxt(
        Path(__file__).with_name("apc_10x7e_7000rpm_measurements.csv"),
        delimiter=",",
        names=True,
    )
    f1a_angles, f1a_levels = calculate_f1a()

    plt.style.use(["science", "no-latex"])
    plt.rcParams.update(
        {"font.size": 12, "axes.prop_cycle": plt.cycler(color=plt.cm.Set1.colors)}
    )
    figure, axes = plt.subplots(
        1,
        3,
        figsize=(12.0, 4.2),
        subplot_kw={"projection": "polar"},
        constrained_layout=True,
    )
    columns = ("ospl_db", "bpf1_db", "bpf2_db")
    titles = ("OSPL (0–5 kHz)", "1. Harmonische (1× BPF)", "2. Harmonische (2× BPF)")
    for index, (axis, column, title) in enumerate(zip(axes, columns, titles)):
        axis.plot(
            np.deg2rad(measurements["angle_deg"]),
            measurements[column] - FLOOR_DB,
            "o-",
            linewidth=1.8,
            markersize=4,
            label="Messung (digitalisiert)",
        )
        axis.plot(
            np.deg2rad(f1a_angles),
            np.maximum(f1a_levels[:, index], FLOOR_DB) - FLOOR_DB,
            "s-",
            linewidth=1.8,
            markersize=3,
            markevery=2,
            label="BEMT–F1A",
        )
        configure_axis(axis, title)

    axes[-1].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False)
    output = Path(__file__).with_name("apc_10x7e_7000rpm_measurement_vs_bemt_f1a.png")
    figure.savefig(output, dpi=300, bbox_inches="tight")
    print(output)


if __name__ == "__main__":
    main()
