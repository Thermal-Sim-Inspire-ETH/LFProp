"""Compare compact and surface-panel F1A for APC 10x7E at 7000 RPM.

Run with: MPLCONFIGDIR=/tmp/mpl .venv/bin/python examples/analysis/plot_f1a_panel_comparison.py
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # noqa: F401
import torch

from LFProp import Propeller
from LFProp.Analyze import BEMT, F1A, F1APanel, Simulation, semicircular_observer_array
from LFProp.Analyze.acoustic_metrics import time_domain_to_spl_spectrum
from LFProp.geometry import load_propeller_geometry

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path(__file__).with_name("plots")


def build_models(rotations, steps, panel_counts):
    propeller = Propeller(
        load_propeller_geometry(ROOT / "Data/10x7E.pkl"),
        simulation=Simulation(rotations, steps, "cpu"),
    )
    bemt = BEMT(propeller, rpm=7000, v_inf=0)
    models = [F1A(propeller, bemt)]
    pressure = pressure_x = None
    for count in panel_counts:
        panel = F1APanel(
            propeller,
            bemt,
            panels_per_side=count,
            pressure=pressure,
            pressure_x=pressure_x,
        )
        pressure, pressure_x = panel.pressure, panel.pressure_x
        models.append(panel)
    return propeller, models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rotations", type=int, default=4)
    parser.add_argument("--steps", type=int, default=1440)
    parser.add_argument("--skip-temporal-check", action="store_true")
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Redraw saved results without acoustic calculations",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    plt.style.use(["science", "no-latex"])
    plt.rcParams.update(
        {"font.size": 12, "axes.prop_cycle": plt.cycler(color=plt.cm.Set1.colors)}
    )
    if args.plot_only:
        with np.load(OUTPUT / "f1a_panel_comparison.npz") as data:
            plot_comparison(data)
        convergence_path = OUTPUT / "f1a_panel_temporal_convergence.json"
        if convergence_path.exists():
            plot_temporal_convergence(json.loads(convergence_path.read_text()))
        return
    propeller, models = build_models(args.rotations, args.steps, (8, 16, 32))
    compact, *panels = models
    print(
        f"Hauptvergleich: {args.rotations} Umdrehungen, {args.steps} Schritte/Umdrehung",
        flush=True,
    )
    labels = [
        "Kompakt",
        "8 Paneele je Seite",
        "16 Paneele je Seite",
        "32 Paneele je Seite",
    ]
    observers = semicircular_observer_array(radius=1.88, n_points=19)
    angles = np.linspace(-90, 90, len(observers))
    for label, model in zip(labels, models, strict=True):
        model.run(observers, propeller.simulation.duration, observer_batch_size=1)
        print(
            label,
            "Pegelbereich [dB]:",
            model.ospl.min().item(),
            model.ospl.max().item(),
            flush=True,
        )
    OUTPUT.mkdir(exist_ok=True)
    np.savez(
        OUTPUT / "f1a_panel_comparison.npz",
        angles=angles,
        frequencies=compact.frequencies.cpu().numpy(),
        ospl=np.stack([m.ospl.cpu().numpy() for m in models]),
        spl=np.stack([m.spl.cpu().numpy() for m in models]),
        panel_counts=[0, 8, 16, 32],
        rotations=args.rotations,
        steps_per_rotation=args.steps,
        observer_rotations=[m.observer_rotations for m in models],
        observer_times=compact.observer_times.cpu().numpy(),
        pressure=np.stack([m.p_tot.cpu().numpy() for m in models]),
    )
    with np.load(OUTPUT / "f1a_panel_comparison.npz") as data:
        plot_comparison(data)
    resolved = np.abs(angles) < 89
    for a, b in zip(panels[:-1], panels[1:], strict=True):
        print(
            f"Verfeinerung {a.panels_per_side} → {b.panels_per_side}: "
            f"maximale Pegeldifferenz {torch.max(abs(a.ospl[resolved] - b.ospl[resolved])).item():.3f} dB"
        )
    print(
        "Blattkräfte [N], kompakt / Paneele:",
        (compact.loads * compact.section_width[:, None]).sum(0).cpu().numpy(),
        panels[-1].loads.sum(0).cpu().numpy(),
    )

    if not args.skip_temporal_check:
        indices = [6, 12, 16]  # -30°, +30°, +70°
        temporal_check(
            args, angles[indices], observers[indices], compact, panels[-1], indices
        )


def plot_comparison(data):
    angles = data["angles"]
    labels = [
        "Kompakt" if n == 0 else f"{n} Paneele je Seite" for n in data["panel_counts"]
    ]
    # Use unpadded FFT bins: every record contains an integer number of rotations,
    # so the blade-passing harmonics fall exactly on the native frequency grid.
    # Nearest bins of the default zero-padded spectrum change with record length.
    native_frequencies, native_spl = time_domain_to_spl_spectrum(
        torch.as_tensor(data["pressure"]),
        60 / (7000 * int(data["steps_per_rotation"])),
        time_dim=-1,
        frequency_bin_width=None,
    )
    native_frequencies, native_spl = native_frequencies.numpy(), native_spl.numpy()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for index, label in enumerate(labels):
        axes[0].plot(angles, data["ospl"][index], label=label)
        bpf = 7000 * 2 / 60
        indices = [
            int(np.argmin(abs(native_frequencies - n * bpf))) for n in range(1, 6)
        ]
        axes[1].plot(
            np.arange(1, 6), native_spl[index, 12, indices], "o-", ms=3, label=label
        )
    axes[0].set(
        xlabel="Beobachterwinkel [°]", ylabel="Gesamtschalldruckpegel [dB re 20 µPa]"
    )
    axes[1].set(
        xlabel="Vielfaches der Blattfolgefrequenz [–]",
        ylabel="Schalldruckpegel bei 30° [dB re 20 µPa]",
    )
    axes[0].set_ylim(0, 80)
    axes[0].legend()
    for ax in axes:
        ax.grid(alpha=0.25)
    save(fig, "f1a_panel_directivity_spectrum")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for index in (0, len(labels) - 1):
        time = (data["observer_times"][12] - data["observer_times"][12, 0]) * 1000
        axes[0].plot(time, data["pressure"][index, 12], label=labels[index])
        axes[1].plot(
            angles[1:-1],
            (data["ospl"][index] - data["ospl"][0])[1:-1],
            label=labels[index],
        )
    axes[0].set(xlabel="Empfangszeit [ms]", ylabel="Schalldruck bei 30° [Pa]")
    axes[1].set(
        xlabel="Beobachterwinkel [°]", ylabel="Pegeldifferenz zur kompakten F1A [dB]"
    )
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2)
    for ax in axes:
        ax.grid(alpha=0.25)
    save(fig, "f1a_panel_pressure_difference")


def temporal_check(args, angles, observers, compact, panel, indices):
    configurations = [
        (1, 360),
        (1, args.steps),
        (args.rotations, 720),
        (args.rotations, args.steps),
        (args.rotations, 2 * args.steps),
    ]
    configurations = list(dict.fromkeys(configurations))
    records = []
    for rotations, steps in configurations:
        print(
            f"Zeitprüfung: {rotations} Umdrehungen, {steps} Schritte/Umdrehung",
            flush=True,
        )
        if (rotations, steps) == (args.rotations, args.steps):
            selected = (compact, panel)
            observer_ids = indices
        else:
            propeller, selected = build_models(rotations, steps, (32,))
            for model in selected:
                model.run(
                    observers, propeller.simulation.duration, observer_batch_size=1
                )
            observer_ids = np.arange(len(angles))
        ospl = np.stack([m.ospl.cpu().numpy()[observer_ids] for m in selected])
        harmonics = []
        for model in selected:
            bins = [
                int(torch.argmin(abs(model.frequencies - n * 7000 * 2 / 60)))
                for n in range(1, 6)
            ]
            harmonics.append(model.spl.cpu().numpy()[observer_ids][:, bins].tolist())
        record = dict(
            rotations=rotations,
            steps_per_rotation=steps,
            observer_rotations=[m.observer_rotations for m in selected],
            ospl_db=ospl.tolist(),
            difference_db=(ospl[1] - ospl[0]).tolist(),
            nearest_padded_bin_spl_db=harmonics,
        )
        records.append(record)
        print(json.dumps(record), flush=True)
        del selected
    result = dict(
        angles_deg=angles.tolist(),
        models=["Kompakt", "32 Paneele je Seite"],
        nearest_bin_spectrum_maximum_bin_width_hz=20.0,
        cases=records,
    )
    (OUTPUT / "f1a_panel_temporal_convergence.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    plot_temporal_convergence(result)


def plot_temporal_convergence(result):
    records = result["cases"]
    angles = result["angles_deg"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), constrained_layout=True)
    x = np.arange(len(records))
    for i, angle in enumerate(angles):
        axes[0].plot(
            x, [r["difference_db"][i] for r in records], "o-", label=f"{angle:.0f}°"
        )
        for model_index, style in ((0, "o-"), (1, "s--")):
            # Reference is the finest time grid, separately for each formulation.
            reference = records[-1]["ospl_db"][model_index][i]
            axes[1].plot(
                x,
                [r["ospl_db"][model_index][i] - reference for r in records],
                style,
                label=f"{result['models'][model_index]}, {angle:.0f}°",
            )
    for ax in axes:
        ax.set_xticks(
            x,
            [f"{r['rotations']} × {r['steps_per_rotation']}" for r in records],
            rotation=25,
        )
        ax.set_xlabel("Umdrehungen × Schritte je Umdrehung")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Paneele minus kompakte F1A [dB]")
    axes[1].set_ylabel("Pegelabweichung zum feinsten Zeitgitter [dB]")
    axes[0].legend()
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.02, 1))
    save(fig, "f1a_panel_temporal_convergence")


def save(fig, stem):
    for suffix in ("png", "pdf"):
        path = OUTPUT / f"{stem}.{suffix}"
        fig.savefig(path, dpi=200)
        print(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
