"""Reproducible downstream acoustic discretization study (APC 10x7E, hover).

Run from any directory with the LFProp environment. Cached JSON results and
PNG/PDF figures are written beside this script in plots/.
"""

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # noqa: F401
import torch
from cycler import cycler

from LFProp import Propeller
from LFProp.Analyze import BEMT, BPM, F1A, Environment, Simulation
from LFProp.Analyze.acoustic_metrics import get_downward_hemisphere_acoustic_intensity
from LFProp.Analyze.observers import axisymmetric_downward_hemisphere
from LFProp.geometry import load_propeller_geometry

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path(__file__).with_name("plots")
TIMESTEPS = [36, 72, 120, 240, 360, 720, 1440]
OBSERVERS = [4, 8, 12, 20, 32, 48, 80]
REFERENCE_STEPS = 1440
REFERENCE_OBSERVERS = 80
RPM = 7000
RADIUS = 1.88


def evaluate(steps, counts):
    env = Environment(a_inf=343.0, rho=1.225, mu=1.81e-5, p_ref=20e-6)
    sim = Simulation(revolutions=1, timesteps_per_revolution=steps, device="cpu")
    prop = Propeller(load_propeller_geometry(ROOT / "Data/10x7E.pkl"), env, sim)
    bemt = BEMT(propeller=prop, rpm=RPM, v_inf=0.0)
    arrays = [axisymmetric_downward_hemisphere(RADIUS, n) for n in counts]
    points = np.vstack([points for points, _ in arrays])
    start = time.perf_counter()
    f1a = F1A(propeller=prop, bemt=bemt)
    f1a.run(points, sim.observer_duration, sim.n_timesteps, observer_batch_size=8)
    bpm = BPM(
        propeller=prop,
        bemt=bemt,
        kinematics=f1a.kinematics,
        turbulence_length_scale=1.0,
        turbulence_intensity=1e-4,
    )
    bpm.run(points, sim.observer_duration, sim.n_timesteps, observer_batch_size=8)
    pressure = [
        env.p_ref**2 * 10 ** (model.oaspl.detach().cpu().numpy() / 10)
        for model in (f1a, bpm)
    ]
    results = []
    offset = 0
    for count, (_, weights) in zip(counts, arrays):
        values = [
            get_downward_hemisphere_acoustic_intensity(
                p[offset : offset + count], RADIUS, env.rho, env.a_inf, weights=weights
            )
            for p in pressure
        ]
        results.append(
            dict(
                timesteps=steps,
                observers=count,
                f1a=values[0],
                bpm=values[1],
                combined=sum(values),
            )
        )
        offset += count
    print(
        f"{steps} timesteps, {counts} observers: {time.perf_counter() - start:.1f} s",
        flush=True,
    )
    return results


def plot(rows, key, stem, reference):
    x = np.array([r[key] for r in rows])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for model, label in [
        ("f1a", "Tonal (F1A)"),
        ("bpm", "Breitband (BPM)"),
        ("combined", "Gesamt"),
    ]:
        values = np.array([r[model] for r in rows])
        axes[0].plot(x, values * 1e6, "o-", label=label)
        axes[1].plot(x, 10 * np.log10(values / reference[model]), "o-", label=label)
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks(x, [str(i) for i in x])
        ax.set_xlabel(
            "Zeitschritte pro Umdrehung" if key == "timesteps" else "Anzahl Beobachter"
        )
        ax.grid(alpha=0.2)
    axes[0].set_ylabel(r"A-bewerteter Intensitätsbeitrag [$\mathrm{\mu W/m^2}$]")
    axes[1].set_ylabel("Abweichung zur feinsten Auflösung [dB]")
    axes[1].axhline(0, color="black", linewidth=0.6)
    axes[0].legend(fontsize=12)
    for suffix in ["png", "pdf"]:
        fig.savefig(OUTPUT / f"{stem}.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    torch.set_num_threads(2)
    OUTPUT.mkdir(exist_ok=True)
    path = OUTPUT / "acoustic_discretization.json"
    data = (
        json.loads(path.read_text())
        if path.exists()
        else dict(
            metadata=dict(
                propeller="APC 10x7E",
                rpm=RPM,
                advance_ratio=0.0,
                radius_m=RADIUS,
                hemisphere="x < 0",
                azimuth_rad=float(np.pi),
                revolutions=1,
                note="Fixed meridian; does not measure residual azimuth dependence.",
            ),
            results=[],
        )
    )
    for steps in TIMESTEPS:
        counts = (
            OBSERVERS
            if steps == REFERENCE_STEPS
            else [20, REFERENCE_OBSERVERS]
            if steps == 72
            else [REFERENCE_OBSERVERS]
        )
        missing = [
            n
            for n in counts
            if not any(
                r["timesteps"] == steps and r["observers"] == n for r in data["results"]
            )
        ]
        if missing:
            data["results"].extend(evaluate(steps, missing))
            path.write_text(json.dumps(data, indent=2) + "\n")
    reference = next(
        r
        for r in data["results"]
        if r["timesteps"] == REFERENCE_STEPS and r["observers"] == REFERENCE_OBSERVERS
    )
    plt.style.use(["science", "no-latex"])
    plt.rcParams.update(
        {"font.size": 12, "axes.prop_cycle": cycler(color=plt.get_cmap("Set1").colors)}
    )
    time_rows = sorted(
        [r for r in data["results"] if r["observers"] == REFERENCE_OBSERVERS],
        key=lambda r: r["timesteps"],
    )
    observer_rows = sorted(
        [r for r in data["results"] if r["timesteps"] == REFERENCE_STEPS],
        key=lambda r: r["observers"],
    )
    plot(time_rows, "timesteps", "acoustic_timestep_independence", reference)
    plot(observer_rows, "observers", "acoustic_observer_independence", reference)
    for r in time_rows + observer_rows:
        print(
            r["timesteps"],
            r["observers"],
            {
                m: round(float(10 * np.log10(r[m] / reference[m])), 6)
                for m in ["f1a", "bpm", "combined"]
            },
        )


if __name__ == "__main__":
    main()
