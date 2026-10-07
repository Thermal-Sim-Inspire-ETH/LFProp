"""Compare BPM and Amiet broadband-noise predictions."""

from pathlib import Path

import numpy as np
import scienceplots  # noqa: F401 - registers the Matplotlib styles
import torch
from cycler import cycler
from matplotlib import colormaps, rcParams, style
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from LFProp import Propeller
from LFProp.Analyze import (
    BEMT,
    BPM,
    Amiet,
    Environment,
    NeuralFoilConfig,
    Simulation,
    semicircular_observer_array,
    spl_spectrum_to_overall_level,
)
from LFProp.geometry import load_propeller_geometry

GEOMETRY_PATH = Path("Data/10x7E.pkl")
OUTPUT_DIRECTORY = Path("Figures")
OUTPUT_STEM = "apc_10x7e_tbl_noise_models"
SOURCE_OUTPUT_STEM = "apc_10x7e_bpm_sources"
RPM = 7000.0
V_INF = 0.0
OBSERVER_RADIUS = 1.88
N_OBSERVERS = 19
TIMESTEPS_PER_REVOLUTION = 72
OBSERVER_BATCH_SIZE = 5
BPM_TURBULENCE_LENGTH_SCALE = 1.0
BPM_TURBULENCE_INTENSITY = 1.0e-4

# The explicit early trip supplies attached turbulent boundary layers to all
# both models on the same third-octave bands.
THIRD_OCTAVE_CENTERS_HZ = np.array(
    [100, 160, 250, 400, 630, 1000, 1600, 2500, 4000, 6300, 10000],
    dtype=np.float32,
)
EDGE_RATIO = 2.0 ** (1.0 / 6.0)
THIRD_OCTAVE_BANDS_HZ = np.column_stack(
    (
        THIRD_OCTAVE_CENTERS_HZ / EDGE_RATIO,
        THIRD_OCTAVE_CENTERS_HZ * EDGE_RATIO,
    )
).astype(np.float32)


def _configure_plotting() -> tuple[tuple[float, float, float], ...]:
    style.use(["science", "no-latex"])
    rcParams.update(
        {
            "font.size": 12,
            "axes.labelsize": 12,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 12,
            "axes.prop_cycle": cycler(color=colormaps["Set1"].colors),
        }
    )
    return colormaps["Set1"].colors


def _run_models() -> tuple[
    np.ndarray,
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    geometry = load_propeller_geometry(GEOMETRY_PATH)
    environment = Environment(a_inf=343.0, rho=1.225, mu=1.81e-5, p_ref=20.0e-6)
    simulation = Simulation(
        revolutions=1,
        timesteps_per_revolution=TIMESTEPS_PER_REVOLUTION,
        device=device,
    )
    propeller = Propeller(geometry, environment, simulation)
    bemt = BEMT(
        propeller,
        rpm=RPM,
        v_inf=V_INF,
        neuralfoil_config=NeuralFoilConfig(
            model_size="small",
            n_crit=9.0,
            xtr_upper=0.05,
            xtr_lower=0.05,
        ),
    )
    observers = semicircular_observer_array(OBSERVER_RADIUS, N_OBSERVERS)
    angles_deg = np.degrees(
        np.arctan2(np.linalg.norm(observers[:, 1:], axis=1), observers[:, 0])
    )
    order = np.argsort(angles_deg)
    observer_duration = 60.0 / RPM

    models = {
        "BPM": BPM(
            propeller,
            bemt,
            turbulence_length_scale=BPM_TURBULENCE_LENGTH_SCALE,
            turbulence_intensity=BPM_TURBULENCE_INTENSITY,
        ),
        "Amiet": Amiet(propeller, bemt),
    }
    spectra: dict[str, np.ndarray] = {}
    directivities: dict[str, np.ndarray] = {}
    bpm_sources: dict[str, np.ndarray] = {}
    for label, model in models.items():
        print(f"Berechne {label} auf {device} ...", flush=True)
        run_kwargs = {}
        if label != "BPM":
            run_kwargs = {
                "psd_frequencies_hz": THIRD_OCTAVE_CENTERS_HZ,
                "frequency_bands_hz": THIRD_OCTAVE_BANDS_HZ,
            }
        model.run(
            observers=observers,
            observer_duration=observer_duration,
            n_observer_times=TIMESTEPS_PER_REVOLUTION,
            observer_batch_size=OBSERVER_BATCH_SIZE,
            **run_kwargs,
        )

        frequencies = model.frequencies.detach().cpu().numpy()
        indices = np.array(
            [
                int(np.argmin(np.abs(frequencies - value)))
                for value in THIRD_OCTAVE_CENTERS_HZ
            ]
        )
        selected_spl = (
            model.component_spl["tbl"][:, indices]
            if label == "BPM"
            else model.spl[:, indices]
        )
        spectra[label] = selected_spl[order][N_OBSERVERS // 2].cpu().numpy()
        directivities[label] = (
            spl_spectrum_to_overall_level(
                selected_spl,
                model.frequencies[indices],
                weighted=True,
                frequency_dim=1,
            )[order]
            .cpu()
            .numpy()
        )
        if label == "BPM":
            source_labels = {
                "tbl": "Turbulente Grenzschicht / Hinterkante",
                "lbl": "Laminare Ablösewirbel",
                "teb": "Hinterkanten-Dicke",
                "ti": "Turbulenz-Interaktion",
                "tv": "Spitzenwirbel",
            }
            for key, source_label in source_labels.items():
                bpm_sources[source_label] = (
                    model.component_spl[key][order][N_OBSERVERS // 2, indices]
                    .cpu()
                    .numpy()
                )

    return angles_deg[order], spectra, directivities, bpm_sources


def _save_spectrum(
    colors: tuple[tuple[float, float, float], ...],
    spectra: dict[str, np.ndarray],
) -> None:
    figure = Figure(figsize=(6.2, 4.0), facecolor="white")
    FigureCanvasAgg(figure)
    axis = figure.add_subplot(111)
    for color, (label, values) in zip(colors, spectra.items()):
        axis.semilogx(
            THIRD_OCTAVE_CENTERS_HZ,
            values,
            color=color,
            linewidth=2.0,
            marker="o",
            markersize=4,
            label=label,
        )
    axis.set_xlabel("Terzband-Mittenfrequenz [Hz]")
    axis.set_ylabel("Terzband-Schalldruckpegel [dB re 20 µPa]")
    axis.set_xlim(90.0, 11000.0)
    axis.tick_params(direction="in")
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(True, which="both", linestyle=":", linewidth=0.5, alpha=0.45)
    axis.legend(frameon=False)
    figure.tight_layout(pad=0.35)
    _save_figure(figure, f"{OUTPUT_STEM}_spectrum")


def _save_directivity(
    colors: tuple[tuple[float, float, float], ...],
    angles_deg: np.ndarray,
    directivities: dict[str, np.ndarray],
) -> None:
    figure = Figure(figsize=(6.2, 4.0), facecolor="white")
    FigureCanvasAgg(figure)
    axis = figure.add_subplot(111)
    for color, (label, values) in zip(colors, directivities.items()):
        axis.plot(
            angles_deg,
            values,
            color=color,
            linewidth=2.0,
            marker="o",
            markersize=4,
            label=label,
        )
    axis.set_xlabel("Winkel zur Propellerachse [Grad]")
    axis.set_ylabel("A-bewerteter Gesamtpegel [dB(A)]")
    axis.set_xlim(0.0, 180.0)
    axis.set_xticks(np.arange(0.0, 181.0, 30.0))
    axis.tick_params(direction="in")
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(True, linestyle=":", linewidth=0.5, alpha=0.45)
    axis.legend(frameon=False)
    figure.tight_layout(pad=0.35)
    _save_figure(figure, f"{OUTPUT_STEM}_directivity")


def _save_bpm_sources(
    colors: tuple[tuple[float, float, float], ...],
    sources: dict[str, np.ndarray],
) -> None:
    figure = Figure(figsize=(6.8, 5.7), facecolor="white")
    FigureCanvasAgg(figure)
    axes = figure.subplots(
        2,
        1,
        sharex=True,
        gridspec_kw={"height_ratios": (2.0, 1.0), "hspace": 0.08},
    )
    for color, (label, values) in zip(colors, sources.items()):
        finite_values = np.where(np.isfinite(values), values, np.nan)
        for axis in axes:
            axis.semilogx(
                THIRD_OCTAVE_CENTERS_HZ,
                finite_values,
                color=color,
                linewidth=2.0,
                marker="o",
                markersize=4,
                label=label,
            )
    axes[0].set_ylim(-70.0, 60.0)
    axes[1].set_ylim(-400.0, -80.0)
    axes[0].spines["bottom"].set_visible(False)
    axes[1].spines["top"].set_visible(False)
    axes[0].tick_params(labelbottom=False, bottom=False)
    axes[1].set_xlabel("Terzband-Mittenfrequenz [Hz]")
    figure.supylabel("Terzband-Schalldruckpegel [dB re 20 µPa]")
    for axis in axes:
        axis.set_xlim(90.0, 11000.0)
        axis.tick_params(direction="in")
        axis.spines["right"].set_visible(False)
        axis.grid(True, which="both", linestyle=":", linewidth=0.5, alpha=0.45)
    axes[0].legend(frameon=False, fontsize=9, loc="best")
    break_kwargs = dict(
        marker=[(-1, -0.55), (1, 0.55)],
        markersize=10,
        linestyle="none",
        color="k",
        mec="k",
        mew=1,
        clip_on=False,
    )
    axes[0].plot([0, 1], [0, 0], transform=axes[0].transAxes, **break_kwargs)
    axes[1].plot([0, 1], [1, 1], transform=axes[1].transAxes, **break_kwargs)
    figure.subplots_adjust(left=0.14, right=0.99, bottom=0.11, top=0.99)
    _save_figure(figure, SOURCE_OUTPUT_STEM)


def _save_figure(figure: Figure, stem: str) -> None:
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        figure.savefig(
            OUTPUT_DIRECTORY / f"{stem}.{suffix}",
            bbox_inches="tight",
            pad_inches=0.02,
            dpi=220,
        )


def main() -> None:
    colors = _configure_plotting()
    angles_deg, spectra, directivities, bpm_sources = _run_models()
    _save_spectrum(colors, spectra)
    _save_directivity(colors, angles_deg, directivities)
    _save_bpm_sources(colors, bpm_sources)
    np.savez(
        OUTPUT_DIRECTORY / f"{OUTPUT_STEM}_data.npz",
        frequencies_hz=THIRD_OCTAVE_CENTERS_HZ,
        angles_deg=angles_deg,
        **{f"spectrum_{key}": value for key, value in spectra.items()},
        **{f"oaspl_{key}": value for key, value in directivities.items()},
        **{f"bpm_source_{key}": value for key, value in bpm_sources.items()},
    )


if __name__ == "__main__":
    main()
