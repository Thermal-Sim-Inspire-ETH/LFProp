"""Check F1A temporal convergence and plot tonal spectra at 1.88 m."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scienceplots  # noqa: F401  # registers the SciencePlots styles

from LFProp import Analyze, Propeller

ROOT = Path(__file__).resolve().parent
DEFAULT_GEOMETRY = ROOT / "Data" / "10x7E.pkl"
DEFAULT_OUTPUT = ROOT / "Figures" / "f1a_parameter_check"


@dataclass(frozen=True)
class Spectrum:
    revolutions: int
    samples_per_revolution: int
    frequencies_hz: np.ndarray
    spl_db: np.ndarray
    pressure_rms_pa: float
    native_ospl_db: float
    f1a_ospl_db: float


def _run_f1a(
    geometry_path: Path,
    *,
    rpm: float,
    v_inf: float,
    revolutions: int,
    samples_per_revolution: int,
    observers: np.ndarray,
) -> tuple[Analyze.F1A, np.ndarray, np.ndarray]:
    simulation = Analyze.Simulation(
        revolutions=revolutions,
        timesteps_per_revolution=samples_per_revolution,
        device="cpu",
    )
    propeller = Propeller.from_file(geometry_path, simulation=simulation)
    bemt = Analyze.BEMT(propeller, rpm=rpm, v_inf=v_inf)
    f1a = Analyze.F1A(propeller, bemt)
    f1a.run(
        observers=observers,
        observer_duration=simulation.observer_duration,
        n_observer_times=simulation.n_timesteps,
    )
    frequencies, spl = Analyze.time_domain_to_spl_spectrum(
        f1a.p_tot,
        f1a.sample_spacing,
        propeller.environment.p_ref,
        time_dim=1,
        frequency_bin_width=None,
    )
    return (
        f1a,
        frequencies.detach().cpu().numpy(),
        spl.detach().cpu().numpy(),
    )


def _spectrum(f1a: Analyze.F1A, frequencies: np.ndarray, spl: np.ndarray) -> Spectrum:
    pressure = f1a.p_tot[0].detach().cpu().numpy()
    return Spectrum(
        revolutions=int(f1a.observer_rotations),
        samples_per_revolution=int(
            round(f1a.n_observer_times / f1a.observer_rotations)
        ),
        frequencies_hz=frequencies,
        spl_db=spl[0],
        pressure_rms_pa=float(np.sqrt(np.mean(pressure**2))),
        native_ospl_db=float(
            20.0 * np.log10(max(np.sqrt(np.mean(pressure**2)), 1.0e-15) / 20.0e-6)
        ),
        f1a_ospl_db=float(f1a.ospl[0].detach().cpu()),
    )


def _bpf_lines(
    spectrum: Spectrum,
    bpf_hz: float,
    max_frequency_hz: float,
) -> tuple[np.ndarray, np.ndarray]:
    harmonics = np.arange(1, int(max_frequency_hz // bpf_hz) + 1)
    targets = harmonics * bpf_hz
    indices = np.array(
        [int(np.argmin(np.abs(spectrum.frequencies_hz - target))) for target in targets]
    )
    return targets, spectrum.spl_db[indices]


def _plot_convergence(
    spectra: list[Spectrum],
    *,
    bpf_hz: float,
    max_frequency_hz: float,
    output: Path,
) -> None:
    figure, axis = plt.subplots(figsize=(7.2, 4.6), constrained_layout=True)
    colors = plt.get_cmap("Set1").colors
    for index, spectrum in enumerate(spectra):
        frequencies, levels = _bpf_lines(spectrum, bpf_hz, max_frequency_hz)
        valid = frequencies <= spectrum.frequencies_hz[-1] + 1.0e-9
        axis.plot(
            frequencies[valid],
            levels[valid],
            marker="o",
            ms=3.5,
            lw=1.1,
            color=colors[index % len(colors)],
            label=f"{spectrum.samples_per_revolution} Punkte/Umdrehung",
        )
    axis.set(
        xlabel="Frequenz [Hz]",
        ylabel="Schalldruckpegel [dB re 20 µPa]",
        xlim=(0.0, max_frequency_hz),
    )
    axis.grid(alpha=0.25)
    axis.legend()
    figure.savefig(output.with_name("f1a_aufloesung_spektren.png"), dpi=240)
    figure.savefig(output.with_name("f1a_aufloesung_spektren.pdf"))
    plt.close(figure)


def _plot_directivity_spectra(
    frequencies_hz: np.ndarray,
    spl_db: np.ndarray,
    *,
    bpf_hz: float,
    max_frequency_hz: float,
    output: Path,
) -> None:
    labels = ("Rotorebene (90°)", "45° zur Achse", "Propellerachse (0°)")
    figure, axis = plt.subplots(figsize=(7.2, 4.6), constrained_layout=True)
    colors = plt.get_cmap("Set1").colors
    max_harmonic = int(max_frequency_hz // bpf_hz)
    targets = np.arange(1, max_harmonic + 1) * bpf_hz
    indices = np.array([int(np.argmin(np.abs(frequencies_hz - f))) for f in targets])
    valid = targets <= frequencies_hz[-1] + 1.0e-9
    for observer_index, label in enumerate(labels):
        axis.plot(
            targets[valid],
            spl_db[observer_index, indices[valid]],
            marker="o",
            ms=3.5,
            lw=1.1,
            color=colors[observer_index],
            label=label,
        )
    axis.set(
        xlabel="Frequenz [Hz]",
        ylabel="Schalldruckpegel [dB re 20 µPa]",
        xlim=(0.0, max_frequency_hz),
    )
    axis.grid(alpha=0.25)
    axis.legend()
    figure.savefig(output.with_name("f1a_richtungs_spektren_1p88m.png"), dpi=240)
    figure.savefig(output.with_name("f1a_richtungs_spektren_1p88m.pdf"))
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, default=DEFAULT_GEOMETRY)
    parser.add_argument("--output-directory", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--rpm", type=float, default=7000.0)
    parser.add_argument("--distance", type=float, default=1.88)
    parser.add_argument("--max-frequency", type=float, default=4000.0)
    args = parser.parse_args()

    output = args.output_directory.resolve()
    output.mkdir(parents=True, exist_ok=True)
    geometry_path = args.geometry.resolve()
    disk_observer = np.array([[0.0, -args.distance, 0.0]])
    samples_sweep = (36, 72, 144, 288)
    convergence = []
    for samples_per_revolution in samples_sweep:
        f1a, frequencies, spl = _run_f1a(
            geometry_path,
            rpm=args.rpm,
            v_inf=0.0,
            revolutions=1,
            samples_per_revolution=samples_per_revolution,
            observers=disk_observer,
        )
        convergence.append(_spectrum(f1a, frequencies, spl))

    rotation_sweep = []
    for revolutions in (1, 2, 4):
        f1a, frequencies, spl = _run_f1a(
            geometry_path,
            rpm=args.rpm,
            v_inf=0.0,
            revolutions=revolutions,
            samples_per_revolution=72,
            observers=disk_observer,
        )
        rotation_sweep.append(_spectrum(f1a, frequencies, spl))

    diagonal = args.distance / np.sqrt(2.0)
    observers = np.array(
        [
            [0.0, -args.distance, 0.0],
            [diagonal, -diagonal, 0.0],
            [args.distance, 0.0, 0.0],
        ]
    )
    _, direction_frequencies, direction_spl = _run_f1a(
        geometry_path,
        rpm=args.rpm,
        v_inf=0.0,
        revolutions=1,
        samples_per_revolution=288,
        observers=observers,
    )

    plt.style.use(["science", "no-latex"])
    plt.rcParams.update(
        {
            "font.size": 12,
            "axes.prop_cycle": plt.cycler(color=plt.get_cmap("Set1").colors),
        }
    )
    bpf_hz = args.rpm / 60.0 * 2.0
    base = output / "placeholder"
    _plot_convergence(
        convergence,
        bpf_hz=bpf_hz,
        max_frequency_hz=args.max_frequency,
        output=base,
    )
    _plot_directivity_spectra(
        direction_frequencies,
        direction_spl,
        bpf_hz=bpf_hz,
        max_frequency_hz=args.max_frequency,
        output=base,
    )

    with (output / "f1a_convergence_summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "sweep",
                "revolutions",
                "samples_per_revolution",
                "nyquist_hz",
                "pressure_rms_pa",
                "native_ospl_db",
                "f1a_zero_padded_ospl_db",
            ]
        )
        for sweep, spectra in (("samples", convergence), ("rotations", rotation_sweep)):
            for spectrum in spectra:
                writer.writerow(
                    [
                        sweep,
                        spectrum.revolutions,
                        spectrum.samples_per_revolution,
                        spectrum.frequencies_hz[-1],
                        spectrum.pressure_rms_pa,
                        spectrum.native_ospl_db,
                        spectrum.f1a_ospl_db,
                    ]
                )

    reference_frequencies, _ = _bpf_lines(
        convergence[-1], bpf_hz, args.max_frequency
    )
    with (output / "f1a_disk_plane_peaks.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "harmonic",
                "frequency_hz",
                *[
                    f"spl_db_{spectrum.samples_per_revolution}_samples"
                    for spectrum in convergence
                ],
            ]
        )
        for harmonic, frequency in enumerate(reference_frequencies, start=1):
            levels = []
            for spectrum in convergence:
                if frequency > spectrum.frequencies_hz[-1] + 1.0e-9:
                    levels.append("")
                    continue
                index = int(np.argmin(np.abs(spectrum.frequencies_hz - frequency)))
                levels.append(spectrum.spl_db[index])
            writer.writerow([harmonic, frequency, *levels])

    print(f"BPF: {bpf_hz:.6g} Hz")
    for spectrum in convergence:
        print(
            f"samples={spectrum.samples_per_revolution:3d}: "
            f"OSPL={spectrum.native_ospl_db:.4f} dB, "
            f"F1A-OSPL={spectrum.f1a_ospl_db:.4f} dB, "
            f"Nyquist={spectrum.frequencies_hz[-1]:.1f} Hz"
        )
    for spectrum in rotation_sweep:
        print(
            f"rotations={spectrum.revolutions}: "
            f"OSPL={spectrum.native_ospl_db:.4f} dB, "
            f"F1A-OSPL={spectrum.f1a_ospl_db:.4f} dB"
        )
    print(f"Saved results to {output}")


if __name__ == "__main__":
    main()
