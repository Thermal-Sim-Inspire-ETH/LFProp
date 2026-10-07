"""Generate the complete local verification figure suite for LFProp F1A."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib
import numpy as np
import pandas as pd
import torch
from scipy.optimize import brentq

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from LFProp import Analyze, Propeller  # noqa: E402
from LFProp.Analyze.aeroacoustics.f1a import F1A  # noqa: E402
from tests.test_f1a_validation import (  # noqa: E402
    DTYPE,
    _circular_state,
    _kernel_for_circular_source,
    _potential_oracle,
)
from validation.f1a_numerical_validation import (  # noqa: E402
    _evaluate,
    _periodic_resample,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

try:
    import scienceplots  # noqa: F401

    plt.style.use(["science", "no-latex"])
except ImportError:
    pass

plt.rcParams.update(
    {
        "font.size": 12,
        "axes.prop_cycle": plt.cycler(color=plt.get_cmap("Set1").colors),
    }
)


def _save(figure: plt.Figure, output: Path, stem: str) -> None:
    figure.tight_layout()
    figure.savefig(output / f"{stem}.png", dpi=300)
    figure.savefig(output / f"{stem}.pdf")
    plt.close(figure)


def _new_propeller(geometry: Path, samples: int) -> Propeller:
    return Propeller.from_file(
        geometry,
        simulation=Analyze.Simulation(1, samples, "cpu"),
    )


def _run_f1a(
    geometry: Path,
    samples: int,
    rpm: float,
    observers: np.ndarray,
    *,
    batch_size: int | None = None,
) -> F1A:
    propeller = _new_propeller(geometry, samples)
    bemt = Analyze.BEMT(propeller, rpm=rpm, v_inf=0.0)
    result = Analyze.F1A(propeller, bemt)
    result.run(
        observers,
        60.0 / rpm,
        samples,
        observer_batch_size=batch_size,
    )
    return result


def kernel_oracle_figure(output: Path) -> dict[str, float]:
    times = torch.linspace(0.001, 0.017, 21, dtype=DTYPE)
    observers = torch.tensor([[1.4, -0.8, 1.1], [2.1, 0.4, -0.7]], dtype=DTYPE)
    parameters = {
        "radius": 0.23,
        "omega": 91.0,
        "sound_speed": 343.0,
        "thickness_strength": 0.0047,
        "dipole_strength": 0.0023,
    }
    kernel = _kernel_for_circular_source(times, **parameters)
    actual = kernel._calculate_source_pressures(observers)
    expected_pairs = [
        [_potential_oracle(time, observer, **parameters) for time in times]
        for observer in observers
    ]
    expected = [
        torch.stack(
            [torch.stack([pair[index] for pair in row]) for row in expected_pairs]
        ).numpy()
        for index in range(2)
    ]
    labels = ("Dickenanteil", "Lastanteil")
    figure, axes = plt.subplots(1, 2, figsize=(8.0, 3.5))
    maximum_error = 0.0
    for axis, label, reference, calculated in zip(
        axes, labels, expected, actual, strict=True
    ):
        values = calculated[:, :, 0, 0].numpy()
        low = min(reference.min(), values.min())
        high = max(reference.max(), values.max())
        axis.plot([low, high], [low, high], color="black", linestyle="--")
        axis.scatter(reference.ravel(), values.ravel(), s=18)
        axis.set_xlabel("Referenzdruck [Pa]")
        axis.set_ylabel("LFProp-Druck [Pa]")
        axis.text(0.04, 0.92, label, transform=axis.transAxes, va="top")
        maximum_error = max(maximum_error, float(np.max(np.abs(values - reference))))
    _save(figure, output, "01_kernel_gegen_autodiff_referenz")
    return {"kernel_maximum_absolute_error_pa": maximum_error}


def stationary_dipole_figure(output: Path) -> dict[str, float]:
    distances = torch.logspace(-0.3, 1.3, 60, dtype=DTYPE)
    position = torch.zeros((1, 1, 1, 3), dtype=DTYPE)
    zero = torch.zeros_like(position)
    force = torch.tensor([2.0, 0.0, 0.0], dtype=DTYPE)
    strength = 0.017
    kernel = object.__new__(F1A)
    kernel.a_inf = torch.tensor(343.0, dtype=DTYPE)
    kernel.thickness_strength = torch.tensor([0.29], dtype=DTYPE)
    kernel.dipole_strength = torch.tensor([strength], dtype=DTYPE)
    kernel._selected_sections = torch.tensor([True])
    kernel.kinematics = SimpleNamespace(
        section_position_global_frame=position,
        section_velocity_global_frame=zero,
        section_acceleration_global_frame=zero,
        section_jerk_global_frame=zero,
    )
    kernel.global_loads = force.reshape(1, 1, 1, 3)
    kernel.global_load_derivative = zero
    observers = torch.stack(
        (distances, torch.zeros_like(distances), torch.zeros_like(distances)), dim=1
    )
    thickness, loading = kernel._calculate_source_pressures(observers)
    pressure = loading[:, 0, 0, 0]
    exact = strength * kernel.a_inf * force[0] / distances.square()
    figure, axis = plt.subplots(figsize=(5.2, 3.5))
    axis.loglog(distances, pressure, label="LFProp")
    axis.loglog(distances, exact, linestyle="--", label="Exakte $r^{-2}$-Lösung")
    axis.set_xlabel("Beobachterabstand [m]")
    axis.set_ylabel("Druckbetrag [Pa]")
    axis.legend()
    _save(figure, output, "02_stationaerer_dipol_abstandsskalierung")
    return {
        "stationary_dipole_maximum_relative_error": float(
            torch.max(torch.abs((pressure - exact) / exact))
        ),
        "stationary_thickness_maximum_pa": float(torch.max(torch.abs(thickness))),
    }


def convergence_figure(
    output: Path, geometry: Path, rpm: float
) -> tuple[dict[str, float], dict[int, tuple[np.ndarray, np.ndarray]]]:
    observers = np.array([[1.0, 1.0, 0.0], [1.0, 0.0, 1.0]])
    resolutions = (90, 180, 360, 720)
    solutions = {
        resolution: _evaluate(geometry, resolution, rpm, observers)
        for resolution in resolutions
    }
    reference_pressure, reference_ospl = solutions[720]
    errors = []
    ospl_errors = []
    symmetry = []
    for resolution in resolutions[:-1]:
        pressure, ospl = solutions[resolution]
        resampled = _periodic_resample(pressure, 720)
        errors.append(
            float(
                np.max(
                    np.linalg.norm(resampled - reference_pressure, axis=1)
                    / np.linalg.norm(reference_pressure, axis=1)
                )
            )
        )
        ospl_errors.append(float(np.max(np.abs(ospl - reference_ospl))))
        symmetry.append(float(abs(ospl[0] - ospl[1])))
    figure, axis = plt.subplots(figsize=(5.2, 3.5))
    axis.loglog(resolutions[:-1], errors, marker="o")
    axis.set_xlabel("Zeitschritte pro Umdrehung")
    axis.set_ylabel("Maximaler relativer $L_2$-Fehler")
    axis.grid(True, which="both", alpha=0.25)
    _save(figure, output, "03_zeitliche_konvergenz")
    return {
        "convergence_360_relative_l2_error": errors[-1],
        "convergence_360_ospl_error_db": ospl_errors[-1],
        "symmetry_360_ospl_error_db": symmetry[-1],
    }, solutions


def rotational_symmetry_figure(
    output: Path, geometry: Path, rpm: float
) -> dict[str, float]:
    angles = np.linspace(0.0, 2.0 * np.pi, 37)[:-1]
    observers = np.column_stack((np.ones_like(angles), np.cos(angles), np.sin(angles)))
    result = _run_f1a(geometry, 360, rpm, observers, batch_size=9)
    levels = result.ospl.numpy()
    difference = levels - levels.mean()
    figure, axis = plt.subplots(figsize=(5.2, 3.5))
    axis.plot(np.rad2deg(angles), difference, marker="o", markersize=3)
    axis.set_xlabel("Azimutwinkel [Grad]")
    axis.set_ylabel("OSPL-Abweichung vom Mittelwert [dB]")
    axis.grid(True, alpha=0.25)
    _save(figure, output, "04_rotationssymmetrie")
    return {"rotational_symmetry_peak_to_peak_db": float(np.ptp(levels))}


def harmonic_figure(
    output: Path, geometry: Path, rpm: float, solution: np.ndarray
) -> dict[str, float]:
    pressure = solution[0]
    amplitudes = np.abs(np.fft.rfft(pressure)) / pressure.size
    amplitudes[1:-1] *= math.sqrt(2.0)
    shaft_harmonic = np.arange(amplitudes.size)
    reference = 20.0e-6
    levels = 20.0 * np.log10(np.maximum(amplitudes, 1.0e-15) / reference)
    propeller = _new_propeller(geometry, pressure.size)
    blades = propeller.n_blades
    shown = shaft_harmonic <= 24
    bpf = shown & (shaft_harmonic % blades == 0) & (shaft_harmonic > 0)
    cancelled = shown & ~bpf & (shaft_harmonic > 0)
    figure, axis = plt.subplots(figsize=(6.0, 3.5))
    axis.stem(
        shaft_harmonic[bpf],
        levels[bpf],
        linefmt="C0-",
        markerfmt="C0o",
        basefmt=" ",
        label="Blattfolge-Harmonische",
    )
    axis.scatter(
        shaft_harmonic[cancelled],
        levels[cancelled],
        color="C1",
        s=18,
        label="Ausgelöschte Wellen-Harmonische",
    )
    axis.set_xlabel("Harmonische der Wellendrehzahl")
    axis.set_ylabel("Schalldruckpegel [dB re 20 µPa]")
    axis.legend()
    _save(figure, output, "05_blattzahl_harmonische_ausloeschung")
    strongest_cancelled = float(np.max(amplitudes[cancelled]))
    strongest_bpf = float(np.max(amplitudes[bpf]))
    return {"non_bpf_to_bpf_amplitude_ratio": strongest_cancelled / strongest_bpf}


def far_field_figure(output: Path, geometry: Path, rpm: float) -> dict[str, float]:
    radii = np.geomspace(1.0, 16.0, 9)
    observers = np.column_stack((np.zeros_like(radii), radii, np.zeros_like(radii)))
    result = _run_f1a(geometry, 360, rpm, observers)
    amplitudes = np.abs(np.fft.rfft(result.p_tot.numpy(), axis=1)) / 360
    bpf_bin = result.propeller.n_blades
    bpf_amplitude = math.sqrt(2.0) * amplitudes[:, bpf_bin]
    scaled = bpf_amplitude[0] * radii[0] / radii
    figure, axis = plt.subplots(figsize=(5.2, 3.5))
    axis.loglog(radii, bpf_amplitude, marker="o", label="LFProp-BPF")
    axis.loglog(radii, scaled, linestyle="--", label="$r^{-1}$-Referenz")
    axis.set_xlabel("Beobachterabstand [m]")
    axis.set_ylabel("BPF-Druckamplitude [Pa RMS]")
    axis.legend()
    _save(figure, output, "06_fernfeld_abstandsskalierung")
    slope = float(np.polyfit(np.log(radii[-4:]), np.log(bpf_amplitude[-4:]), 1)[0])
    return {"far_field_log_log_slope": slope}


def batching_figure(output: Path, geometry: Path, rpm: float) -> dict[str, float]:
    observers = np.array(
        [[1.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.4, 0.0], [2.0, -0.4, 0.7]]
    )
    unbatched = _run_f1a(geometry, 240, rpm, observers)
    batched = _run_f1a(geometry, 240, rpm, observers, batch_size=2)
    residual = batched.p_tot.numpy() - unbatched.p_tot.numpy()
    phase = np.arange(240) / 240.0
    figure, axis = plt.subplots(figsize=(5.8, 3.5))
    axis.plot(phase, residual.T)
    axis.set_xlabel("Umdrehungsphase")
    axis.set_ylabel("Druckdifferenz [Pa]")
    maximum_error = float(np.max(np.abs(residual)))
    if maximum_error == 0.0:
        axis.set_ylim(-1.0e-15, 1.0e-15)
        axis.text(
            0.5,
            0.88,
            "Maximale Differenz = 0 Pa",
            transform=axis.transAxes,
            ha="center",
        )
    axis.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    _save(figure, output, "07_beobachter_batching_invarianz")
    return {"batching_maximum_absolute_error_pa": maximum_error}


def retarded_time_figure(output: Path, rpm: float) -> dict[str, float]:
    radius = 0.23
    omega = 2.0 * np.pi * rpm / 60.0
    sound_speed = 343.0
    observer = np.array([1.4, -0.8, 1.1])
    rotation_period = 60.0 / rpm
    rotation_count = 6
    source_times = np.linspace(
        0.0,
        rotation_count * rotation_period,
        rotation_count * 720 + 1,
    )
    positions = np.stack(
        [_circular_state(torch.tensor(t), radius, omega).numpy() for t in source_times]
    )
    reception = (
        source_times + np.linalg.norm(observer - positions, axis=1) / sound_speed
    )
    observer_times = np.linspace(reception[2], reception[-3], 1200)
    interpolated = np.interp(observer_times, reception, source_times)

    def residual(source_time: float, observer_time: float) -> float:
        position = _circular_state(torch.tensor(source_time), radius, omega).numpy()
        return (
            source_time
            + np.linalg.norm(observer - position) / sound_speed
            - observer_time
        )

    roots = np.array(
        [
            brentq(residual, source_times[0], source_times[-1], args=(time,))
            for time in observer_times
        ]
    )
    error = interpolated - roots
    figure, axis = plt.subplots(figsize=(5.8, 3.5))
    axis.plot(observer_times * 1000.0, error * 1.0e9)
    first_reception = reception[0]
    axis.axvline(
        first_reception * 1000.0,
        color="black",
        linestyle="--",
        linewidth=1.2,
    )
    axis.text(
        first_reception * 1000.0 - 0.65,
        0.50,
        "Erstes empfangenes Geräusch",
        transform=axis.get_xaxis_transform(),
        rotation=90,
        va="center",
        ha="center",
        fontsize=9,
    )
    for rotation_index in range(1, rotation_count + 1):
        boundary = first_reception + rotation_index * rotation_period
        if boundary > reception[-1]:
            break
        axis.axvline(
            boundary * 1000.0,
            color="black",
            linestyle="--",
            linewidth=0.8,
            alpha=0.6,
        )
        axis.text(
            boundary * 1000.0,
            0.96,
            f"U{rotation_index}",
            transform=axis.get_xaxis_transform(),
            va="top",
            ha="right",
            fontsize=9,
        )
    axis.set_xlim(0.0, reception[-1] * 1000.0)
    axis.set_xlabel("Beobachterzeit [ms]")
    axis.set_ylabel("Emissionszeitfehler [ns]")
    axis.grid(True, alpha=0.25)
    _save(figure, output, "08_retardierte_zeit_gegen_nullstellensuche")
    return {"retarded_time_maximum_error_s": float(np.max(np.abs(error)))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, default=Path("Data/10x7E.pkl"))
    parser.add_argument("--rpm", type=float, default=7000.0)
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=Path("Figures/acoustic_validation/f1a"),
    )
    arguments = parser.parse_args()
    arguments.output_directory.mkdir(parents=True, exist_ok=True)

    metrics: dict[str, float] = {}
    metrics.update(kernel_oracle_figure(arguments.output_directory))
    metrics.update(stationary_dipole_figure(arguments.output_directory))
    convergence, solutions = convergence_figure(
        arguments.output_directory, arguments.geometry, arguments.rpm
    )
    metrics.update(convergence)
    metrics.update(
        rotational_symmetry_figure(
            arguments.output_directory, arguments.geometry, arguments.rpm
        )
    )
    metrics.update(
        harmonic_figure(
            arguments.output_directory,
            arguments.geometry,
            arguments.rpm,
            solutions[720][0],
        )
    )
    metrics.update(
        far_field_figure(arguments.output_directory, arguments.geometry, arguments.rpm)
    )
    metrics.update(
        batching_figure(arguments.output_directory, arguments.geometry, arguments.rpm)
    )
    metrics.update(retarded_time_figure(arguments.output_directory, arguments.rpm))
    table = pd.DataFrame(
        [{"metric": name, "value": value} for name, value in metrics.items()]
    )
    table.to_csv(arguments.output_directory / "f1a_validation_metrics.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
