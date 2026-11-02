"""Validate LFProp TBL-noise models against NASA NACA 0012 measurements.

The measurements are the 1/3-octave, scaled sound-pressure levels distributed
as the UCI Airfoil Self-Noise dataset.  They originate from NASA RP-1218:
https://ntrs.nasa.gov/citations/19890016302

Only zero-incidence, tripped-boundary-layer cases are used.  Those cases make
the supplied suction-side displacement thickness applicable to both faces.
BPM is therefore evaluated entirely from measured dataset inputs.  The
Amiet additionally needs wall shear; this unavailable quantity is supplied by
the explicit flat-plate closure documented below. Its errors are
thus closure-dependent and are not strict model-only validation errors.
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
import scienceplots  # noqa: F401
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from LFProp.Analyze.aeroacoustics._roger_moreau import (
    chase_howe_wall_pressure_psd,
    corrected_strip_pressure_psd,
    roger_moreau_l_te,
    spanwise_pressure_spectrum,
)
from LFProp.Analyze.aeroacoustics.bpm_components.tbl import compute_tbl_noise

AIR_DENSITY_KG_M3 = 1.225
AIR_DYNAMIC_VISCOSITY_PA_S = 1.7894e-5
SOUND_SPEED_M_S = 340.3
REFERENCE_PRESSURE_PA = 20.0e-6
NASA_SPAN_M = 0.4572
NASA_OBSERVER_DISTANCE_M = 1.22
ONE_THIRD_OCTAVE_RATIO = 2.0 ** (1.0 / 6.0) - 2.0 ** (-1.0 / 6.0)
LINE_WIDTH = 2.4


@dataclass(frozen=True)
class Spectrum:
    frequency_hz: np.ndarray
    measured_scaled_spl_db: np.ndarray
    bpm_scaled_spl_db: np.ndarray
    amiet_scaled_spl_db: np.ndarray
    chord_m: float
    velocity_m_s: float
    displacement_thickness_m: float


def _tensor(values: object) -> torch.Tensor:
    return torch.as_tensor(values, dtype=torch.float64)


def _scaling_db(velocity: float, displacement: float) -> float:
    mach = velocity / SOUND_SPEED_M_S
    scale = mach**5 * displacement * NASA_SPAN_M / NASA_OBSERVER_DISTANCE_M**2
    return 10.0 * math.log10(scale)


def _bpm_scaled_spectrum(
    frequencies: np.ndarray,
    chord: float,
    velocity: float,
    displacement: float,
) -> np.ndarray:
    reynolds = AIR_DENSITY_KG_M3 * velocity * chord / AIR_DYNAMIC_VISCOSITY_PA_S
    # Setting the propagation factor to 1/delta* evaluates the NASA scaled
    # spectrum directly because alpha=0 gives delta_p*=delta_s*.
    inverse_displacement = _tensor([[[[1.0 / displacement]]]])
    power_ratio = compute_tbl_noise(
        _tensor(frequencies),
        _tensor([chord]),
        _tensor([0.0]),
        _tensor([velocity]),
        _tensor([reynolds]),
        _tensor([velocity / SOUND_SPEED_M_S]),
        _tensor([displacement]),
        _tensor([displacement]),
        inverse_displacement,
        inverse_displacement,
    )
    return 10.0 * np.log10(power_ratio[:, 0, 0, 0, 0].numpy())


def _closure_inputs(
    chord: float,
    velocity: float,
    displacement: float,
) -> float:
    """Return the flat-plate skin-friction coefficient.

    The local turbulent flat-plate correlation Cf=0.0592 Re_x**(-1/5) is
    used only because the public acoustic dataset does not contain wall shear.
    """
    reynolds = AIR_DENSITY_KG_M3 * velocity * chord / AIR_DYNAMIC_VISCOSITY_PA_S
    return 0.0592 * reynolds ** (-0.2)


def _amiet_scaled_spectrum(
    frequencies: np.ndarray,
    chord: float,
    velocity: float,
    displacement: float,
) -> np.ndarray:
    omega = _tensor(2.0 * np.pi * frequencies)
    convection_velocity = _tensor(0.8 * velocity)
    skin_friction = _closure_inputs(chord, velocity, displacement)
    wall_shear = _tensor(0.5 * AIR_DENSITY_KG_M3 * velocity**2 * skin_friction)
    phi_pp = chase_howe_wall_pressure_psd(
        omega,
        _tensor(displacement),
        wall_shear,
        _tensor(velocity),
        validate=True,
    )
    s_qq = spanwise_pressure_spectrum(
        phi_pp,
        omega,
        convection_velocity,
        validate=True,
    )
    mach = velocity / SOUND_SPEED_M_S
    beta_squared = 1.0 - mach**2
    half_chord = 0.5 * chord
    k_x = omega / convection_velocity
    l_te = roger_moreau_l_te(
        half_chord * k_x,
        omega * half_chord / velocity,
        omega / SOUND_SPEED_M_S * half_chord / beta_squared,
        _tensor(mach),
        torch.zeros_like(omega),
        validate=True,
    )
    native_psd = corrected_strip_pressure_psd(
        omega,
        _tensor(chord),
        _tensor(NASA_OBSERVER_DISTANCE_M),
        _tensor(SOUND_SPEED_M_S),
        _tensor(beta_squared * NASA_OBSERVER_DISTANCE_M**2),
        _tensor(NASA_SPAN_M),
        torch.abs(l_te).square(),
        s_qq,
        validate=True,
    )
    bandwidth_rad_s = omega * ONE_THIRD_OCTAVE_RATIO
    # The Amiet strip equation uses the native 1/(8*pi) normalization.  The
    # physical band variance is 4*S_BB*domega; two identical faces radiate.
    band_pressure_squared = 2.0 * 4.0 * native_psd * bandwidth_rad_s
    spl = 10.0 * torch.log10(band_pressure_squared / REFERENCE_PRESSURE_PA**2)
    return spl.numpy() - _scaling_db(velocity, displacement)


def load_spectra(path: Path) -> list[Spectrum]:
    data = np.loadtxt(path)
    data = data[np.isclose(data[:, 1], 0.0)]
    spectra: list[Spectrum] = []
    keys = np.unique(data[:, [2, 3, 4]], axis=0)
    for chord, velocity, displacement in keys:
        mask = (
            np.isclose(data[:, 2], chord)
            & np.isclose(data[:, 3], velocity)
            & np.isclose(data[:, 4], displacement)
        )
        rows = data[mask]
        order = np.argsort(rows[:, 0])
        rows = rows[order]
        frequencies = rows[:, 0]
        spectra.append(
            Spectrum(
                frequency_hz=frequencies,
                measured_scaled_spl_db=rows[:, 5],
                bpm_scaled_spl_db=_bpm_scaled_spectrum(
                    frequencies, chord, velocity, displacement
                ),
                amiet_scaled_spl_db=_amiet_scaled_spectrum(
                    frequencies, chord, velocity, displacement
                ),
                chord_m=float(chord),
                velocity_m_s=float(velocity),
                displacement_thickness_m=float(displacement),
            )
        )
    return spectra


def _metrics(
    spectra: list[Spectrum], attribute: str
) -> tuple[int, float, float, float]:
    measured = np.concatenate([item.measured_scaled_spl_db for item in spectra])
    predicted = np.concatenate([getattr(item, attribute) for item in spectra])
    finite = np.isfinite(predicted)
    error = predicted[finite] - measured[finite]
    return (
        int(finite.sum()),
        float(np.sqrt(np.mean(error**2))),
        float(np.mean(np.abs(error))),
        float(np.mean(error)),
    )


def _save_validation_scatter(spectra: list[Spectrum], output_dir: Path) -> None:
    measured = np.concatenate([item.measured_scaled_spl_db for item in spectra])
    models = (
        ("BPM", "bpm_scaled_spl_db"),
        ("Amiet", "amiet_scaled_spl_db"),
    )
    predicted_sets = [
        np.concatenate([getattr(item, attribute) for item in spectra])
        for _, attribute in models
    ]
    finite_values = np.concatenate(
        [measured, *[values[np.isfinite(values)] for values in predicted_sets]]
    )
    lower = 5.0 * np.floor(finite_values.min() / 5.0)
    upper = 5.0 * np.ceil(finite_values.max() / 5.0)

    figure, axes = plt.subplots(1, 2, figsize=(7.6, 3.7), sharex=True, sharey=True)
    for axis, (label, _), predicted in zip(axes, models, predicted_sets):
        finite = np.isfinite(predicted)
        axis.scatter(
            measured[finite],
            predicted[finite],
            s=16,
            alpha=0.55,
            edgecolors="none",
        )
        axis.plot(
            [lower, upper],
            [lower, upper],
            color="0.2",
            linestyle="--",
            linewidth=LINE_WIDTH,
        )
        error = predicted[finite] - measured[finite]
        rmse = np.sqrt(np.mean(error**2))
        bias = np.mean(error)
        axis.text(
            0.05,
            0.95,
            f"{label}\nRMSE = {rmse:.1f} dB\nBias = {bias:+.1f} dB",
            transform=axis.transAxes,
            va="top",
        )
        axis.set_xlim(lower, upper)
        axis.set_ylim(lower, upper)
        axis.set_aspect("equal", adjustable="box")
        axis.set_xlabel("Gemessener skalierter Pegel [dB]")
        axis.grid(True, alpha=0.25)
    axes[0].set_ylabel("Berechneter skalierter Pegel [dB]")
    figure.tight_layout()
    for suffix in ("png", "pdf"):
        figure.savefig(
            output_dir / f"naca0012_tbl_validation_scatter.{suffix}",
            dpi=300,
            bbox_inches="tight",
        )
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("tmp/airfoil_self_noise/airfoil_self_noise.dat"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("Figures/acoustic_validation"),
    )
    args = parser.parse_args()

    spectra = load_spectra(args.data)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output_dir / "naca0012_tbl_validation_metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "samples", "rmse_db", "mae_db", "bias_db"])
        for label, attribute in (
            ("BPM", "bpm_scaled_spl_db"),
            ("Amiet", "amiet_scaled_spl_db"),
        ):
            writer.writerow([label, *_metrics(spectra, attribute)])

    selected = max(spectra, key=lambda item: item.velocity_m_s * item.chord_m)
    with plt.style.context(["science", "no-latex"]):
        plt.rcParams.update(
            {
                "font.size": 12,
                "axes.prop_cycle": plt.cycler(color=plt.get_cmap("Set1").colors),
            }
        )
        figure, axis = plt.subplots(figsize=(6.4, 4.2))
        axis.semilogx(
            selected.frequency_hz,
            selected.measured_scaled_spl_db,
            "o",
            markersize=6,
            label="NASA-Messung",
        )
        axis.semilogx(
            selected.frequency_hz,
            selected.bpm_scaled_spl_db,
            linewidth=LINE_WIDTH,
            label="BPM",
        )
        axis.semilogx(
            selected.frequency_hz,
            selected.amiet_scaled_spl_db,
            linewidth=LINE_WIDTH,
            label="Amiet",
        )
        axis.set_xlabel("Frequenz in Hz")
        axis.set_ylabel("Skalierter Terzbandpegel in dB")
        axis.grid(True, which="both", alpha=0.25)
        axis.legend()
        figure.tight_layout()
        figure.savefig(
            args.output_dir / "naca0012_tbl_validation.png",
            dpi=300,
        )
        figure.savefig(args.output_dir / "naca0012_tbl_validation.pdf")
        plt.close(figure)
        _save_validation_scatter(spectra, args.output_dir)

    for label, attribute in (
        ("BPM", "bpm_scaled_spl_db"),
        ("Amiet", "amiet_scaled_spl_db"),
    ):
        count, rmse, mae, bias = _metrics(spectra, attribute)
        print(
            f"{label:13s} n={count:3d} RMSE={rmse:7.3f} dB "
            f"MAE={mae:7.3f} dB bias={bias:7.3f} dB"
        )


if __name__ == "__main__":
    main()
