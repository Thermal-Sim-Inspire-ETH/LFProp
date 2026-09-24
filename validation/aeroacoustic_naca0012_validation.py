"""Validate LFProp TBL-noise models against NASA NACA 0012 measurements.

The measurements are the 1/3-octave, scaled sound-pressure levels distributed
as the UCI Airfoil Self-Noise dataset.  They originate from NASA RP-1218:
https://ntrs.nasa.gov/citations/19890016302

Only zero-incidence, tripped-boundary-layer cases are used.  Those cases make
the supplied suction-side displacement thickness applicable to both faces.
BPM is therefore evaluated entirely from measured dataset inputs.  The
Roger--Moreau and TNO models additionally need wall shear and, for TNO, a
boundary-layer thickness; these unavailable quantities are supplied by the
explicit flat-plate/equilibrium closure documented below.  Their errors are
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
from LFProp.Analyze.aeroacoustics._tno import (
    boundary_layer_thickness,
    tno_blade_surface_spectrum,
)
from LFProp.Analyze.aeroacoustics.bpm_components.tbl import compute_tbl_noise

AIR_DENSITY_KG_M3 = 1.225
AIR_DYNAMIC_VISCOSITY_PA_S = 1.7894e-5
SOUND_SPEED_M_S = 340.3
REFERENCE_PRESSURE_PA = 20.0e-6
NASA_SPAN_M = 0.4572
NASA_OBSERVER_DISTANCE_M = 1.22
ONE_THIRD_OCTAVE_RATIO = 2.0 ** (1.0 / 6.0) - 2.0 ** (-1.0 / 6.0)
BOUNDARY_LAYER_SHAPE_FACTOR = 1.4


@dataclass(frozen=True)
class Spectrum:
    frequency_hz: np.ndarray
    measured_scaled_spl_db: np.ndarray
    bpm_scaled_spl_db: np.ndarray
    roger_moreau_scaled_spl_db: np.ndarray
    tno_scaled_spl_db: np.ndarray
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
) -> tuple[float, float]:
    """Return flat-plate skin friction and estimated delta_99.

    The local turbulent flat-plate correlation Cf=0.0592 Re_x**(-1/5) is
    used only because the public acoustic dataset does not contain wall shear.
    Momentum thickness is delta*/H with H=1.4; LFProp's Drela relation then
    maps the integral state to delta_99 for the TNO equilibrium reconstruction.
    """
    reynolds = AIR_DENSITY_KG_M3 * velocity * chord / AIR_DYNAMIC_VISCOSITY_PA_S
    skin_friction = 0.0592 * reynolds ** (-0.2)
    momentum = displacement / BOUNDARY_LAYER_SHAPE_FACTOR
    delta_99 = boundary_layer_thickness(
        _tensor(momentum),
        _tensor(displacement),
        _tensor(BOUNDARY_LAYER_SHAPE_FACTOR),
        _tensor(velocity / SOUND_SPEED_M_S),
        validate=True,
    )
    return skin_friction, float(delta_99)


def _roger_moreau_scaled_spectrum(
    frequencies: np.ndarray,
    chord: float,
    velocity: float,
    displacement: float,
) -> np.ndarray:
    omega = _tensor(2.0 * np.pi * frequencies)
    convection_velocity = _tensor(0.8 * velocity)
    skin_friction, _ = _closure_inputs(chord, velocity, displacement)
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
    # Roger--Moreau's Eq. 4 uses the native 1/(8*pi) normalization.  The
    # physical band variance is 4*S_BB*domega; two identical faces radiate.
    band_pressure_squared = 2.0 * 4.0 * native_psd * bandwidth_rad_s
    spl = 10.0 * torch.log10(band_pressure_squared / REFERENCE_PRESSURE_PA**2)
    return spl.numpy() - _scaling_db(velocity, displacement)


def _tno_scaled_spectrum(
    frequencies: np.ndarray,
    chord: float,
    velocity: float,
    displacement: float,
    quadrature_order: int,
) -> np.ndarray:
    omega = _tensor(2.0 * np.pi * frequencies)
    skin_friction, delta_99 = _closure_inputs(
        chord=chord,
        velocity=velocity,
        displacement=displacement,
    )
    stationary_surface_spectrum = tno_blade_surface_spectrum(
        omega,
        _tensor([velocity]),
        _tensor([[1.0, 1.0]]),
        _tensor([[skin_friction, skin_friction]]),
        _tensor([[delta_99, delta_99]]),
        density=AIR_DENSITY_KG_M3,
        kinematic_viscosity=(AIR_DYNAMIC_VISCOSITY_PA_S / AIR_DENSITY_KG_M3),
        sound_speed=SOUND_SPEED_M_S,
        convection_speed_ratio=1.0,
        quadrature_order=quadrature_order,
        validate=True,
    )[:, 0, :]
    propagation = NASA_SPAN_M / (4.0 * math.pi * NASA_OBSERVER_DISTANCE_M**2)
    bandwidth_rad_s = omega * ONE_THIRD_OCTAVE_RATIO
    band_pressure_squared = (
        stationary_surface_spectrum.sum(dim=-1) * propagation * bandwidth_rad_s
    )
    spl = 10.0 * torch.log10(band_pressure_squared / REFERENCE_PRESSURE_PA**2)
    return spl.numpy() - _scaling_db(velocity, displacement)


def load_spectra(path: Path, quadrature_order: int) -> list[Spectrum]:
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
                roger_moreau_scaled_spl_db=_roger_moreau_scaled_spectrum(
                    frequencies, chord, velocity, displacement
                ),
                tno_scaled_spl_db=_tno_scaled_spectrum(
                    frequencies,
                    chord,
                    velocity,
                    displacement,
                    quadrature_order,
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("tmp/airfoil_self_noise/airfoil_self_noise.dat"),
    )
    parser.add_argument("--quadrature-order", type=int, default=24)
    parser.add_argument("--output-dir", type=Path, default=Path("Figures"))
    args = parser.parse_args()

    spectra = load_spectra(args.data, args.quadrature_order)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output_dir / "naca0012_tbl_validation_metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "samples", "rmse_db", "mae_db", "bias_db"])
        for label, attribute in (
            ("BPM", "bpm_scaled_spl_db"),
            ("Roger-Moreau", "roger_moreau_scaled_spl_db"),
            ("TNO", "tno_scaled_spl_db"),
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
            label="NASA-Messung",
        )
        axis.semilogx(
            selected.frequency_hz,
            selected.bpm_scaled_spl_db,
            label="BPM",
        )
        axis.semilogx(
            selected.frequency_hz,
            selected.roger_moreau_scaled_spl_db,
            label="Roger--Moreau (Closure)",
        )
        axis.semilogx(
            selected.frequency_hz,
            selected.tno_scaled_spl_db,
            label="TNO (Closure)",
        )
        axis.set_xlabel("Frequenz in Hz")
        axis.set_ylabel("Skalierter Terzbandpegel in dB")
        axis.grid(True, which="both", alpha=0.25)
        axis.legend()
        figure.tight_layout()
        figure.savefig(
            args.output_dir / "naca0012_tbl_validation.png",
            dpi=220,
        )
        plt.close(figure)

    for label, attribute in (
        ("BPM", "bpm_scaled_spl_db"),
        ("Roger-Moreau", "roger_moreau_scaled_spl_db"),
        ("TNO", "tno_scaled_spl_db"),
    ):
        count, rmse, mae, bias = _metrics(spectra, attribute)
        print(
            f"{label:13s} n={count:3d} RMSE={rmse:7.3f} dB "
            f"MAE={mae:7.3f} dB bias={bias:7.3f} dB"
        )


if __name__ == "__main__":
    main()
