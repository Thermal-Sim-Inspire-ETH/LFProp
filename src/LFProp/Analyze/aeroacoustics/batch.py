"""Batched acoustic kernels used by population-based optimization."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

from ..acoustic_metrics import (
    a_weighting_db,
    power_ratio_to_spl,
    spl_spectrum_to_overall_level,
    time_domain_to_spl_spectrum,
)
from ..kinematics import Kinematics
from ._bpm_common import safe_log10
from ._common import observer_tensor
from ._retarded_geometry import _interpolate_reception_time_values
from .bpm import BPM
from .bpm_components import lbl, tbl, teb, ti, tv
from .f1a import F1A


def _require_compatible(models: Sequence[F1A | BPM]) -> None:
    if not models:
        raise ValueError("models must not be empty.")
    first = models[0]
    expected = (
        first.device,
        first.dtype,
        first.n_sections,
        first.n_blades,
        first.n_source_times,
    )
    for model in models[1:]:
        actual = (
            model.device,
            model.dtype,
            model.n_sections,
            model.n_blades,
            model.n_source_times,
        )
        if actual != expected:
            raise ValueError("Batched acoustic models must use compatible grids.")


def _batched_interpolate(
    observer_times: torch.Tensor,
    source_times: torch.Tensor,
    source_values: torch.Tensor,
) -> torch.Tensor:
    """Vectorize the canonical retarded-time interpolation over candidates."""
    return torch.vmap(_interpolate_reception_time_values)(
        observer_times,
        source_times,
        source_values,
    )


@torch.inference_mode()
def run_f1a_batch(
    models: Sequence[F1A],
    observers: np.ndarray | torch.Tensor,
    *,
    observer_batch_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return batched F1A ``(OSPL, OASPL)`` arrays with shape ``(N, O)``."""
    _require_compatible(models)
    first = models[0]
    # The vectorized kernel below evaluates compact volume thickness sources.
    # Surface models use their own thickness hook and the shared scalar runner.
    from .f1a_panel import F1APanel

    if any(isinstance(model, F1APanel) for model in models):
        for model in models:
            model.run(
                observers,
                model.propeller.simulation.duration,
                n_observer_times=model.n_source_times,
                observer_batch_size=observer_batch_size,
            )
        return (
            torch.stack([model.ospl for model in models]),
            torch.stack([model.oaspl for model in models]),
        )
    observer_values = observer_tensor(
        observers,
        dtype=first.dtype,
        device=first.device,
    )
    chunk_size = (
        int(observer_values.shape[0])
        if observer_batch_size is None
        else int(observer_batch_size)
    )
    if chunk_size <= 0:
        raise ValueError("observer_batch_size must be positive.")

    selected = [model._selected_sections for model in models]
    if any(not torch.equal(mask, selected[0]) for mask in selected[1:]):
        raise ValueError("Batched F1A models must select the same sections.")
    mask = selected[0]
    position = torch.stack(
        [model.kinematics.section_position_global_frame[:, :, mask] for model in models]
    )
    velocity = torch.stack(
        [model.kinematics.section_velocity_global_frame[:, :, mask] for model in models]
    )
    acceleration = torch.stack(
        [
            model.kinematics.section_acceleration_global_frame[:, :, mask]
            for model in models
        ]
    )
    jerk = torch.stack(
        [model.kinematics.section_jerk_global_frame[:, :, mask] for model in models]
    )
    loads = torch.stack([model.global_loads for model in models])
    load_derivative = torch.stack([model.global_load_derivative for model in models])
    thickness = torch.stack([model.thickness_strength for model in models])
    dipole = torch.stack([model.dipole_strength for model in models])
    sound_speed = torch.stack([model.a_inf for model in models])
    source_time = torch.stack([model.kinematics.source_times for model in models])
    samples_per_rotation = first.propeller.simulation.timesteps_per_revolution
    if any(
        model.propeller.simulation.timesteps_per_revolution != samples_per_rotation
        for model in models[1:]
    ):
        raise ValueError("Batched F1A models must use the same temporal grid.")
    source_duration = torch.as_tensor(
        [model.propeller.simulation.duration for model in models],
        dtype=first.dtype,
        device=first.device,
    )
    sample_count = first.n_source_times

    ospl_chunks: list[torch.Tensor] = []
    oaspl_chunks: list[torch.Tensor] = []
    for start in range(0, int(observer_values.shape[0]), chunk_size):
        observer_chunk = observer_values[start : start + chunk_size]
        x_obs = observer_chunk[None, :, None, None, None, :]
        y0 = position[:, None]
        y1 = velocity[:, None]
        y2 = acceleration[:, None]
        y3 = jerk[:, None]

        rv = x_obs - y0
        distance_inverse = torch.linalg.vector_norm(rv, dim=-1).reciprocal()
        rhat = rv * distance_inverse[..., None]
        rv1 = -y1
        r1 = torch.sum(rhat * rv1, dim=-1)
        rv2 = -y2
        r2 = (
            torch.sum(rv1 * rv1, dim=-1) + torch.sum(rv * rv2, dim=-1) - r1.square()
        ) * distance_inverse
        rv3 = -y3
        sound = sound_speed[:, None, None, None, None]
        mach_r = torch.sum((-rv1 / sound[..., None]) * rhat, dim=-1)
        inverse_sq = distance_inverse.square()
        rhat1 = rv1 * distance_inverse[..., None] - (r1 * inverse_sq)[..., None] * rv
        mach_r1 = (torch.sum(rv2 * rhat, dim=-1) + torch.sum(rv1 * rhat1, dim=-1)) / (
            -sound
        )
        rhat2 = (
            (2.0 * r1.square() * inverse_sq * distance_inverse)[..., None] * rv
            - (r2 * inverse_sq)[..., None] * rv
            - (2.0 * r1 * inverse_sq)[..., None] * rv1
            + distance_inverse[..., None] * rv2
        )
        mach_r2 = (
            torch.sum(rv3 * rhat, dim=-1)
            + 2.0 * torch.sum(rv2 * rhat1, dim=-1)
            + torch.sum(rv1 * rhat2, dim=-1)
        ) / (-sound)

        r01 = (1.0 - mach_r).reciprocal()
        r11 = distance_inverse * r01
        r10_dot = -inverse_sq * r1
        r01_dot = r01.square() * mach_r1
        r11_factor = -distance_inverse * r1 + r01 * mach_r1
        r11_dot = r11_factor * r11
        r11_dotdot = (
            -r10_dot * r1 - distance_inverse * r2 + r01_dot * mach_r1 + r01 * mach_r2
        ) * r11 + r11_factor * r11_dot
        c1a = r01.square() * r11_dotdot + r01 * r01_dot * r11_dot
        p_m = c1a * thickness[:, None, None, None, :]
        d1a = (r01 * r11)[..., None] * rhat
        e1a = (
            r01[..., None] * (r11_dot[..., None] * rhat + r11[..., None] * rhat1)
            + (sound * r11 * distance_inverse)[..., None] * rhat
        )
        p_d = (
            torch.sum(load_derivative[:, None] * d1a, dim=-1)
            + torch.sum(loads[:, None] * e1a, dim=-1)
        ) * dipole[:, None, None, None, :]

        source_pressure = torch.stack((p_m, p_d), dim=-1).permute(0, 2, 4, 3, 1, 5)
        source_position = position.permute(0, 1, 3, 2, 4)
        distance = torch.linalg.vector_norm(
            observer_chunk[None, None, None, None, :, :]
            - source_position[..., None, :],
            dim=-1,
        )
        reception = (
            source_time[:, :, None, None, None]
            + distance / sound_speed[:, None, None, None, None]
        )
        extended_reception = torch.cat(
            (
                reception,
                reception[:, :samples_per_rotation]
                + source_duration[:, None, None, None, None],
            ),
            dim=1,
        )
        extended_pressure = torch.cat(
            (source_pressure, source_pressure[:, :samples_per_rotation]),
            dim=1,
        )
        latest_start = torch.amax(reception[:, 0], dim=(1, 2))
        offsets = (
            torch.arange(sample_count, dtype=first.dtype, device=first.device)[None, :]
            * (source_duration / sample_count)[:, None]
        )
        output_times = latest_start[:, None, :] + offsets[:, :, None]
        interpolated = _batched_interpolate(
            output_times,
            extended_reception,
            extended_pressure,
        )
        observer_pressure = interpolated.permute(0, 4, 1, 3, 2, 5).sum(dim=(3, 4))
        pressure = observer_pressure[..., 0] + observer_pressure[..., 1]
        pressure -= pressure.mean(dim=2, keepdim=True)

        chunk_ospl = []
        chunk_oaspl = []
        for index, model in enumerate(models):
            frequencies, spectrum = time_domain_to_spl_spectrum(
                pressure[index],
                float(source_duration[index].item()) / sample_count,
                model.environment.p_ref,
                time_dim=1,
            )
            chunk_ospl.append(
                spl_spectrum_to_overall_level(spectrum, frequencies, frequency_dim=1)
            )
            chunk_oaspl.append(
                spl_spectrum_to_overall_level(
                    spectrum,
                    frequencies,
                    weighted=True,
                    frequency_dim=1,
                )
            )
        ospl_chunks.append(torch.stack(chunk_ospl))
        oaspl_chunks.append(torch.stack(chunk_oaspl))

    return torch.cat(ospl_chunks, dim=1), torch.cat(oaspl_chunks, dim=1)


def _vmap_component(function, *arguments: torch.Tensor) -> torch.Tensor:
    return torch.vmap(function)(*arguments)


def _batched_tip_vortex_noise(
    frequencies: torch.Tensor,
    radius: torch.Tensor,
    section_width: torch.Tensor,
    chord: torch.Tensor,
    alpha: torch.Tensor,
    mach: torch.Tensor,
    sound_speed: torch.Tensor,
    base_val_te: torch.Tensor,
) -> torch.Tensor:
    """Vectorize BPM tip-vortex spectra after its scalar Akima lookup."""
    area = torch.trapz(chord, radius, dim=1)
    mean_chord = area / (radius[:, -1] - radius[:, 0])
    correction = torch.stack(
        [tv.aspect_ratio_correction(value) for value in radius[:, -1] / mean_chord]
    )
    alpha_tip = correction * alpha[:, -1]
    length_tip = chord[:, -1] * 0.008 * alpha_tip
    mach_tip = mach[:, -1]
    width_tip = section_width[:, -1]
    mach_max = mach_tip * (1.0 + 0.036 * alpha_tip)
    strouhal = (
        frequencies[None, :] * length_tip[:, None] / (sound_speed * mach_max)[:, None]
    )
    log_strouhal = safe_log10(torch.abs(strouhal))[:, :, None, None, None, None]
    directivity = base_val_te[:, None, :, -1:, :, :] / torch.clamp(
        (mach_tip.pow(5) * width_tip)[:, None, None, None, None, None],
        min=torch.finfo(base_val_te.dtype).tiny,
    )
    mach_factor = (mach_tip.square() * mach_max.pow(3) * length_tip.square())[
        :, None, None, None, None, None
    ]
    spl_tip = (
        10.0 * safe_log10(mach_factor * directivity)
        - 30.5 * (log_strouhal + 0.3).square()
        + 126.0
    )
    output = base_val_te.new_zeros(
        (
            base_val_te.shape[0],
            frequencies.shape[0],
            *base_val_te.shape[1:],
        )
    )
    output[:, :, :, -1, :, :] = torch.pow(10.0, spl_tip.squeeze(3) / 10.0)
    return output


@torch.inference_mode()
def run_bpm_batch(
    models: Sequence[BPM],
    observers: np.ndarray | torch.Tensor,
    *,
    observer_batch_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return batched BPM ``(OSPL, OASPL)`` arrays with shape ``(N, O)``."""
    _require_compatible(models)
    first = models[0]
    observer_values = observer_tensor(observers, dtype=first.dtype, device=first.device)
    chunk_size = (
        int(observer_values.shape[0])
        if observer_batch_size is None
        else int(observer_batch_size)
    )
    if chunk_size <= 0:
        raise ValueError("observer_batch_size must be positive.")
    if any(
        not torch.equal(model._selected_sections, first._selected_sections)
        for model in models[1:]
    ):
        raise ValueError("Batched BPM models must select the same sections.")

    source_positions = []
    source_betas = []
    for model in models:
        position, beta = model._source_trajectory()
        source_positions.append(position)
        source_betas.append(beta)
    position = torch.stack(source_positions)
    beta = torch.stack(source_betas)
    source_time = torch.stack([model.source_times for model in models])
    sound_speed = torch.stack([model.a_inf for model in models])
    rotation_period = torch.as_tensor(
        [model.rotation_period for model in models],
        dtype=first.dtype,
        device=first.device,
    )
    section_values = {
        name: torch.stack([getattr(model, name) for model in models])
        for name in (
            "section_radius",
            "section_width",
            "section_chord",
            "angle_of_attack_deg",
            "relative_velocity",
            "reynolds_number",
            "mach_number",
            "upper_displacement_thickness",
            "lower_displacement_thickness",
            "boat_tail_angle_deg",
        )
    }
    blade_to_airfoil = torch.stack(
        [
            model.kinematics.blade_to_airfoil_rotation_matrix[model._selected_sections]
            for model in models
        ]
    )
    frequencies = first.frequencies
    # These trajectories and time offsets are shared by every observer chunk.
    extended_position = torch.cat((position, position), dim=1)
    extended_beta = torch.cat(
        (beta, beta + 2.0 * np.pi),
        dim=1,
    )
    offsets = (
        torch.arange(
            first.n_source_times,
            dtype=first.dtype,
            device=first.device,
        )[None, :]
        * (rotation_period / first.n_source_times)[:, None]
    )
    ospl_chunks: list[torch.Tensor] = []
    oaspl_chunks: list[torch.Tensor] = []

    for start in range(0, int(observer_values.shape[0]), chunk_size):
        observer_chunk = observer_values[start : start + chunk_size]
        distance = torch.linalg.vector_norm(
            observer_chunk[None, None, None, None, :, :] - position[..., None, :],
            dim=-1,
        )
        reception = (
            source_time[:, :, None, None, None]
            + distance / sound_speed[:, None, None, None, None]
        )
        extended_reception = torch.cat(
            (reception, reception + rotation_period[:, None, None, None, None]),
            dim=1,
        )
        latest_start = torch.amax(reception[:, 0], dim=(1, 2))
        output_times = latest_start[:, None, :] + offsets[:, :, None]
        observer_count = int(observer_chunk.shape[0])
        position_values = extended_position[..., None, :].expand(
            -1, -1, -1, -1, observer_count, -1
        )
        beta_values = extended_beta[..., None, :].expand(
            -1, -1, -1, -1, observer_count, -1
        )
        position_at_observer = _batched_interpolate(
            output_times, extended_reception, position_values
        )
        beta_at_observer = _batched_interpolate(
            output_times, extended_reception, beta_values
        )

        r_vec = observer_chunk[None, None, None, None, :, :] - position_at_observer
        r_mag = torch.linalg.vector_norm(r_vec, dim=-1)
        unit_r = r_vec / r_mag[..., None]
        global_to_blade = Kinematics.global_to_rotating_frame_rotation_matrix(
            beta_at_observer.squeeze(-1)
        )
        global_to_airfoil = torch.einsum(
            "nsij,ntsbojk->ntsboik", blade_to_airfoil, global_to_blade
        )
        unit_airfoil = torch.einsum("ntsboij,ntsboj->ntsboi", global_to_airfoil, unit_r)
        phi = torch.atan2(unit_airfoil[..., 2], unit_airfoil[..., 1])
        theta = torch.atan2(
            torch.sqrt(unit_airfoil[..., 1].square() + unit_airfoil[..., 2].square()),
            unit_airfoil[..., 0],
        )
        phi_abs = torch.abs(phi)
        phi_sign = torch.where(phi >= 0.0, 1.0, -1.0)
        phi_deg = torch.rad2deg(phi_abs)
        phi = torch.where(
            phi_abs < torch.deg2rad(phi.new_tensor(5.0)),
            phi_sign * torch.deg2rad(0.1 * phi_deg.square() + 2.5),
            torch.where(
                phi_abs > torch.deg2rad(phi.new_tensor(175.0)),
                phi_sign * torch.deg2rad(-0.1 * (phi_deg - 180.0).square() + 177.5),
                phi,
            ),
        )
        mach = section_values["mach_number"][:, None, :, None, None]
        dh = (2.0 * torch.sin(theta / 2.0).square() * torch.sin(phi).square()) / (
            (1.0 + mach * torch.cos(theta))
            * (1.0 + 0.2 * mach * torch.cos(theta)).square()
        )
        dl = (torch.sin(theta).square() * torch.sin(phi).square()) / (
            1.0 + mach * torch.cos(theta)
        ).pow(4)
        m5_dr = (
            section_values["mach_number"].pow(5) * section_values["section_width"]
        )[:, None, :, None, None]
        base_te = m5_dr * dh / r_mag.square()
        base_low = m5_dr * dl / r_mag.square()

        common = section_values
        components = (
            _vmap_component(
                tbl.compute_tbl_noise,
                frequencies.expand(len(models), -1),
                common["section_chord"],
                common["angle_of_attack_deg"],
                common["relative_velocity"],
                common["reynolds_number"],
                common["mach_number"],
                common["lower_displacement_thickness"],
                common["upper_displacement_thickness"],
                base_te,
                base_low,
            ),
            _vmap_component(
                lbl.compute_lbl_noise,
                frequencies.expand(len(models), -1),
                common["angle_of_attack_deg"],
                common["relative_velocity"],
                common["reynolds_number"],
                common["lower_displacement_thickness"],
                base_te,
            ),
            _vmap_component(
                teb.compute_teb_noise,
                frequencies.expand(len(models), -1),
                common["section_chord"],
                common["relative_velocity"],
                common["mach_number"],
                common["lower_displacement_thickness"],
                common["upper_displacement_thickness"],
                common["boat_tail_angle_deg"],
                base_te,
            ),
        )
        tv_components = _batched_tip_vortex_noise(
            frequencies,
            common["section_radius"],
            common["section_width"],
            common["section_chord"],
            common["angle_of_attack_deg"],
            common["mach_number"],
            sound_speed,
            base_te,
        )
        ti_components = _vmap_component(
            ti.compute_ti_noise,
            frequencies.expand(len(models), -1),
            common["section_chord"],
            common["angle_of_attack_deg"],
            common["relative_velocity"],
            common["mach_number"],
            torch.stack([model.rho for model in models]),
            sound_speed,
            base_te,
            base_low,
            torch.as_tensor(
                [model.turbulence_length_scale for model in models],
                dtype=first.dtype,
                device=first.device,
            ),
            torch.as_tensor(
                [model.turbulence_intensity for model in models],
                dtype=first.dtype,
                device=first.device,
            ),
        )
        total_source_power = sum(components) + tv_components + ti_components
        band_power = total_source_power.sum(dim=(3, 4)).mean(dim=2).permute(0, 2, 1)
        spectrum = power_ratio_to_spl(band_power)
        ospl_chunks.append(
            spl_spectrum_to_overall_level(spectrum, frequencies, frequency_dim=2)
        )
        weighted = spectrum + a_weighting_db(frequencies)[None, None, :]
        oaspl_chunks.append(
            power_ratio_to_spl(torch.pow(10.0, weighted / 10.0).sum(dim=2))
        )

    return torch.cat(ospl_chunks, dim=1), torch.cat(oaspl_chunks, dim=1)


__all__ = ["run_bpm_batch", "run_f1a_batch"]
