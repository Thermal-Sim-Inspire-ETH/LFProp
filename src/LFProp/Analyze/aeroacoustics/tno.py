"""Parchen/Moriarty TNO turbulent-boundary-layer trailing-edge noise."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

from ..acoustic_metrics import a_weighting_db, power_ratio_to_spl
from ._common import ArrayLike, observer_tensor
from ._retarded_geometry import RetardedGeometryResult
from ._tno import (
    boundary_layer_thickness,
    kinematic_shape_factor,
    tno_blade_surface_spectrum,
)
from .roger_moreau import _GAUSS_LEGENDRE_ORDER, RogerMoreau

if TYPE_CHECKING:
    from ...propeller import Propeller
    from ..aerodynamics import BEMT
    from ..kinematics import Kinematics


_TNO_FREQUENCY_CHUNK_SIZE = 8
_DIRECTIVITY_CONVECTIVE_MACH_RATIO = 0.8


@dataclass(frozen=True, slots=True)
class _TNOBatchOutput:
    source_reception_times: torch.Tensor
    observer_times: torch.Tensor
    observer_rotations: int
    observer_duration: float
    n_observer_times: int
    sample_spacing: float
    source_rotation_repetitions: int
    observer_surface_spectrum_native: torch.Tensor
    band_surface_pressure_squared_pa2: torch.Tensor
    band_surface_a_weighted_pressure_squared_pa2: torch.Tensor
    directivity_factor: torch.Tensor | None
    source_observer_distance_m: torch.Tensor | None
    source_observer_polar_angle_rad: torch.Tensor | None
    source_surface_spectrum_native: torch.Tensor | None


class TNO(RogerMoreau):
    """TNO turbulent-boundary-layer trailing-edge broadband-noise model.

    The wall-pressure source follows the Parchen model as implemented by
    Moriarty, Guidati, and Migliore. It reconstructs the mean and turbulent
    boundary-layer profiles from NeuralFoil's trailing-edge integral state and
    evaluates the nested wall-normal/wavenumber integrals on Torch tensors.
    Rotating-strip propagation uses the same retarded observer-time geometry as
    the other LFProp broadband solvers.

    TNO predicts attached turbulent-boundary-layer trailing-edge noise only.
    BPM remains the appropriate model when laminar-vortex, bluntness, tip,
    separated-flow, or turbulent-ingestion components are also required.

    Args:
        propeller: Propeller containing geometry and simulation settings.
        bemt: Converged BEMT analysis with NeuralFoil boundary-layer data.
        kinematics: Optional matching rotating-section kinematics.
        rpm: Operating speed used to select a multi-point BEMT solution.
        v_inf: Freestream velocity paired with ``rpm``.
        convection_speed_ratio: Eddy convection speed divided by the local
            reconstructed mean speed. The reference TNO implementation uses
            ``0.7``.
        suction_turbulence_coefficient: TNO vertical-velocity coefficient on
            the suction face. The reference value is ``0.45``.
        pressure_turbulence_coefficient: Corresponding pressure-face value.
            The reference value is ``0.30``.
        min_analysis_confidence: Lowest accepted NeuralFoil confidence.
        min_skin_friction_coefficient: Lowest accepted positive skin friction.
        max_shape_factor: Largest accepted attached-flow shape factor.
        quadrature_order: Order of both nested TNO quadratures.

    Attributes:
        boundary_layer_thickness: Estimated ``delta_99`` for upper/lower faces,
            shape ``(S, 2)``.
        stationary_surface_spectrum_native: Section/face source spectrum,
            shape ``(F, S, 2)``.
        pressure_psd_pa2_hz: One-sided observer pressure PSD, shape ``(O, F)``.
        component_spl: Integrated upper/lower face levels for each band.
        spl: Total band levels, shape ``(O, K)``.
    """

    _model_name = "TNO"
    surface_names = ("upper", "lower")

    def __init__(
        self,
        propeller: Propeller,
        bemt: BEMT,
        *,
        kinematics: Kinematics | None = None,
        rpm: float | None = None,
        v_inf: float | None = None,
        convection_speed_ratio: float = 0.7,
        suction_turbulence_coefficient: float = 0.45,
        pressure_turbulence_coefficient: float = 0.30,
        min_analysis_confidence: float = 0.8,
        min_skin_friction_coefficient: float = 1.0e-4,
        max_shape_factor: float = 2.6,
        quadrature_order: int = 32,
    ) -> None:
        super().__init__(
            propeller,
            bemt,
            kinematics=kinematics,
            rpm=rpm,
            v_inf=v_inf,
            convection_speed_ratio=convection_speed_ratio,
            min_analysis_confidence=min_analysis_confidence,
            min_skin_friction_coefficient=min_skin_friction_coefficient,
            max_shape_factor=max_shape_factor,
        )
        self.suction_turbulence_coefficient = self._positive_scalar(
            suction_turbulence_coefficient,
            "suction_turbulence_coefficient",
        )
        self.pressure_turbulence_coefficient = self._positive_scalar(
            pressure_turbulence_coefficient,
            "pressure_turbulence_coefficient",
        )
        self.quadrature_order = int(quadrature_order)
        if self.quadrature_order < 2:
            raise ValueError("quadrature_order must be at least two.")

        edge_mach = self.chordwise_velocity / float(self.environment.a_inf)
        h_k = kinematic_shape_factor(self.shape_factor, edge_mach)
        tno_valid = self.surface_valid_mask & torch.isfinite(h_k) & (h_k > 1.0)
        newly_invalid = self.surface_valid_mask & ~tno_valid
        if bool(newly_invalid.any()):
            warnings.warn(
                "TNO excluded "
                f"{int(newly_invalid.sum().item())} blade faces whose "
                "compressibility-corrected shape factor is not greater than one.",
                RuntimeWarning,
                stacklevel=2,
            )
        if not bool(tno_valid.any()):
            raise ValueError(
                "TNO requires at least one attached turbulent blade face with "
                "a compressibility-corrected shape factor greater than one."
            )
        self.surface_valid_mask = tno_valid.contiguous()

        safe_momentum = torch.where(
            tno_valid,
            self.momentum_thickness,
            torch.ones_like(self.momentum_thickness),
        )
        safe_displacement = torch.where(
            tno_valid,
            self.displacement_thickness,
            2.0 * torch.ones_like(self.displacement_thickness),
        )
        safe_shape = torch.where(
            tno_valid,
            self.shape_factor,
            2.0 * torch.ones_like(self.shape_factor),
        )
        safe_edge_mach = torch.where(
            tno_valid,
            edge_mach,
            torch.zeros_like(edge_mach),
        )
        model_thickness = boundary_layer_thickness(
            safe_momentum,
            safe_displacement,
            safe_shape,
            safe_edge_mach,
        )
        self.boundary_layer_thickness = torch.where(
            tno_valid,
            model_thickness,
            torch.full_like(model_thickness, torch.nan),
        )
        self.kinematic_shape_factor = torch.where(
            tno_valid,
            h_k,
            torch.full_like(h_k, torch.nan),
        )
        self._tno_boundary_layer_thickness = torch.where(
            tno_valid,
            model_thickness,
            torch.ones_like(model_thickness),
        )
        self._tno_edge_velocity_ratio = torch.where(
            tno_valid,
            self.edge_velocity_ratio,
            torch.ones_like(self.edge_velocity_ratio),
        )
        self._tno_skin_friction_coefficient = torch.where(
            tno_valid,
            self.skin_friction_coefficient,
            torch.full_like(self.skin_friction_coefficient, 0.005),
        )

        solution = bemt.solution_for(self.rpm, self.v_inf)
        angle_of_attack = torch.as_tensor(
            np.asarray(solution["angle_of_attack_deg"], dtype=float)[self.section_mask],
            dtype=self.dtype,
            device=self.device,
        )
        self.angle_of_attack_deg = angle_of_attack
        upper_is_suction = angle_of_attack >= 0.0
        suction = angle_of_attack.new_tensor(self.suction_turbulence_coefficient)
        pressure = angle_of_attack.new_tensor(self.pressure_turbulence_coefficient)
        self.turbulence_coefficient = torch.stack(
            (
                torch.where(upper_is_suction, suction, pressure),
                torch.where(upper_is_suction, pressure, suction),
            ),
            dim=-1,
        )

        self.stationary_surface_spectrum_native: torch.Tensor | None = None
        self.observer_surface_spectrum_native: torch.Tensor | None = None
        self.band_surface_pressure_squared_pa2: torch.Tensor | None = None
        self.band_surface_a_weighted_pressure_squared_pa2: torch.Tensor | None = None
        self.component_power_ratio: dict[str, torch.Tensor] = {}
        self.component_spl: dict[str, torch.Tensor] = {}
        self.directivity_factor: torch.Tensor | None = None
        self.source_surface_spectrum_native: torch.Tensor | None = None

    @torch.inference_mode()
    def run(
        self,
        observers: ArrayLike,
        observer_duration: float | None = None,
        n_observer_times: int | None = None,
        *,
        psd_frequencies_hz: ArrayLike | None = None,
        frequency_bands_hz: ArrayLike | None = None,
        observer_batch_size: int | None = None,
        retain_source_terms: bool = False,
    ) -> None:
        """Compute TNO raw PSDs and integrated configurable-band levels."""
        observer_values = observer_tensor(
            observers,
            dtype=self.dtype,
            device=self.device,
        )
        if observer_values.shape[0] == 0:
            raise ValueError("observers must contain at least one position.")
        if not bool(torch.all(torch.isfinite(observer_values)).item()):
            raise ValueError("observers must contain only finite values.")

        self._reset_run_results()
        bands = self._normalize_frequency_bands(frequency_bands_hz)
        band_centers = torch.sqrt(bands[:, 0] * bands[:, 1])
        raw_frequencies = self._normalize_psd_frequencies(
            psd_frequencies_hz,
            default=band_centers,
        )
        self.psd_frequencies_hz = raw_frequencies
        self.psd_angular_frequencies_rad_s = 2.0 * torch.pi * raw_frequencies
        self.frequency_bands_hz = bands
        self.band_center_frequencies_hz = band_centers
        self.bandwidths_hz = bands[:, 1] - bands[:, 0]
        self.frequencies = band_centers

        stationary_raw = self._surface_spectrum(self.psd_angular_frequencies_rad_s)
        self.stationary_surface_spectrum_native = stationary_raw
        quadrature_frequencies, quadrature_weights = self._band_quadrature(bands)
        stationary_quadrature = self._surface_spectrum(
            2.0 * torch.pi * quadrature_frequencies.reshape(-1)
        )

        outputs: list[_TNOBatchOutput] = []
        for _, geometry in self._geometry.iter_evaluate(
            observer_values,
            observer_duration=observer_duration,
            n_observer_times=n_observer_times,
            observer_batch_size=observer_batch_size,
        ):
            raw_observer, raw_source, directivity = self._propagate_surface_spectrum(
                stationary_raw,
                geometry,
                retain_source_terms=retain_source_terms,
            )
            quadrature_observer, _, _ = self._propagate_surface_spectrum(
                stationary_quadrature,
                geometry,
                retain_source_terms=False,
            )
            observer_count = int(geometry.observers.shape[0])
            band_surface_spectrum = quadrature_observer.reshape(
                observer_count,
                bands.shape[0],
                _GAUSS_LEGENDRE_ORDER,
                2,
            )
            band_surface_power = 2.0 * torch.sum(
                band_surface_spectrum * quadrature_weights[None, :, :, None],
                dim=2,
            )
            a_weight_power = torch.pow(
                quadrature_frequencies.new_tensor(10.0),
                a_weighting_db(quadrature_frequencies) / 10.0,
            )
            band_surface_a_power = 2.0 * torch.sum(
                band_surface_spectrum
                * quadrature_weights[None, :, :, None]
                * a_weight_power[None, :, :, None],
                dim=2,
            )
            unit_r = geometry.unit_r_global
            polar_angle = torch.atan2(
                torch.sqrt(unit_r[..., 1].square() + unit_r[..., 2].square()),
                unit_r[..., 0],
            )
            outputs.append(
                _TNOBatchOutput(
                    source_reception_times=geometry.source_reception_times,
                    observer_times=geometry.observer_times.T.contiguous(),
                    observer_rotations=geometry.observer_rotations,
                    observer_duration=geometry.observer_duration,
                    n_observer_times=geometry.n_observer_times,
                    sample_spacing=geometry.sample_spacing,
                    source_rotation_repetitions=(geometry.source_rotation_repetitions),
                    observer_surface_spectrum_native=raw_observer,
                    band_surface_pressure_squared_pa2=band_surface_power,
                    band_surface_a_weighted_pressure_squared_pa2=(band_surface_a_power),
                    directivity_factor=(directivity if retain_source_terms else None),
                    source_observer_distance_m=(
                        geometry.distance_m if retain_source_terms else None
                    ),
                    source_observer_polar_angle_rad=(
                        polar_angle if retain_source_terms else None
                    ),
                    source_surface_spectrum_native=raw_source,
                )
            )

        self._merge_tno_batch_outputs(
            observer_values,
            outputs,
            retain_source_terms=retain_source_terms,
        )
        if self.observer_surface_spectrum_native is None:
            raise RuntimeError("TNO produced no observer spectra.")

        self.s_bb_native = self.observer_surface_spectrum_native.sum(dim=-1)
        self.pressure_psd_pa2_hz = 4.0 * torch.pi * self.s_bb_native
        reference_pressure_squared = float(self.environment.p_ref) ** 2
        self.psd_level_db_hz = power_ratio_to_spl(
            self.pressure_psd_pa2_hz / reference_pressure_squared
        )
        self.band_pressure_squared_pa2 = self.band_surface_pressure_squared_pa2.sum(
            dim=-1
        )
        self.band_a_weighted_pressure_squared_pa2 = (
            self.band_surface_a_weighted_pressure_squared_pa2.sum(dim=-1)
        )
        self.component_power_ratio = {
            name: self.band_surface_pressure_squared_pa2[..., index]
            / reference_pressure_squared
            for index, name in enumerate(self.surface_names)
        }
        self.component_spl = {
            name: power_ratio_to_spl(power)
            for name, power in self.component_power_ratio.items()
        }
        self.spl = power_ratio_to_spl(
            self.band_pressure_squared_pa2 / reference_pressure_squared
        )
        self.spl_a = power_ratio_to_spl(
            self.band_a_weighted_pressure_squared_pa2 / reference_pressure_squared
        )
        self.ospl = power_ratio_to_spl(
            self.band_pressure_squared_pa2.sum(dim=-1) / reference_pressure_squared
        )
        self.oaspl = power_ratio_to_spl(
            self.band_a_weighted_pressure_squared_pa2.sum(dim=-1)
            / reference_pressure_squared
        )
        self.source_s_bb_native = (
            self.source_surface_spectrum_native.sum(dim=-1)
            if self.source_surface_spectrum_native is not None
            else None
        )

    def _surface_spectrum(self, omega: torch.Tensor) -> torch.Tensor:
        chunks: list[torch.Tensor] = []
        for start in range(0, int(omega.numel()), _TNO_FREQUENCY_CHUNK_SIZE):
            stop = min(start + _TNO_FREQUENCY_CHUNK_SIZE, int(omega.numel()))
            chunk = tno_blade_surface_spectrum(
                omega[start:stop],
                self.relative_velocity,
                self._tno_edge_velocity_ratio,
                self._tno_skin_friction_coefficient,
                self._tno_boundary_layer_thickness,
                self.turbulence_coefficient,
                density=float(self.environment.rho),
                kinematic_viscosity=(
                    float(self.environment.mu) / float(self.environment.rho)
                ),
                sound_speed=float(self.environment.a_inf),
                convection_speed_ratio=self.convection_speed_ratio,
                quadrature_order=self.quadrature_order,
            )
            chunks.append(
                torch.where(
                    self.surface_valid_mask[None, :, :],
                    chunk,
                    torch.zeros_like(chunk),
                )
            )
        return torch.cat(chunks, dim=0)

    def _propagate_surface_spectrum(
        self,
        stationary_spectrum: torch.Tensor,
        geometry: RetardedGeometryResult,
        *,
        retain_source_terms: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        directivity = self._high_frequency_directivity(geometry)
        propagation = (
            self.section_width[None, :, None, None]
            * directivity
            / (4.0 * torch.pi * geometry.distance_m.square())
        )
        source_surface_spectrum = (
            stationary_spectrum[:, None, :, None, None, :]
            * propagation[None, :, :, :, :, None]
        )
        # Geometry is sampled uniformly in reception time, so no additional
        # source-phase Jacobian is required for the observer-time mean.
        observer_surface_spectrum = (
            source_surface_spectrum.mean(dim=1)
            .sum(dim=(1, 2))
            .permute(1, 0, 2)
            .contiguous()
        )
        return (
            observer_surface_spectrum,
            source_surface_spectrum.contiguous() if retain_source_terms else None,
            directivity.contiguous(),
        )

    def _high_frequency_directivity(
        self,
        geometry: RetardedGeometryResult,
    ) -> torch.Tensor:
        unit_r = geometry.unit_r_airfoil
        cosine_theta = unit_r[..., 0]
        transverse_squared = unit_r[..., 1].square() + unit_r[..., 2].square()
        sine_phi_squared = torch.where(
            transverse_squared > 0.0,
            unit_r[..., 2].square() / transverse_squared,
            torch.zeros_like(transverse_squared),
        )
        mach = (self.relative_velocity / float(self.environment.a_inf))[
            None, :, None, None
        ]
        denominator = (1.0 + mach * cosine_theta) * (
            1.0 + (1.0 - _DIRECTIVITY_CONVECTIVE_MACH_RATIO) * mach * cosine_theta
        ).square()
        return (1.0 - cosine_theta) * sine_phi_squared / denominator

    def _merge_tno_batch_outputs(
        self,
        observers: torch.Tensor,
        outputs: list[_TNOBatchOutput],
        *,
        retain_source_terms: bool,
    ) -> None:
        if not outputs:
            raise RuntimeError("No observer batches were evaluated.")
        first = outputs[0]
        self.observers = observers
        self.source_reception_times = torch.cat(
            [item.source_reception_times for item in outputs],
            dim=3,
        )
        self.observer_times = torch.cat(
            [item.observer_times for item in outputs],
            dim=0,
        )
        self.observer_rotations = first.observer_rotations
        self.observer_duration = first.observer_duration
        self.n_observer_times = first.n_observer_times
        self.sample_spacing = first.sample_spacing
        self.source_rotation_repetitions = first.source_rotation_repetitions
        self.observer_surface_spectrum_native = torch.cat(
            [item.observer_surface_spectrum_native for item in outputs],
            dim=0,
        )
        self.band_surface_pressure_squared_pa2 = torch.cat(
            [item.band_surface_pressure_squared_pa2 for item in outputs],
            dim=0,
        )
        self.band_surface_a_weighted_pressure_squared_pa2 = torch.cat(
            [item.band_surface_a_weighted_pressure_squared_pa2 for item in outputs],
            dim=0,
        )
        if retain_source_terms:
            self.directivity_factor = torch.cat(
                [
                    self._required(item.directivity_factor, "directivity_factor")
                    for item in outputs
                ],
                dim=3,
            )
            self.source_observer_distance_m = torch.cat(
                [
                    self._required(
                        item.source_observer_distance_m,
                        "source_observer_distance_m",
                    )
                    for item in outputs
                ],
                dim=3,
            )
            self.source_observer_polar_angle_rad = torch.cat(
                [
                    self._required(
                        item.source_observer_polar_angle_rad,
                        "source_observer_polar_angle_rad",
                    )
                    for item in outputs
                ],
                dim=3,
            )
            self.source_surface_spectrum_native = torch.cat(
                [
                    self._required(
                        item.source_surface_spectrum_native,
                        "source_surface_spectrum_native",
                    )
                    for item in outputs
                ],
                dim=4,
            )
        else:
            self.directivity_factor = None
            self.source_observer_distance_m = None
            self.source_observer_polar_angle_rad = None
            self.source_surface_spectrum_native = None

    def _reset_run_results(self) -> None:
        super()._reset_run_results()
        self.stationary_surface_spectrum_native = None
        self.observer_surface_spectrum_native = None
        self.band_surface_pressure_squared_pa2 = None
        self.band_surface_a_weighted_pressure_squared_pa2 = None
        self.component_power_ratio = {}
        self.component_spl = {}
        self.directivity_factor = None
        self.source_surface_spectrum_native = None


__all__ = ["TNO"]
