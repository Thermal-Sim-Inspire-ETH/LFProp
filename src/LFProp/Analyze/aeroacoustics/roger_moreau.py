"""Roger--Moreau turbulent-boundary-layer trailing-edge noise model."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import torch

from ..acoustic_metrics import a_weighting_db, power_ratio_to_spl
from ..kinematics import Kinematics
from ._common import ArrayLike, observer_tensor
from ._retarded_geometry import RetardedGeometryResult, RetardedRotorGeometry
from ._roger_moreau import (
    chase_howe_wall_pressure_psd,
    corrected_strip_pressure_psd,
    roger_moreau_l_te,
    spanwise_pressure_spectrum,
)

if TYPE_CHECKING:
    import pandas as pd

    from ...propeller import Propeller
    from ..aerodynamics import BEMT


_SURFACE_NAMES = ("upper", "lower")
_TRANSITION_LIMIT_X_OVER_C = 0.859375
_DEFAULT_FREQUENCY_CHUNK_SIZE = 8
_GAUSS_LEGENDRE_ORDER = 8


class _SpectrumEvaluation(NamedTuple):
    """Internal observer spectrum and optional uncombined source terms."""

    s_bb_native: torch.Tensor
    source_s_qq_native: torch.Tensor | None
    l_te: torch.Tensor | None
    source_s_bb_native: torch.Tensor | None


@dataclass(frozen=True, slots=True)
class _BatchOutput:
    """Completed acoustic outputs for one observer batch."""

    observers: torch.Tensor
    source_reception_times: torch.Tensor
    observer_times: torch.Tensor
    observer_rotations: int
    observer_duration: float
    n_observer_times: int
    sample_spacing: float
    source_rotation_repetitions: int
    s_bb_native: torch.Tensor
    band_pressure_squared_pa2: torch.Tensor
    band_a_weighted_pressure_squared_pa2: torch.Tensor
    doppler_factor: torch.Tensor | None
    source_observer_distance_m: torch.Tensor | None
    source_observer_polar_angle_rad: torch.Tensor | None
    source_s_qq_native: torch.Tensor | None
    l_te: torch.Tensor | None
    source_s_bb_native: torch.Tensor | None


class RogerMoreau:
    """Corrected Roger--Moreau trailing-edge broadband-noise model.

    The model consumes a converged BEMT operating point and its NeuralFoil
    trailing-edge boundary-layer state. Spectra from blade faces, radial
    strips, and blades are combined incoherently after rotating-source
    retarded-time interpolation.

    Args:
        propeller: Propeller containing geometry and simulation settings.
        bemt: BEMT analysis supplying aerodynamic and boundary-layer data.
        kinematics: Optional matching rotating-section kinematics.
        rpm: Operating speed used to select a multi-point BEMT solution.
        v_inf: Freestream velocity paired with ``rpm``.
        convection_speed_ratio: Ratio ``U_c / U_x``. The paper uses ``0.8``.
        spanwise_correlation_factor: Correlation coefficient in
            ``l_r = coefficient * U_c / omega``. The paper uses ``1.6``.
        min_analysis_confidence: Lowest accepted NeuralFoil confidence.
        min_skin_friction_coefficient: Lowest resolved positive skin-friction
            coefficient accepted by the attached-TBL model.
        max_shape_factor: Largest accepted trailing-edge shape factor.

    Attributes:
        stationary_s_qq_native: Stationary surface cross-spectrum with shape
            ``(F, S, 2)`` in ``Pa^2 m s/rad``.
        s_bb_native: Corrected observer angular-frequency spectrum with shape
            ``(O, F)`` in ``Pa^2 s/rad``.
        pressure_psd_pa2_hz: Physical one-sided observer PSD with shape
            ``(O, F)`` in ``Pa^2/Hz``.
        spl: Integrated levels for the configured bands, shape ``(O, K)``.
        ospl: Overall level obtained by summing the configured bands,
            shape ``(O,)``.
    """

    _model_name = "RogerMoreau"
    surface_names = _SURFACE_NAMES

    def __init__(
        self,
        propeller: Propeller,
        bemt: BEMT,
        *,
        kinematics: Kinematics | None = None,
        rpm: float | None = None,
        v_inf: float | None = None,
        convection_speed_ratio: float = 0.8,
        spanwise_correlation_factor: float = 1.6,
        min_analysis_confidence: float = 0.8,
        min_skin_friction_coefficient: float = 1.0e-4,
        max_shape_factor: float = 2.6,
    ) -> None:
        if bemt.propeller is not propeller:
            raise ValueError("bemt must belong to the supplied propeller.")

        self.propeller = propeller
        self.environment = propeller.environment
        self.bemt = bemt
        self.device = torch.device(propeller.device)
        self.dtype = propeller.dtype
        self.rpm, self.v_inf = bemt.resolve_operating_point(rpm, v_inf)

        self.convection_speed_ratio = self._positive_scalar(
            convection_speed_ratio,
            "convection_speed_ratio",
        )
        self.spanwise_correlation_factor = self._positive_scalar(
            spanwise_correlation_factor,
            "spanwise_correlation_factor",
        )
        self.min_analysis_confidence = self._bounded_scalar(
            min_analysis_confidence,
            "min_analysis_confidence",
            lower=0.0,
            upper=1.0,
        )
        self.min_skin_friction_coefficient = self._positive_scalar(
            min_skin_friction_coefficient,
            "min_skin_friction_coefficient",
        )
        self.max_shape_factor = self._positive_scalar(
            max_shape_factor,
            "max_shape_factor",
        )
        if self.max_shape_factor <= 1.0:
            raise ValueError("max_shape_factor must be greater than 1.")

        if kinematics is not None:
            if not self._kinematics_matches(kinematics):
                raise ValueError(
                    "The supplied Kinematics object must match the propeller, "
                    "RPM, and section geometry."
                )
            self.kinematics = kinematics
        elif self._kinematics_matches(propeller.kinematics):
            self.kinematics = propeller.kinematics
        else:
            self.kinematics = Kinematics(propeller, rpm=self.rpm)
        propeller.kinematics = self.kinematics

        solution = bemt.solution_for(self.rpm, self.v_inf)
        self._initialize_boundary_layer_state(solution)
        self._geometry = RetardedRotorGeometry(
            propeller,
            self.kinematics,
            selected_sections=torch.as_tensor(
                self.section_mask,
                dtype=torch.bool,
                device=self.device,
            ),
            chord_fraction=1.0,
        )

        self.psd_frequencies_hz: torch.Tensor | None = None
        self.psd_angular_frequencies_rad_s: torch.Tensor | None = None
        self.frequency_bands_hz: torch.Tensor | None = None
        self.band_center_frequencies_hz: torch.Tensor | None = None
        self.bandwidths_hz: torch.Tensor | None = None
        self.frequencies: torch.Tensor | None = None
        self.stationary_s_qq_native: torch.Tensor | None = None
        self.observers: torch.Tensor | None = None
        self.source_reception_times: torch.Tensor | None = None
        self.observer_times: torch.Tensor | None = None
        self.observer_rotations: int | None = None
        self.observer_duration: float | None = None
        self.n_observer_times: int | None = None
        self.sample_spacing: float | None = None
        self.source_rotation_repetitions: int | None = None
        self.s_bb_native: torch.Tensor | None = None
        self.pressure_psd_pa2_hz: torch.Tensor | None = None
        self.psd_level_db_hz: torch.Tensor | None = None
        self.band_pressure_squared_pa2: torch.Tensor | None = None
        self.band_a_weighted_pressure_squared_pa2: torch.Tensor | None = None
        self.spl: torch.Tensor | None = None
        self.spl_a: torch.Tensor | None = None
        self.ospl: torch.Tensor | None = None
        self.oaspl: torch.Tensor | None = None
        self.doppler_factor: torch.Tensor | None = None
        self.source_observer_distance_m: torch.Tensor | None = None
        self.source_observer_polar_angle_rad: torch.Tensor | None = None
        self.source_s_qq_native: torch.Tensor | None = None
        self.l_te: torch.Tensor | None = None
        self.source_s_bb_native: torch.Tensor | None = None

    @staticmethod
    def _positive_scalar(value: float, name: str) -> float:
        result = float(value)
        if not np.isfinite(result) or result <= 0.0:
            raise ValueError(f"{name} must be finite and greater than zero.")
        return result

    @staticmethod
    def _bounded_scalar(
        value: float,
        name: str,
        *,
        lower: float,
        upper: float,
    ) -> float:
        result = float(value)
        if not np.isfinite(result) or not lower <= result <= upper:
            raise ValueError(f"{name} must be between {lower} and {upper}.")
        return result

    def _kinematics_matches(self, kinematics: Kinematics | None) -> bool:
        if kinematics is None or kinematics.propeller is not self.propeller:
            return False
        if not np.isclose(float(kinematics.rpm), float(self.rpm)):
            return False
        if int(kinematics.n_sections) != int(self.propeller.n_sections):
            return False

        comparisons = (
            (kinematics.section_radius, self.propeller.section_radius),
            (kinematics.section_chord, self.propeller.section_chord),
            (kinematics.section_twist_rad, self.propeller.section_twist_rad),
            (kinematics.section_sweep, self.propeller.section_sweep),
            (kinematics.section_rake, self.propeller.section_rake),
        )
        return all(
            torch.allclose(
                actual.to(dtype=self.dtype, device=self.device),
                expected,
            )
            for actual, expected in comparisons
        )

    def _initialize_boundary_layer_state(self, solution: pd.DataFrame) -> None:
        """Select usable strips and materialize their surface data."""
        geometry = self.propeller.section_geometry_np
        relative_velocity = np.asarray(solution["relative_velocity"], dtype=float)
        chord = np.asarray(geometry["chord"], dtype=float)
        width = np.asarray(geometry["dr"], dtype=float)
        base_mask = (
            np.asarray(self.propeller.aerodynamic_section_mask, dtype=bool)
            & np.isfinite(relative_velocity)
            & (relative_velocity > 0.0)
            & np.isfinite(chord)
            & (chord > 0.0)
            & np.isfinite(width)
            & (width > 0.0)
        )

        momentum = self._solution_surface_array(
            solution,
            "momentum_thickness",
        )
        displacement = self._solution_surface_array(
            solution,
            "displacement_thickness",
        )
        shape_factor = self._solution_surface_array(solution, "shape_factor")
        edge_ratio = self._solution_surface_array(
            solution,
            "edge_velocity_ratio",
        )
        skin_friction = self._solution_surface_array(
            solution,
            "skin_friction_coefficient",
        )
        transition = self._solution_surface_array(
            solution,
            "transition_x_over_c",
        )
        confidence = np.asarray(
            solution["neuralfoil_analysis_confidence"],
            dtype=float,
        )[:, None]

        chordwise_velocity = relative_velocity[:, None] * edge_ratio
        chordwise_mach = chordwise_velocity / float(self.environment.a_inf)
        criteria = {
            "finite state": (
                np.isfinite(momentum)
                & np.isfinite(displacement)
                & np.isfinite(shape_factor)
                & np.isfinite(edge_ratio)
                & np.isfinite(skin_friction)
                & np.isfinite(transition)
                & np.isfinite(confidence)
            ),
            "confidence": confidence >= self.min_analysis_confidence,
            "turbulent fit window": (transition <= _TRANSITION_LIMIT_X_OVER_C),
            "attached shape factor": (
                (shape_factor > 1.0) & (shape_factor <= self.max_shape_factor)
            ),
            "positive thickness": ((momentum > 0.0) & (displacement > 0.0)),
            "positive edge speed": edge_ratio > 0.0,
            "resolved skin friction": (
                skin_friction > self.min_skin_friction_coefficient
            ),
            "subsonic edge flow": ((chordwise_mach > 0.0) & (chordwise_mach < 1.0)),
        }
        surface_valid = np.broadcast_to(base_mask[:, None], momentum.shape).copy()
        for criterion in criteria.values():
            surface_valid &= np.broadcast_to(criterion, momentum.shape)

        candidate = np.broadcast_to(base_mask[:, None], momentum.shape)
        invalid_count = int(np.count_nonzero(candidate & ~surface_valid))
        if invalid_count:
            reason_counts = {
                name: int(
                    np.count_nonzero(
                        candidate & ~np.broadcast_to(criterion, momentum.shape)
                    )
                )
                for name, criterion in criteria.items()
            }
            reasons = ", ".join(
                f"{name}={count}" for name, count in reason_counts.items() if count
            )
            warnings.warn(
                f"{self._model_name} excluded {invalid_count} invalid blade faces "
                f"({reasons}).",
                RuntimeWarning,
                stacklevel=2,
            )

        if not np.any(surface_valid):
            raise ValueError(
                f"{self._model_name} requires at least one attached, turbulent "
                "trailing-edge boundary-layer face. Configure NeuralFoil "
                "transition/trip settings in BEMT when appropriate."
            )

        # Keep every otherwise usable BEMT strip so the face-validity and
        # wall-shear diagnostics remain aligned with the aerodynamic solution.
        # Strips with two rejected faces are retained as exact zero-power
        # sources instead of disappearing from the source tensor.
        self.section_mask = base_mask
        self.section_indices = np.flatnonzero(self.section_mask)
        self.n_sections = int(self.section_indices.size)

        selected = self.section_mask
        self.surface_valid_mask = torch.as_tensor(
            surface_valid[selected],
            dtype=torch.bool,
            device=self.device,
        ).contiguous()
        self.section_radius = self._tensor(np.asarray(geometry["r"])[selected])
        self.section_width = self._tensor(width[selected])
        self.section_chord = self._tensor(chord[selected])
        self.relative_velocity = self._tensor(relative_velocity[selected])
        self.momentum_thickness = self._tensor(momentum[selected])
        self.displacement_thickness = self._tensor(displacement[selected])
        self.shape_factor = self._tensor(shape_factor[selected])
        self.edge_velocity_ratio = self._tensor(edge_ratio[selected])
        self.skin_friction_coefficient = self._tensor(skin_friction[selected])
        self.transition_x_over_c = self._tensor(transition[selected])
        self.neuralfoil_analysis_confidence = self._tensor(
            np.asarray(confidence[selected, 0]),
        )

        self.chordwise_velocity = (
            self.relative_velocity[:, None] * self.edge_velocity_ratio
        )
        self.convection_velocity = self.convection_speed_ratio * self.chordwise_velocity
        self.wall_shear_stress_pa = (
            0.5
            * float(self.environment.rho)
            * self.chordwise_velocity.square()
            * self.skin_friction_coefficient
        )
        valid = self.surface_valid_mask
        self._model_displacement_thickness = torch.where(
            valid,
            self.displacement_thickness,
            torch.ones_like(self.displacement_thickness),
        )
        self._model_chordwise_velocity = torch.where(
            valid,
            self.chordwise_velocity,
            torch.ones_like(self.chordwise_velocity),
        )
        self._model_convection_velocity = torch.where(
            valid,
            self.convection_velocity,
            torch.ones_like(self.convection_velocity),
        )
        self._model_wall_shear_stress = torch.where(
            valid,
            self.wall_shear_stress_pa,
            torch.zeros_like(self.wall_shear_stress_pa),
        )

    @staticmethod
    def _solution_surface_array(
        solution: pd.DataFrame,
        suffix: str,
    ) -> np.ndarray:
        return np.column_stack(
            [
                np.asarray(solution[f"{surface}_{suffix}"], dtype=float)
                for surface in _SURFACE_NAMES
            ]
        )

    def _tensor(self, values: np.ndarray | torch.Tensor) -> torch.Tensor:
        return torch.as_tensor(
            values,
            dtype=self.dtype,
            device=self.device,
        ).contiguous()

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
        """Compute raw PSDs and integrated configurable-band sound levels.

        Args:
            observers: Stationary Cartesian observer coordinates, shape
                ``(O, 3)``. The global x-axis is the rotor axis.
            observer_duration: Requested observer-time duration. As in BPM,
                the steady model emits one complete observer rotation.
            n_observer_times: Requested observer sample count.
            psd_frequencies_hz: Positive, strictly increasing observer
                frequencies for raw PSD diagnostics.
            frequency_bands_hz: Sorted non-overlapping lower/upper frequency
                edges with shape ``(K, 2)``.
            observer_batch_size: Number of observers processed per batch.
            retain_source_terms: Retain large uncombined source tensors.
        """
        observer_values = observer_tensor(
            observers,
            dtype=self.dtype,
            device=self.device,
        )
        if observer_values.shape[0] == 0:
            raise ValueError("observers must contain at least one position.")
        if not torch.all(torch.isfinite(observer_values)):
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
        self.frequencies = self.band_center_frequencies_hz
        self.stationary_s_qq_native = self._stationary_s_qq(
            self.psd_angular_frequencies_rad_s,
        )

        quadrature_frequencies, quadrature_weights = self._band_quadrature(bands)
        batch_outputs: list[_BatchOutput] = []
        for _, geometry in self._geometry.iter_evaluate(
            observer_values,
            observer_duration=observer_duration,
            n_observer_times=n_observer_times,
            observer_batch_size=observer_batch_size,
        ):
            doppler = self._doppler_factor(geometry)
            raw = self._evaluate_frequencies(
                self.psd_angular_frequencies_rad_s,
                geometry,
                doppler,
                retain_source_terms=retain_source_terms,
            )
            quadrature = self._evaluate_frequencies(
                2.0 * torch.pi * quadrature_frequencies.reshape(-1),
                geometry,
                doppler,
                retain_source_terms=False,
            )
            observer_count = int(geometry.observer_times.shape[1])
            band_s_bb = quadrature.s_bb_native.reshape(
                observer_count,
                bands.shape[0],
                _GAUSS_LEGENDRE_ORDER,
            )
            band_pressure_squared = 4.0 * torch.sum(
                band_s_bb * quadrature_weights[None, :, :],
                dim=-1,
            )
            a_weight_power = torch.pow(
                quadrature_frequencies.new_tensor(10.0),
                a_weighting_db(quadrature_frequencies) / 10.0,
            )
            band_a_weighted_pressure_squared = 4.0 * torch.sum(
                band_s_bb * quadrature_weights[None, :, :] * a_weight_power[None, :, :],
                dim=-1,
            )

            unit_r = geometry.unit_r_global
            polar_angle = torch.atan2(
                torch.sqrt(unit_r[..., 1].square() + unit_r[..., 2].square()),
                unit_r[..., 0],
            )
            batch_outputs.append(
                _BatchOutput(
                    observers=geometry.observers,
                    source_reception_times=geometry.source_reception_times,
                    observer_times=(
                        geometry.observer_times.transpose(0, 1).contiguous()
                    ),
                    observer_rotations=geometry.observer_rotations,
                    observer_duration=geometry.observer_duration,
                    n_observer_times=geometry.n_observer_times,
                    sample_spacing=geometry.sample_spacing,
                    source_rotation_repetitions=(geometry.source_rotation_repetitions),
                    s_bb_native=raw.s_bb_native,
                    band_pressure_squared_pa2=band_pressure_squared,
                    band_a_weighted_pressure_squared_pa2=(
                        band_a_weighted_pressure_squared
                    ),
                    doppler_factor=(doppler if retain_source_terms else None),
                    source_observer_distance_m=(
                        geometry.distance_m if retain_source_terms else None
                    ),
                    source_observer_polar_angle_rad=(
                        polar_angle if retain_source_terms else None
                    ),
                    source_s_qq_native=raw.source_s_qq_native,
                    l_te=raw.l_te,
                    source_s_bb_native=raw.source_s_bb_native,
                )
            )

        self._merge_batch_outputs(
            observer_values,
            batch_outputs,
            retain_source_terms=retain_source_terms,
        )
        if self.s_bb_native is None:
            raise RuntimeError("RogerMoreau produced no observer spectra.")

        self.pressure_psd_pa2_hz = 8.0 * torch.pi * self.s_bb_native
        reference_pressure_squared = float(self.environment.p_ref) ** 2
        self.psd_level_db_hz = power_ratio_to_spl(
            self.pressure_psd_pa2_hz / reference_pressure_squared
        )
        self.spl = power_ratio_to_spl(
            self.band_pressure_squared_pa2 / reference_pressure_squared
        )
        self.spl_a = power_ratio_to_spl(
            self.band_a_weighted_pressure_squared_pa2 / reference_pressure_squared
        )
        self.ospl = power_ratio_to_spl(
            torch.sum(self.band_pressure_squared_pa2, dim=-1)
            / reference_pressure_squared
        )
        self.oaspl = power_ratio_to_spl(
            torch.sum(
                self.band_a_weighted_pressure_squared_pa2,
                dim=-1,
            )
            / reference_pressure_squared
        )

    def _normalize_frequency_bands(
        self,
        frequency_bands_hz: ArrayLike | None,
    ) -> torch.Tensor:
        if frequency_bands_hz is None:
            centers = self.propeller.third_octave_freqs.to(
                dtype=self.dtype,
                device=self.device,
            )
            edge_ratio = centers.new_tensor(2.0 ** (1.0 / 6.0))
            return torch.stack(
                (centers / edge_ratio, centers * edge_ratio),
                dim=-1,
            )

        bands = self._tensor(frequency_bands_hz)
        if bands.ndim != 2 or bands.shape[1] != 2 or bands.shape[0] == 0:
            raise ValueError("frequency_bands_hz must have shape (K, 2).")
        if not torch.all(torch.isfinite(bands)) or not torch.all(bands > 0.0):
            raise ValueError("frequency_bands_hz must contain finite positive edges.")
        if not torch.all(bands[:, 0] < bands[:, 1]):
            raise ValueError("Each frequency band must have lower < upper.")
        if bands.shape[0] > 1:
            if not torch.all(bands[1:, 0] > bands[:-1, 0]):
                raise ValueError("frequency bands must be sorted.")
            if not torch.all(bands[1:, 0] >= bands[:-1, 1]):
                raise ValueError("frequency bands must not overlap.")
        return bands

    def _normalize_psd_frequencies(
        self,
        psd_frequencies_hz: ArrayLike | None,
        *,
        default: torch.Tensor,
    ) -> torch.Tensor:
        frequencies = (
            default.clone()
            if psd_frequencies_hz is None
            else self._tensor(psd_frequencies_hz)
        )
        if frequencies.ndim != 1 or frequencies.numel() == 0:
            raise ValueError("psd_frequencies_hz must be a nonempty 1-D array.")
        if not torch.all(torch.isfinite(frequencies)) or not torch.all(
            frequencies > 0.0
        ):
            raise ValueError("psd_frequencies_hz must contain finite positive values.")
        if frequencies.numel() > 1 and not torch.all(
            frequencies[1:] > frequencies[:-1]
        ):
            raise ValueError(
                "psd_frequencies_hz must be strictly increasing and unique."
            )
        return frequencies

    def _band_quadrature(
        self,
        bands_hz: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        nodes_np, weights_np = np.polynomial.legendre.leggauss(_GAUSS_LEGENDRE_ORDER)
        nodes = self._tensor(nodes_np)
        weights = self._tensor(weights_np)
        log_lower = torch.log(bands_hz[:, 0])
        log_width = torch.log1p((bands_hz[:, 1] - bands_hz[:, 0]) / bands_hz[:, 0])
        half_width = 0.5 * log_width
        midpoint = log_lower + half_width
        frequencies = torch.exp(
            midpoint[:, None] + half_width[:, None] * nodes[None, :]
        )
        angular_weights = (
            2.0 * torch.pi * frequencies * half_width[:, None] * weights[None, :]
        )
        return frequencies, angular_weights

    def _stationary_s_qq(self, omega: torch.Tensor) -> torch.Tensor:
        omega_source = omega[:, None, None]
        displacement = self._model_displacement_thickness[None, :, :]
        wall_shear = self._model_wall_shear_stress[None, :, :]
        chordwise_velocity = self._model_chordwise_velocity[None, :, :]
        convection_velocity = self._model_convection_velocity[None, :, :]
        # The frozen hydrodynamic gust has K_X = omega_source/U_c, so the
        # wall-pressure and correlation models are evaluated at K_X*U_c.
        k_x = omega_source / convection_velocity
        omega_wall = torch.abs(k_x * convection_velocity)
        phi_pp = chase_howe_wall_pressure_psd(
            omega_wall,
            displacement,
            wall_shear,
            chordwise_velocity,
        )
        s_qq = spanwise_pressure_spectrum(
            phi_pp,
            omega_wall,
            convection_velocity,
            correlation_decay=self.spanwise_correlation_factor,
        )
        return torch.where(
            self.surface_valid_mask[None, :, :],
            s_qq,
            torch.zeros_like(s_qq),
        )

    def _evaluate_frequencies(
        self,
        omega_observer: torch.Tensor,
        geometry: RetardedGeometryResult,
        doppler: torch.Tensor,
        *,
        retain_source_terms: bool,
    ) -> _SpectrumEvaluation:
        final_chunks: list[torch.Tensor] = []
        s_qq_chunks: list[torch.Tensor] = []
        l_te_chunks: list[torch.Tensor] = []
        source_chunks: list[torch.Tensor] = []
        for start in range(
            0,
            int(omega_observer.numel()),
            _DEFAULT_FREQUENCY_CHUNK_SIZE,
        ):
            stop = min(
                start + _DEFAULT_FREQUENCY_CHUNK_SIZE,
                int(omega_observer.numel()),
            )
            chunk = self._evaluate_frequency_chunk(
                omega_observer[start:stop],
                geometry,
                doppler,
                retain_source_terms=retain_source_terms,
            )
            final_chunks.append(chunk.s_bb_native)
            if retain_source_terms:
                if (
                    chunk.source_s_qq_native is None
                    or chunk.l_te is None
                    or chunk.source_s_bb_native is None
                ):
                    raise RuntimeError("Source-term retention failed.")
                s_qq_chunks.append(chunk.source_s_qq_native)
                l_te_chunks.append(chunk.l_te)
                source_chunks.append(chunk.source_s_bb_native)

        return _SpectrumEvaluation(
            s_bb_native=torch.cat(final_chunks, dim=1),
            source_s_qq_native=(
                torch.cat(s_qq_chunks, dim=0) if retain_source_terms else None
            ),
            l_te=(torch.cat(l_te_chunks, dim=0) if retain_source_terms else None),
            source_s_bb_native=(
                torch.cat(source_chunks, dim=0) if retain_source_terms else None
            ),
        )

    def _evaluate_frequency_chunk(
        self,
        omega_observer: torch.Tensor,
        geometry: RetardedGeometryResult,
        doppler: torch.Tensor,
        *,
        retain_source_terms: bool,
    ) -> _SpectrumEvaluation:
        omega = omega_observer[:, None, None, None, None, None]
        omega_source = omega * doppler[None, :, :, :, :, None]

        def surface(values: torch.Tensor) -> torch.Tensor:
            return values[None, None, :, None, None, :]

        displacement = surface(self._model_displacement_thickness)
        wall_shear = surface(self._model_wall_shear_stress)
        chordwise_velocity = surface(self._model_chordwise_velocity)
        convection_velocity = surface(self._model_convection_velocity)
        # The convected turbulence wavenumber is K_X = omega_source/U_c;
        # Phi_pp and l_r are therefore evaluated at |K_X U_c|=omega_source.
        k_x = omega_source / convection_velocity
        omega_wall = torch.abs(k_x * convection_velocity)
        phi_pp = chase_howe_wall_pressure_psd(
            omega_wall,
            displacement,
            wall_shear,
            chordwise_velocity,
        )
        s_qq = spanwise_pressure_spectrum(
            phi_pp,
            omega_wall,
            convection_velocity,
            correlation_decay=self.spanwise_correlation_factor,
        )

        local_r = geometry.unit_r_airfoil * geometry.distance_m[..., None]
        x = local_r[..., 0][None, :, :, :, :, None]
        span = local_r[..., 1][None, :, :, :, :, None]
        normal = local_r[..., 2][None, :, :, :, :, None]
        chord = self.section_chord[None, None, :, None, None, None]
        half_chord = 0.5 * chord
        strip_width = self.section_width[None, None, :, None, None, None]
        mach_x = chordwise_velocity / float(self.environment.a_inf)
        beta_squared = 1.0 - mach_x.square()

        sigma_squared = x.square() + beta_squared * (span.square() + normal.square())
        sigma = torch.sqrt(sigma_squared)
        k_0 = omega / float(self.environment.a_inf)
        kappa = (k_0 / beta_squared) * (mach_x - x / sigma)
        # The Roger--Moreau mean-flow parameter uses the source acoustic
        # wavenumber, whereas kappa deliberately retains observer frequency.
        source_acoustic_wavenumber = omega_source / float(self.environment.a_inf)
        mu = source_acoustic_wavenumber * half_chord / beta_squared
        mu_infinite = torch.abs(mu)
        theta_a = half_chord * k_x + mu_infinite + mu * mach_x
        theta_b_phase = half_chord * (k_x + kappa)
        theta_b_denominator = half_chord * (torch.abs(k_x) + torch.abs(kappa))
        l_te = roger_moreau_l_te(
            theta_a,
            theta_b_phase,
            theta_b_denominator,
        )
        source_surface_s_bb = corrected_strip_pressure_psd(
            omega_source,
            chord,
            normal,
            omega.new_tensor(float(self.environment.a_inf)),
            sigma_squared,
            strip_width,
            torch.abs(l_te).square(),
            s_qq,
        )
        source_surface_s_bb = torch.where(
            self.surface_valid_mask[None, None, :, None, None, :],
            source_surface_s_bb,
            torch.zeros_like(source_surface_s_bb),
        )
        # Eq. 4 is evaluated at the emission/source frequency.  Mapping that
        # spectrum to observer frequency contributes exactly D**-2; the
        # normalized 1/D source-phase weights below are the separate change
        # from uniform source azimuth to uniform reception time.
        source_s_bb = (
            torch.sum(source_surface_s_bb, dim=-1) / doppler[None, :, :, :, :].square()
        )

        source_phase_weights = torch.reciprocal(doppler)
        weight_sum = torch.sum(source_phase_weights, dim=0)
        source_phase_average = (
            torch.sum(
                source_s_bb * source_phase_weights[None, :, :, :, :],
                dim=1,
            )
            / weight_sum[None, :, :, :]
        )
        final_s_bb = (
            torch.sum(
                source_phase_average,
                dim=(1, 2),
            )
            .transpose(0, 1)
            .contiguous()
        )
        return _SpectrumEvaluation(
            s_bb_native=final_s_bb,
            source_s_qq_native=(s_qq.contiguous() if retain_source_terms else None),
            l_te=l_te.contiguous() if retain_source_terms else None,
            source_s_bb_native=(
                source_s_bb.contiguous() if retain_source_terms else None
            ),
        )

    def _doppler_factor(
        self,
        geometry: RetardedGeometryResult,
    ) -> torch.Tensor:
        radial_velocity = torch.sum(
            geometry.source_velocities_global * geometry.unit_r_global,
            dim=-1,
        )
        doppler = 1.0 - radial_velocity / float(self.environment.a_inf)
        if not torch.all(torch.isfinite(doppler)) or not torch.all(doppler > 0.0):
            raise ValueError(
                "The retarded source mapping requires a finite positive Doppler factor."
            )
        return doppler

    def _merge_batch_outputs(
        self,
        observers: torch.Tensor,
        outputs: list[_BatchOutput],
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
        self.s_bb_native = torch.cat(
            [item.s_bb_native for item in outputs],
            dim=0,
        )
        self.band_pressure_squared_pa2 = torch.cat(
            [item.band_pressure_squared_pa2 for item in outputs],
            dim=0,
        )
        self.band_a_weighted_pressure_squared_pa2 = torch.cat(
            [item.band_a_weighted_pressure_squared_pa2 for item in outputs],
            dim=0,
        )

        if retain_source_terms:
            self.doppler_factor = torch.cat(
                [
                    self._required(item.doppler_factor, "doppler_factor")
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
            self.source_s_qq_native = torch.cat(
                [
                    self._required(
                        item.source_s_qq_native,
                        "source_s_qq_native",
                    )
                    for item in outputs
                ],
                dim=4,
            )
            self.l_te = torch.cat(
                [self._required(item.l_te, "l_te") for item in outputs],
                dim=4,
            )
            self.source_s_bb_native = torch.cat(
                [
                    self._required(
                        item.source_s_bb_native,
                        "source_s_bb_native",
                    )
                    for item in outputs
                ],
                dim=4,
            )

    @staticmethod
    def _required(
        value: torch.Tensor | None,
        name: str,
    ) -> torch.Tensor:
        if value is None:
            raise RuntimeError(f"Missing retained source output: {name}.")
        return value

    def _reset_run_results(self) -> None:
        self.psd_frequencies_hz = None
        self.psd_angular_frequencies_rad_s = None
        self.frequency_bands_hz = None
        self.band_center_frequencies_hz = None
        self.bandwidths_hz = None
        self.frequencies = None
        self.stationary_s_qq_native = None
        self.observers = None
        self.source_reception_times = None
        self.observer_times = None
        self.observer_rotations = None
        self.observer_duration = None
        self.n_observer_times = None
        self.sample_spacing = None
        self.source_rotation_repetitions = None
        self.s_bb_native = None
        self.pressure_psd_pa2_hz = None
        self.psd_level_db_hz = None
        self.band_pressure_squared_pa2 = None
        self.band_a_weighted_pressure_squared_pa2 = None
        self.spl = None
        self.spl_a = None
        self.ospl = None
        self.oaspl = None
        self.doppler_factor = None
        self.source_observer_distance_m = None
        self.source_observer_polar_angle_rad = None
        self.source_s_qq_native = None
        self.l_te = None
        self.source_s_bb_native = None


__all__ = ["RogerMoreau"]
