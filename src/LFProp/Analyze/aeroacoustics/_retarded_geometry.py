"""Retarded rotating-source geometry shared by broadband noise models."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

from ..kinematics import Kinematics
from ._common import ArrayLike, normalize_observer_batch_size, observer_tensor

if TYPE_CHECKING:
    from ...propeller import Propeller


def _calculate_source_reception_times(
    source_times: torch.Tensor,
    source_positions: torch.Tensor,
    observers: torch.Tensor,
    sound_speed: float | torch.Tensor,
) -> torch.Tensor:
    """Return reception times with source order ``(T, S, B, O)``."""
    distance = torch.linalg.vector_norm(
        observers[None, None, None, :, :] - source_positions[:, :, :, None, :],
        dim=-1,
    )
    return source_times[:, None, None, None] + distance / sound_speed


def _extend_periodic_reception_times(
    source_reception_times: torch.Tensor,
    period_increment: float,
    *,
    periodic_sample_count: int | None = None,
) -> torch.Tensor:
    """Append a periodic reception-time prefix along canonical source time."""
    sample_count = (
        source_reception_times.shape[0]
        if periodic_sample_count is None
        else int(periodic_sample_count)
    )
    if sample_count <= 0 or sample_count > source_reception_times.shape[0]:
        raise ValueError(
            "periodic_sample_count must be between one and the source-time count."
        )
    return torch.cat(
        (
            source_reception_times,
            source_reception_times[:sample_count] + period_increment,
        ),
        dim=0,
    )


def _extend_periodic_values(
    values: torch.Tensor,
    *,
    period_increment: float | None = None,
    periodic_sample_count: int | None = None,
) -> torch.Tensor:
    """Append a periodic value prefix, optionally unwrapping its phase."""
    sample_count = (
        values.shape[0] if periodic_sample_count is None else int(periodic_sample_count)
    )
    if sample_count <= 0 or sample_count > values.shape[0]:
        raise ValueError(
            "periodic_sample_count must be between one and the source-time count."
        )
    repeated = values[:sample_count]
    if period_increment is not None:
        repeated = repeated + period_increment
    return torch.cat((values, repeated), dim=0)


def _single_period_observer_time_grid(
    source_reception_times: torch.Tensor,
    *,
    rotation_period: float,
    observer_duration: float | None,
    default_observer_duration: float | None,
    n_observer_times: int | None,
    default_samples_per_rotation: int,
    validate_inputs: bool = True,
) -> tuple[torch.Tensor, int, float, int, float]:
    """Build the shared one-rotation observer grid used by BPM-style models."""
    requested_duration = (
        default_observer_duration
        if observer_duration is None
        else float(observer_duration)
    )
    if requested_duration is None:
        requested_duration = rotation_period
    if validate_inputs and (
        not np.isfinite(requested_duration) or requested_duration <= 0.0
    ):
        raise ValueError("observer_duration must be finite and positive.")

    if n_observer_times is None:
        samples_per_rotation = int(default_samples_per_rotation)
        if validate_inputs and samples_per_rotation <= 0:
            raise ValueError("default_samples_per_rotation must be greater than zero.")
    else:
        requested_observer_count = int(n_observer_times)
        if validate_inputs and requested_observer_count <= 0:
            raise ValueError("n_observer_times must be greater than zero.")
        requested_spacing = requested_duration / requested_observer_count
        samples_per_rotation = max(
            1,
            int(np.rint(rotation_period / requested_spacing)),
        )
    sample_spacing = rotation_period / samples_per_rotation

    latest_reception_start = torch.amax(
        source_reception_times[0],
        dim=(0, 1),
    )
    offsets = (
        torch.arange(
            samples_per_rotation,
            dtype=source_reception_times.dtype,
            device=source_reception_times.device,
        )
        * sample_spacing
    )
    output_times = latest_reception_start[None, :] + offsets[:, None]
    return (
        output_times,
        1,
        rotation_period,
        samples_per_rotation,
        sample_spacing,
    )


def _coverage_limited_observer_time_grid(
    source_reception_times: torch.Tensor,
    interpolation_times: torch.Tensor,
    *,
    rotation_period: float,
    requested_duration: float,
    requested_observer_count: int,
    forced_observer_rotations: int | None = None,
) -> tuple[torch.Tensor, int, float, int, float]:
    """Build F1A's whole-period grid within available reception-time coverage.

    Both reception-time tensors use canonical order ``(T, S, B, O)``. Unlike
    the single-period broadband policy, this grid preserves as many complete
    requested rotations as the source history covers.
    """
    latest_reception_start = torch.amax(
        source_reception_times[0],
        dim=(0, 1),
    )
    earliest_reception_end = torch.amin(
        interpolation_times[-1],
        dim=(0, 1),
    )

    requested_rotations = int(np.floor(requested_duration / rotation_period + 1.0e-7))
    if requested_rotations < 1:
        raise ValueError(
            "observer_duration must contain at least one complete "
            f"rotor revolution ({rotation_period:.9g} s)."
        )

    requested_spacing = requested_duration / requested_observer_count
    samples_per_rotation = max(
        1,
        int(np.rint(rotation_period / requested_spacing)),
    )
    sample_spacing = rotation_period / samples_per_rotation
    available_time_range = torch.amin(
        earliest_reception_end - latest_reception_start
    ).item()
    available_rotations = int(
        np.floor(
            (available_time_range + sample_spacing + 1.0e-7 * rotation_period)
            / rotation_period
        )
    )

    if forced_observer_rotations is None:
        observer_rotations = min(requested_rotations, available_rotations)
    else:
        observer_rotations = int(forced_observer_rotations)
        if observer_rotations > requested_rotations:
            raise ValueError("forced observer rotations exceed the requested duration.")
        if observer_rotations > available_rotations:
            raise ValueError(
                "The source-time data do not cover the forced observer "
                "rotation count for this batch."
            )

    if observer_rotations < 1:
        raise ValueError(
            "The source-time data do not cover one complete observer "
            "revolution after the latest initial reception time. "
            "Provide at least one additional source revolution."
        )

    observer_duration = observer_rotations * rotation_period
    n_observer_times = observer_rotations * samples_per_rotation
    offsets = (
        torch.arange(
            n_observer_times,
            dtype=source_reception_times.dtype,
            device=source_reception_times.device,
        )
        * sample_spacing
    )
    observer_times = latest_reception_start[None, :] + offsets[:, None]
    return (
        observer_times,
        observer_rotations,
        observer_duration,
        n_observer_times,
        sample_spacing,
    )


def _interpolate_reception_time_values(
    observer_times: torch.Tensor,
    source_reception_times: torch.Tensor,
    source_values: torch.Tensor,
) -> torch.Tensor:
    """Interpolate canonical source values onto a reception-time grid.

    Args:
        observer_times: Observer reception-time grid with shape ``(T_obs, O)``.
        source_reception_times: Monotonic reception times with shape
            ``(T, S, B, O)``.
        source_values: Values with shape ``(T, S, B, O, ...)``.

    Returns:
        Interpolated values with shape ``(T_obs, S, B, O, ...)``.
    """
    n_source_times, n_sections, n_blades, _ = source_reception_times.shape
    n_steps, n_observers = observer_times.shape
    if source_values.ndim < 4:
        raise ValueError("source_values must have at least four dimensions.")
    expected_shape = (
        n_source_times,
        n_sections,
        n_blades,
        n_observers,
    )
    if source_values.shape[:4] != expected_shape:
        raise ValueError(
            "source_values must begin with canonical shape "
            f"{expected_shape}; got {tuple(source_values.shape)}."
        )

    source_times_by_observer = source_reception_times.permute(
        3,
        1,
        2,
        0,
    ).contiguous()
    observer_times_expanded = (
        observer_times.T.view(n_observers, 1, 1, n_steps)
        .expand(-1, n_sections, n_blades, -1)
        .contiguous()
    )
    indices = torch.searchsorted(
        source_times_by_observer,
        observer_times_expanded,
    )
    indices = torch.clamp(indices, 1, n_source_times - 1)

    trailing_shape = source_values.shape[4:]
    component_count = int(np.prod(trailing_shape)) if trailing_shape else 1
    values_by_component = (
        source_values.reshape(
            n_source_times,
            n_sections,
            n_blades,
            n_observers,
            component_count,
        )
        .permute(4, 3, 1, 2, 0)
        .contiguous()
    )
    indices_expanded = indices.unsqueeze(0).expand(
        component_count,
        -1,
        -1,
        -1,
        -1,
    )

    value_0 = torch.gather(values_by_component, 4, indices_expanded - 1)
    value_1 = torch.gather(values_by_component, 4, indices_expanded)
    time_0 = torch.gather(source_times_by_observer, 3, indices - 1)
    time_1 = torch.gather(source_times_by_observer, 3, indices)
    weight = (observer_times_expanded - time_0) / (time_1 - time_0 + 1.0e-12)
    interpolated = value_0 + weight.unsqueeze(0) * (value_1 - value_0)
    return (
        interpolated.permute(4, 2, 3, 1, 0)
        .reshape(
            n_steps,
            n_sections,
            n_blades,
            n_observers,
            *trailing_shape,
        )
        .contiguous()
    )


@dataclass(frozen=True, slots=True)
class RetardedGeometryResult:
    """Observer-grid geometry for selected rotating blade sections.

    Source-dependent tensors use dimension order ``(T, S, B, O, ...)``.
    ``source_reception_times`` retains the original source-time dimension,
    while the other time-dependent tensors use the observer-time grid.
    """

    observers: torch.Tensor
    source_reception_times: torch.Tensor
    observer_times: torch.Tensor
    source_positions_global: torch.Tensor
    source_velocities_global: torch.Tensor
    blade_angles_rad: torch.Tensor
    distance_m: torch.Tensor
    unit_r_global: torch.Tensor
    unit_r_airfoil: torch.Tensor
    observer_rotations: int
    observer_duration: float
    n_observer_times: int
    sample_spacing: float
    source_rotation_repetitions: int


class RetardedRotorGeometry:
    """Evaluate one periodic rotation on a retarded observer-time grid.

    The implementation follows the BPM source/reception-time convention: one
    source rotation is duplicated, observer output begins after the latest
    initial source reception, and source position/orientation is interpolated
    independently for every section, blade, and observer.

    Args:
        propeller: Propeller containing simulation and acoustic properties.
        kinematics: Matching rotating-section kinematics.
        selected_sections: Full-length boolean section mask.
        chord_fraction: Scalar, full-section, or selected-section chord
            fraction. The fraction is measured from the airfoil-frame origin.
    """

    def __init__(
        self,
        propeller: Propeller,
        kinematics: Kinematics,
        *,
        selected_sections: np.ndarray | torch.Tensor,
        chord_fraction: float | np.ndarray | torch.Tensor,
    ) -> None:
        if kinematics.propeller is not propeller:
            raise ValueError("kinematics must belong to the supplied propeller.")

        self.propeller = propeller
        self.kinematics = kinematics
        self.dtype = propeller.dtype
        self.device = torch.device(propeller.device)
        self.rotation_period = 60.0 / float(kinematics.rpm)
        self.a_inf = propeller.a_inf_tensor.to(
            dtype=self.dtype,
            device=self.device,
        )

        raw_sections = torch.as_tensor(
            selected_sections,
            device=self.device,
        )
        if raw_sections.dtype is not torch.bool:
            raise TypeError("selected_sections must be a boolean mask.")
        if raw_sections.ndim != 1 or raw_sections.shape[0] != kinematics.n_sections:
            raise ValueError(
                "selected_sections must have shape "
                f"({kinematics.n_sections},); got {tuple(raw_sections.shape)}."
            )
        if not bool(raw_sections.any()):
            raise ValueError("selected_sections must select at least one section.")
        self.selected_sections = raw_sections.contiguous()
        self.n_sections = int(self.selected_sections.sum().item())
        self.n_blades = kinematics.n_blades

        full_fraction = self._full_chord_fraction(chord_fraction)
        positions, velocities = kinematics.section_position_velocity_at_chord_fraction(
            full_fraction
        )

        source_times_one_revolution = propeller.simulation.source_times_one_revolution
        if source_times_one_revolution is None:
            raise RuntimeError(
                "The propeller simulation has no configured source-time grid."
            )
        self.n_source_times = int(source_times_one_revolution.shape[0])
        if self.n_source_times < 2:
            raise ValueError(
                "Retarded interpolation requires at least two source times "
                "per rotation."
            )
        if self.n_source_times > kinematics.n_source_times:
            raise ValueError(
                "The simulation source rotation exceeds the kinematics time grid."
            )

        self.source_times = kinematics.source_times[: self.n_source_times].to(
            dtype=self.dtype, device=self.device
        )
        self.source_positions_global = (
            positions[
                : self.n_source_times,
                :,
                self.selected_sections,
                :,
            ]
            .permute(0, 2, 1, 3)
            .contiguous()
        )
        self.source_velocities_global = (
            velocities[
                : self.n_source_times,
                :,
                self.selected_sections,
                :,
            ]
            .permute(0, 2, 1, 3)
            .contiguous()
        )
        source_angles = kinematics.blade_angles_rad[
            : self.n_source_times,
            None,
            :,
            None,
        ]
        self.source_blade_angles_rad = source_angles.expand(
            -1,
            self.n_sections,
            -1,
            -1,
        ).contiguous()

    def _full_chord_fraction(
        self,
        chord_fraction: float | np.ndarray | torch.Tensor,
    ) -> torch.Tensor:
        fraction = torch.as_tensor(
            chord_fraction,
            dtype=self.dtype,
            device=self.device,
        )
        full_shape = (self.kinematics.n_sections,)
        selected_shape = (self.n_sections,)
        if fraction.ndim == 0:
            full_fraction = fraction.expand(full_shape).clone()
        elif fraction.shape == full_shape:
            full_fraction = fraction
        elif fraction.shape == selected_shape:
            full_fraction = torch.zeros(
                full_shape,
                dtype=self.dtype,
                device=self.device,
            )
            full_fraction[self.selected_sections] = fraction
        else:
            raise ValueError(
                "chord_fraction must be scalar, full-section shape "
                f"{full_shape}, or selected-section shape {selected_shape}; "
                f"got {tuple(fraction.shape)}."
            )
        if not bool(torch.isfinite(full_fraction).all()):
            raise ValueError("chord_fraction must contain only finite values.")
        return full_fraction.contiguous()

    @torch.inference_mode()
    def evaluate(
        self,
        observers: ArrayLike,
        observer_duration: float | None = None,
        n_observer_times: int | None = None,
    ) -> RetardedGeometryResult:
        """Evaluate retarded source geometry for one observer batch."""
        observer_values = observer_tensor(
            observers,
            dtype=self.dtype,
            device=self.device,
        )
        if observer_values.shape[0] == 0:
            raise ValueError("observers must contain at least one observer.")

        source_reception_times = self._source_reception_times(observer_values)
        (
            interpolation_times,
            interpolation_positions,
            interpolation_velocities,
            interpolation_angles,
        ) = self._extend_periodic_sources(source_reception_times)
        (
            output_times,
            observer_rotations,
            output_duration,
            output_count,
            sample_spacing,
        ) = self._observer_output_times(
            interpolation_times,
            observer_duration,
            n_observer_times,
        )

        positions = self._interpolate_values(
            output_times,
            interpolation_times,
            interpolation_positions,
        ).contiguous()
        velocities = self._interpolate_values(
            output_times,
            interpolation_times,
            interpolation_velocities,
        ).contiguous()
        angles = (
            self._interpolate_values(
                output_times,
                interpolation_times,
                interpolation_angles,
            )
            .squeeze(-1)
            .contiguous()
        )
        (
            distance,
            unit_r_global,
            unit_r_airfoil,
        ) = self._emission_directions(
            observer_values,
            positions,
            angles,
        )

        return RetardedGeometryResult(
            observers=observer_values,
            source_reception_times=source_reception_times,
            observer_times=output_times,
            source_positions_global=positions,
            source_velocities_global=velocities,
            blade_angles_rad=angles,
            distance_m=distance,
            unit_r_global=unit_r_global,
            unit_r_airfoil=unit_r_airfoil,
            observer_rotations=observer_rotations,
            observer_duration=output_duration,
            n_observer_times=output_count,
            sample_spacing=sample_spacing,
            source_rotation_repetitions=2,
        )

    def iter_evaluate(
        self,
        observers: ArrayLike,
        observer_duration: float | None = None,
        n_observer_times: int | None = None,
        *,
        observer_batch_size: int | None = None,
    ) -> Iterator[tuple[slice, RetardedGeometryResult]]:
        """Yield observer slices and their retarded geometry results."""
        observer_values = observer_tensor(
            observers,
            dtype=self.dtype,
            device=self.device,
        )
        observer_count = int(observer_values.shape[0])
        if observer_count == 0:
            raise ValueError("observers must contain at least one observer.")
        batch_size = normalize_observer_batch_size(
            observer_batch_size,
            observer_count=observer_count,
        )
        if batch_size is None:
            yield (
                slice(0, observer_count),
                self.evaluate(
                    observer_values,
                    observer_duration,
                    n_observer_times,
                ),
            )
            return

        for start in range(0, observer_count, batch_size):
            stop = min(start + batch_size, observer_count)
            yield (
                slice(start, stop),
                self.evaluate(
                    observer_values[start:stop],
                    observer_duration,
                    n_observer_times,
                ),
            )

    def _source_reception_times(
        self,
        observers: torch.Tensor,
    ) -> torch.Tensor:
        return _calculate_source_reception_times(
            self.source_times,
            self.source_positions_global,
            observers,
            self.a_inf,
        )

    def _extend_periodic_sources(
        self,
        source_reception_times: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            _extend_periodic_reception_times(
                source_reception_times,
                self.rotation_period,
            ),
            _extend_periodic_values(
                self.source_positions_global,
            ),
            _extend_periodic_values(
                self.source_velocities_global,
            ),
            _extend_periodic_values(
                self.source_blade_angles_rad,
                period_increment=2.0 * np.pi,
            ),
        )

    def _observer_output_times(
        self,
        source_reception_times: torch.Tensor,
        observer_duration: float | None,
        n_observer_times: int | None,
    ) -> tuple[torch.Tensor, int, float, int, float]:
        return _single_period_observer_time_grid(
            source_reception_times,
            rotation_period=self.rotation_period,
            observer_duration=observer_duration,
            default_observer_duration=(self.propeller.simulation.observer_duration),
            n_observer_times=n_observer_times,
            default_samples_per_rotation=(
                self.propeller.simulation.timesteps_per_revolution
            ),
        )

    @staticmethod
    def _interpolate_values(
        x_new: torch.Tensor,
        x_old: torch.Tensor,
        y_old: torch.Tensor,
    ) -> torch.Tensor:
        observer_count = x_old.shape[3]
        observer_values = y_old.unsqueeze(3).expand(
            *y_old.shape[:3],
            observer_count,
            *y_old.shape[3:],
        )
        return _interpolate_reception_time_values(
            x_new,
            x_old,
            observer_values,
        )

    @staticmethod
    def _global_to_blade_rotation(beta: torch.Tensor) -> torch.Tensor:
        return Kinematics.global_to_rotating_frame_rotation_matrix(beta)

    def _emission_directions(
        self,
        observers: torch.Tensor,
        source_positions: torch.Tensor,
        blade_angles_rad: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r_vec = observers[None, None, None, :, :] - source_positions
        distance = torch.linalg.vector_norm(r_vec, dim=-1)
        if bool((distance <= 0.0).any()):
            raise ValueError("Observer positions must not coincide with a source.")
        unit_r_global = r_vec / distance[..., None]

        global_to_blade = self._global_to_blade_rotation(blade_angles_rad)
        blade_to_airfoil = self.kinematics.blade_to_airfoil_rotation_matrix[
            self.selected_sections
        ].to(dtype=self.dtype, device=self.device)
        global_to_airfoil = torch.einsum(
            "sij,tsbojk->tsboik",
            blade_to_airfoil,
            global_to_blade,
        )
        unit_r_airfoil = torch.einsum(
            "tsboij,tsboj->tsboi",
            global_to_airfoil,
            unit_r_global,
        )
        return (
            distance.contiguous(),
            unit_r_global.contiguous(),
            unit_r_airfoil.contiguous(),
        )


__all__ = ["RetardedGeometryResult", "RetardedRotorGeometry"]
