"""Rigid-body kinematics for rotating propeller blade sections."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from ..propeller import Propeller


class Kinematics:
    """Compute and store propeller blade-section kinematics.

    The propeller rotates about the global x-axis. Constructing this object
    configures the propeller simulation for the requested RPM, then evaluates
    every blade section at every source time. Time-dependent section tensors
    use dimension order ``(T, B, S, ...)``.

    Args:
        propeller: Propeller containing geometry and simulation settings.
        rpm: Rotational speed in revolutions per minute.
        source_times: Optional source emission timestamps in seconds. When
            omitted, the propeller simulation grid is configured from its
            revolutions and timesteps-per-revolution settings.
        section_geometry: Optional one-dimensional section data overriding the
            propeller section grid. Expected keys are ``"r"``, ``"twist"``
            in degrees, ``"chord"``, ``"sweep"``, and ``"rake"``.
    """

    def __init__(
        self,
        propeller: Propeller,
        rpm: float,
        source_times: np.ndarray | torch.Tensor | None = None,
        section_geometry: Mapping[str, np.ndarray | torch.Tensor] | None = None,
    ) -> None:
        self.propeller = propeller
        self.rpm = float(rpm)
        self.dtype: torch.dtype = propeller.dtype
        self.device: torch.device = torch.device(propeller.device)

        self.n_blades = propeller.n_blades
        self.uses_custom_source_times = source_times is not None
        self.uses_custom_section_geometry = section_geometry is not None

        simulation = propeller.simulation
        if source_times is None:
            simulation.configure_operating_point(
                self.rpm,
                self.n_blades,
            )
        else:
            simulation.configure_custom_source_times(
                self.rpm,
                self.n_blades,
                source_times,
            )

        self.omega = torch.tensor(
            simulation.omega,
            dtype=self.dtype,
            device=self.device,
        )
        self.source_times = torch.as_tensor(
            simulation.source_times,
            dtype=self.dtype,
            device=self.device,
        )
        self.blade_phase_offsets_rad = torch.as_tensor(
            simulation.blade_phase_offsets_rad,
            dtype=self.dtype,
            device=self.device,
        )

        if section_geometry is None:
            self.section_radius = propeller.section_radius
            self.section_chord = propeller.section_chord
            self.section_twist_rad = propeller.section_twist_rad
            self.section_sweep = propeller.section_sweep
            self.section_rake = propeller.section_rake
        else:
            self.section_radius = self._section_geometry_tensor(
                section_geometry,
                "r",
            )
            self.section_chord = self._section_geometry_tensor(
                section_geometry,
                "chord",
            )
            self.section_twist_rad = torch.deg2rad(
                self._section_geometry_tensor(section_geometry, "twist")
            )
            self.section_sweep = self._section_geometry_tensor(
                section_geometry,
                "sweep",
            )
            self.section_rake = self._section_geometry_tensor(
                section_geometry,
                "rake",
            )

        self.n_source_times = int(self.source_times.shape[0])
        self.n_sections = int(self.section_radius.shape[0])
        self._compute()

    def _section_geometry_tensor(
        self,
        section_geometry: Mapping[str, np.ndarray | torch.Tensor],
        name: str,
    ) -> torch.Tensor:
        """Return a custom section array on the propeller tensor backend."""
        return torch.as_tensor(
            section_geometry[name],
            dtype=self.dtype,
            device=self.device,
        ).contiguous()

    def _compute(self) -> None:
        """Compute rotations, section positions, and their time derivatives."""
        self.blade_angles_rad = (
            self.omega * self.source_times[:, None]
            + self.blade_phase_offsets_rad[None, :]
        )

        self.global_to_blade_rotation_matrix = (
            self.global_to_rotating_frame_rotation_matrix(self.blade_angles_rad)
        )
        self.blade_to_global_rotation_matrix = (
            self.global_to_blade_rotation_matrix.transpose(-2, -1).contiguous()
        )

        cos_twist = torch.cos(self.section_twist_rad)
        sin_twist = torch.sin(self.section_twist_rad)
        twist_zeros = torch.zeros_like(cos_twist)
        twist_ones = torch.ones_like(cos_twist)

        self.blade_to_airfoil_rotation_matrix = torch.stack(
            [
                torch.stack([-sin_twist, twist_zeros, -cos_twist], dim=-1),
                torch.stack([twist_zeros, twist_ones, twist_zeros], dim=-1),
                torch.stack([cos_twist, twist_zeros, -sin_twist], dim=-1),
            ],
            dim=-2,
        )
        self.airfoil_to_blade_rotation_matrix = (
            self.blade_to_airfoil_rotation_matrix.transpose(-2, -1).contiguous()
        )

        # PropGen stores section coordinates as (tangential, radial, axial),
        # with x_tangential = -sweep + x_body.  The kinematic blade frame uses
        # (axial, radial, direction-of-motion), so its third component is the
        # negative of the PropGen tangential coordinate.  At the leading-edge
        # datum this gives +sweep, while the transformed chord terms below
        # already carry the required opposite sign.
        self.airfoil_origin_blade_frame = torch.stack(
            [
                self.section_rake,
                self.section_radius,
                self.section_sweep,
            ],
            dim=-1,
        )

        self.omega_vec = torch.zeros(
            (1, 1, 1, 3),
            dtype=self.dtype,
            device=self.device,
        )
        self.omega_vec[..., 0] = self.omega
        (
            self.section_position_global_frame,
            self.section_velocity_global_frame,
        ) = self.section_position_velocity_at_chord_fraction(0.75)
        self.section_acceleration_global_frame = torch.linalg.cross(
            self.omega_vec,
            self.section_velocity_global_frame,
            dim=-1,
        ).contiguous()
        self.section_jerk_global_frame = torch.linalg.cross(
            self.omega_vec,
            self.section_acceleration_global_frame,
            dim=-1,
        ).contiguous()

    @staticmethod
    def global_to_rotating_frame_rotation_matrix(
        angle_rad: torch.Tensor,
    ) -> torch.Tensor:
        """Return passive rotations about the global x-axis.

        Args:
            angle_rad: Rotation angles with any leading shape.

        Returns:
            Rotation matrices with shape ``(*angle_rad.shape, 3, 3)`` that
            transform global-frame vector components into the corresponding
            rotating frame.
        """
        cos_angle = torch.cos(angle_rad)
        sin_angle = torch.sin(angle_rad)
        zeros = torch.zeros_like(cos_angle)
        ones = torch.ones_like(cos_angle)
        return torch.stack(
            [
                torch.stack([ones, zeros, zeros], dim=-1),
                torch.stack([zeros, cos_angle, sin_angle], dim=-1),
                torch.stack([zeros, -sin_angle, cos_angle], dim=-1),
            ],
            dim=-2,
        )

    @staticmethod
    def rotating_to_global_frame_rotation_matrix(
        angle_rad: torch.Tensor,
    ) -> torch.Tensor:
        """Return active rotations about the global x-axis.

        Args:
            angle_rad: Rotation angles with any leading shape.

        Returns:
            Rotation matrices with shape ``(*angle_rad.shape, 3, 3)`` that
            transform rotating-frame vector components into the global frame.
        """
        return (
            Kinematics.global_to_rotating_frame_rotation_matrix(angle_rad)
            .transpose(-2, -1)
            .contiguous()
        )

    def _chord_fraction_tensor(
        self,
        chord_fraction: float | np.ndarray | torch.Tensor,
    ) -> torch.Tensor:
        """Validate and broadcast a chord fraction to the section grid."""
        fraction = torch.as_tensor(
            chord_fraction,
            dtype=self.dtype,
            device=self.device,
        )
        if fraction.ndim == 0:
            fraction = fraction.expand_as(self.section_chord)
        elif fraction.shape != self.section_chord.shape:
            raise ValueError(
                "chord_fraction must be scalar or have shape "
                f"{tuple(self.section_chord.shape)}; got {tuple(fraction.shape)}."
            )
        if not bool(torch.isfinite(fraction).all()):
            raise ValueError("chord_fraction must contain only finite values.")
        return fraction

    def section_position_blade_frame_at_chord_fraction(
        self,
        chord_fraction: float | np.ndarray | torch.Tensor,
    ) -> torch.Tensor:
        """Return section positions at a chord fraction in the blade frame.

        Args:
            chord_fraction: Scalar or one-dimensional ``(S,)`` chord fraction.

        Returns:
            Blade-frame section positions with shape ``(S, 3)``.
        """
        fraction = self._chord_fraction_tensor(chord_fraction)
        position_airfoil = torch.stack(
            (
                fraction * self.section_chord,
                torch.zeros_like(self.section_chord),
                torch.zeros_like(self.section_chord),
            ),
            dim=-1,
        )
        return (
            torch.einsum(
                "sij,sj->si",
                self.airfoil_to_blade_rotation_matrix,
                position_airfoil,
            )
            + self.airfoil_origin_blade_frame
        ).contiguous()

    def section_position_velocity_at_chord_fraction(
        self,
        chord_fraction: float | np.ndarray | torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return exact rigid-body kinematics at a chordwise section location.

        The chord fraction is measured from the airfoil-frame origin along its
        positive x-axis. A scalar applies to every section; otherwise the input
        must contain one value per kinematic section. Fractions outside
        ``[0, 1]`` are accepted so callers can reproduce legacy offset-based
        source locations.

        Args:
            chord_fraction: Scalar or one-dimensional ``(S,)`` chord fraction.

        Returns:
            ``(position, velocity)`` in the global frame, each with shape
            ``(T, B, S, 3)``.
        """
        position_blade = self.section_position_blade_frame_at_chord_fraction(
            chord_fraction
        )
        position_global = torch.einsum(
            "tbij,sj->tbsi",
            self.blade_to_global_rotation_matrix,
            position_blade,
        ).contiguous()
        velocity_global = torch.linalg.cross(
            self.omega_vec,
            position_global,
            dim=-1,
        ).contiguous()
        return position_global, velocity_global
