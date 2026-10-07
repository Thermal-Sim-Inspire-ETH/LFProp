"""Independent verification tests for the compact Farassat 1A kernel."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import torch

from LFProp.Analyze.aeroacoustics.f1a import F1A

DTYPE = torch.float64


def _derivative(function, time: torch.Tensor) -> torch.Tensor:
    """Differentiate a scalar-argument function without finite differences."""
    return torch.func.jacfwd(function)(time)


def _circular_state(time: torch.Tensor, radius: float, omega: float) -> torch.Tensor:
    angle = omega * time
    return torch.stack(
        (
            torch.zeros_like(angle),
            radius * torch.cos(angle),
            radius * torch.sin(angle),
        )
    )


def _rotating_load(time: torch.Tensor, omega: float) -> torch.Tensor:
    """A nontrivial axial-plus-tangential global-frame force history."""
    angle = omega * time
    return torch.stack(
        (
            3.1 + 0.2 * torch.sin(2.0 * angle),
            -1.7 * torch.sin(angle),
            1.7 * torch.cos(angle),
        )
    )


def _potential_oracle(
    time: torch.Tensor,
    observer: torch.Tensor,
    *,
    radius: float,
    omega: float,
    sound_speed: float,
    thickness_strength: float,
    dipole_strength: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate F1A from nested derivatives of its compact potentials.

    This is deliberately independent of LFProp's expanded expressions for
    ``r_dot``, ``M_r_dot``, and ``M_r_ddot``.  Forward-mode automatic
    differentiation obtains every source-time derivative directly from the
    prescribed trajectory and loading functions.
    """

    def geometry(t: torch.Tensor) -> tuple[torch.Tensor, ...]:
        position = _circular_state(t, radius, omega)
        velocity = _derivative(lambda tau: _circular_state(tau, radius, omega), t)
        displacement = observer - position
        distance = torch.linalg.vector_norm(displacement)
        direction = displacement / distance
        mach_radial = torch.dot(velocity, direction) / sound_speed
        convective_factor = 1.0 / (1.0 - mach_radial)
        inverse_convected_distance = convective_factor / distance
        return direction, distance, convective_factor, inverse_convected_distance

    def inverse_convected_distance(t: torch.Tensor) -> torch.Tensor:
        return geometry(t)[3]

    def first_thickness_potential(t: torch.Tensor) -> torch.Tensor:
        convective_factor = geometry(t)[2]
        return convective_factor * _derivative(inverse_convected_distance, t)

    direction, distance, convective_factor, inv_convected_distance = geometry(time)
    thickness = (
        thickness_strength
        * convective_factor
        * _derivative(first_thickness_potential, time)
    )

    def convected_direction(t: torch.Tensor) -> torch.Tensor:
        local_direction, _, local_factor, local_inverse_distance = geometry(t)
        return local_factor * local_inverse_distance * local_direction

    load = _rotating_load(time, omega)
    load_derivative = _derivative(lambda t: _rotating_load(t, omega), time)
    loading_vector = convective_factor * inv_convected_distance * direction
    loading_gradient = (
        convective_factor
        * _derivative(lambda t: inverse_convected_distance(t) * geometry(t)[0], time)
        + sound_speed * convective_factor / distance.square() * direction
    )
    loading = dipole_strength * (
        torch.dot(load_derivative, loading_vector) + torch.dot(load, loading_gradient)
    )
    return thickness, loading


def _kernel_for_circular_source(
    times: torch.Tensor,
    *,
    radius: float,
    omega: float,
    sound_speed: float,
    thickness_strength: float,
    dipole_strength: float,
) -> F1A:
    positions = torch.stack([_circular_state(t, radius, omega) for t in times])
    velocities = torch.func.vmap(
        torch.func.jacfwd(lambda t: _circular_state(t, radius, omega))
    )(times)
    accelerations = torch.func.vmap(
        torch.func.jacfwd(
            torch.func.jacfwd(lambda t: _circular_state(t, radius, omega))
        )
    )(times)
    jerks = torch.func.vmap(
        torch.func.jacfwd(
            torch.func.jacfwd(
                torch.func.jacfwd(lambda t: _circular_state(t, radius, omega))
            )
        )
    )(times)

    kernel = object.__new__(F1A)
    kernel.a_inf = torch.tensor(sound_speed, dtype=DTYPE)
    kernel.thickness_strength = torch.tensor([thickness_strength], dtype=DTYPE)
    kernel.dipole_strength = torch.tensor([dipole_strength], dtype=DTYPE)
    kernel._selected_sections = torch.tensor([True])
    kernel.kinematics = SimpleNamespace(
        section_position_global_frame=positions[:, None, None, :],
        section_velocity_global_frame=velocities[:, None, None, :],
        section_acceleration_global_frame=accelerations[:, None, None, :],
        section_jerk_global_frame=jerks[:, None, None, :],
    )
    kernel.global_loads = torch.stack([_rotating_load(t, omega) for t in times])[
        :, None, None, :
    ]
    kernel.global_load_derivative = torch.func.vmap(
        torch.func.jacfwd(lambda t: _rotating_load(t, omega))
    )(times)[:, None, None, :]
    return kernel


class F1AValidationTests(unittest.TestCase):
    def test_expanded_kernel_matches_independent_potential_derivatives(self) -> None:
        times = torch.linspace(0.001, 0.017, 7, dtype=DTYPE)
        observers = torch.tensor([[1.4, -0.8, 1.1], [2.1, 0.4, -0.7]], dtype=DTYPE)
        parameters = {
            "radius": 0.23,
            "omega": 91.0,
            "sound_speed": 343.0,
            "thickness_strength": 0.0047,
            "dipole_strength": 0.0023,
        }
        kernel = _kernel_for_circular_source(times, **parameters)

        actual_thickness, actual_loading = kernel._calculate_source_pressures(observers)
        expected = [
            [_potential_oracle(time, observer, **parameters) for time in times]
            for observer in observers
        ]
        expected_thickness = torch.stack(
            [torch.stack([value[0] for value in row]) for row in expected]
        )[:, :, None, None]
        expected_loading = torch.stack(
            [torch.stack([value[1] for value in row]) for row in expected]
        )[:, :, None, None]

        torch.testing.assert_close(
            actual_thickness, expected_thickness, rtol=2.0e-12, atol=2.0e-12
        )
        torch.testing.assert_close(
            actual_loading, expected_loading, rtol=2.0e-12, atol=2.0e-12
        )

    def test_stationary_constant_force_has_exact_inverse_square_dipole(self) -> None:
        position = torch.zeros((4, 1, 1, 3), dtype=DTYPE)
        zero = torch.zeros_like(position)
        force = torch.tensor([2.0, -3.0, 5.0], dtype=DTYPE)
        dipole_strength = 0.017

        kernel = object.__new__(F1A)
        kernel.a_inf = torch.tensor(343.0, dtype=DTYPE)
        kernel.thickness_strength = torch.tensor([0.29], dtype=DTYPE)
        kernel.dipole_strength = torch.tensor([dipole_strength], dtype=DTYPE)
        kernel._selected_sections = torch.tensor([True])
        kernel.kinematics = SimpleNamespace(
            section_position_global_frame=position,
            section_velocity_global_frame=zero,
            section_acceleration_global_frame=zero,
            section_jerk_global_frame=zero,
        )
        kernel.global_loads = force.expand(4, 1, 1, 3).clone()
        kernel.global_load_derivative = zero
        observers = torch.tensor([[1.0, 2.0, -0.5], [2.0, 4.0, -1.0]], dtype=DTYPE)

        thickness, loading = kernel._calculate_source_pressures(observers)
        distance = torch.linalg.vector_norm(observers, dim=-1)
        direction = observers / distance[:, None]
        expected = (
            dipole_strength * kernel.a_inf * (direction @ force) / distance.square()
        )

        torch.testing.assert_close(thickness, torch.zeros_like(thickness))
        torch.testing.assert_close(
            loading[:, 0, 0, 0], expected, rtol=1.0e-14, atol=1.0e-14
        )
        self.assertAlmostEqual(
            loading[1, 0, 0, 0].item() / loading[0, 0, 0, 0].item(),
            0.25,
            places=14,
        )


if __name__ == "__main__":
    unittest.main()
