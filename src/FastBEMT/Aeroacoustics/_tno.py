"""Tensor kernels for the Parchen/Moriarty TNO trailing-edge model."""

from __future__ import annotations

import math

import numpy as np
import torch

_KAPPA = 0.41
_C_NU_K = 5.5
_C_MU = 0.09
_MIXING_LENGTH_LIMIT_RATIO = 0.085
_VON_KARMAN_WAVENUMBER_FACTOR = 0.4213560764
_DEFAULT_QUADRATURE_ORDER = 32
_GAUSSIAN_LIMIT = 8.0
_SUPPORTED_DTYPES = (torch.float32, torch.float64)


def _validate_same_tensor_contract(
    *named_tensors: tuple[str, torch.Tensor],
) -> None:
    if not named_tensors:
        return
    reference_name, reference = named_tensors[0]
    if not isinstance(reference, torch.Tensor):
        raise TypeError(f"{reference_name} must be a torch.Tensor.")
    if reference.dtype not in _SUPPORTED_DTYPES:
        raise TypeError(
            f"{reference_name} must have dtype torch.float32 or torch.float64."
        )
    for name, value in named_tensors[1:]:
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor.")
        if value.dtype != reference.dtype:
            raise TypeError(
                f"{name} must have the same dtype as {reference_name} "
                f"({reference.dtype})."
            )
        if value.device != reference.device:
            raise ValueError(
                f"{name} must be on the same device as {reference_name} "
                f"({reference.device})."
            )


def _require_finite_positive(name: str, value: torch.Tensor) -> None:
    if not bool(torch.all(torch.isfinite(value)).item()):
        raise ValueError(f"{name} must contain only finite values.")
    if not bool(torch.all(value > 0.0).item()):
        raise ValueError(f"{name} must be strictly positive.")


def _gauss_legendre(
    reference: torch.Tensor,
    order: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if order < 2:
        raise ValueError("quadrature_order must be at least two.")
    nodes, weights = np.polynomial.legendre.leggauss(order)
    return (
        torch.as_tensor(nodes, dtype=reference.dtype, device=reference.device),
        torch.as_tensor(weights, dtype=reference.dtype, device=reference.device),
    )


def kinematic_shape_factor(
    shape_factor: torch.Tensor,
    edge_mach_number: torch.Tensor,
    *,
    validate: bool = False,
) -> torch.Tensor:
    """Return Drela's compressibility-corrected boundary-layer shape factor."""
    _validate_same_tensor_contract(
        ("shape_factor", shape_factor),
        ("edge_mach_number", edge_mach_number),
    )
    try:
        shape_factor, edge_mach_number = torch.broadcast_tensors(
            shape_factor,
            edge_mach_number,
        )
    except RuntimeError as error:
        raise ValueError(
            "shape_factor and edge_mach_number must be broadcast-compatible."
        ) from error
    if validate:
        _require_finite_positive("shape_factor", shape_factor)
        if not bool(torch.all(torch.isfinite(edge_mach_number)).item()):
            raise ValueError("edge_mach_number must contain only finite values.")
        if not bool(torch.all(edge_mach_number >= 0.0).item()):
            raise ValueError("edge_mach_number must be non-negative.")

    mach_squared = edge_mach_number.square()
    return (shape_factor - 0.290 * mach_squared) / (1.0 + 0.113 * mach_squared)


def boundary_layer_thickness(
    momentum_thickness: torch.Tensor,
    displacement_thickness: torch.Tensor,
    shape_factor: torch.Tensor,
    edge_mach_number: torch.Tensor,
    *,
    validate: bool = False,
) -> torch.Tensor:
    r"""Estimate turbulent ``delta_99`` from integral boundary-layer data.

    The Drela--Giles relation used with XFOIL-like integral solvers is

    ``delta_99 = theta * (3.15 + 1.72 / (H_k - 1)) + delta_star``.
    """
    _validate_same_tensor_contract(
        ("momentum_thickness", momentum_thickness),
        ("displacement_thickness", displacement_thickness),
        ("shape_factor", shape_factor),
        ("edge_mach_number", edge_mach_number),
    )
    try:
        momentum_thickness, displacement_thickness, shape_factor, edge_mach_number = (
            torch.broadcast_tensors(
                momentum_thickness,
                displacement_thickness,
                shape_factor,
                edge_mach_number,
            )
        )
    except RuntimeError as error:
        raise ValueError(
            "Boundary-layer inputs must be broadcast-compatible."
        ) from error

    h_k = kinematic_shape_factor(shape_factor, edge_mach_number)
    if validate:
        _require_finite_positive("momentum_thickness", momentum_thickness)
        _require_finite_positive("displacement_thickness", displacement_thickness)
        if not bool(torch.all(torch.isfinite(h_k)).item()):
            raise ValueError("kinematic shape factor must be finite.")
        if not bool(torch.all(h_k > 1.0).item()):
            raise ValueError("kinematic shape factor must be greater than one.")

    return momentum_thickness * (3.15 + 1.72 / (h_k - 1.0)) + (displacement_thickness)


def tno_blade_surface_spectrum(
    angular_frequency: torch.Tensor,
    relative_velocity: torch.Tensor,
    edge_velocity_ratio: torch.Tensor,
    skin_friction_coefficient: torch.Tensor,
    boundary_layer_thickness_m: torch.Tensor,
    turbulence_coefficient: torch.Tensor,
    *,
    density: float | torch.Tensor,
    kinematic_viscosity: float | torch.Tensor,
    sound_speed: float | torch.Tensor,
    convection_speed_ratio: float = 0.7,
    quadrature_order: int = _DEFAULT_QUADRATURE_ORDER,
    validate: bool = False,
) -> torch.Tensor:
    r"""Evaluate the TNO source spectrum for blade sections and faces.

    This ports the Parchen/Moriarty formulation used by OpenFAST. The nested
    wall-normal and streamwise-wavenumber integrals are evaluated with
    Gauss--Legendre quadrature. The moving-axis Gaussian is integrated after a
    change of variables centered on its convective ridge, avoiding the severe
    under-resolution that a uniform wavenumber quadrature exhibits at high
    frequency.

    Args:
        angular_frequency: Positive angular frequencies, shape ``(F,)``.
        relative_velocity: Section-relative velocity, shape ``(S,)``.
        edge_velocity_ratio: Boundary-layer edge/free-stream ratios,
            shape ``(S, 2)``.
        skin_friction_coefficient: Positive face skin-friction coefficients,
            shape ``(S, 2)``.
        boundary_layer_thickness_m: Positive ``delta_99``, shape ``(S, 2)``.
        turbulence_coefficient: Face turbulence coefficient (conventionally
            0.45 suction and 0.30 pressure), shape ``(S, 2)``.

    Returns:
        Native angular-frequency source spectrum with shape ``(F, S, 2)``.
        A rotating strip's far-field spectrum is obtained by multiplying this
        value by ``strip_width * directivity / (4*pi*distance**2)``.
    """
    _validate_same_tensor_contract(
        ("angular_frequency", angular_frequency),
        ("relative_velocity", relative_velocity),
        ("edge_velocity_ratio", edge_velocity_ratio),
        ("skin_friction_coefficient", skin_friction_coefficient),
        ("boundary_layer_thickness_m", boundary_layer_thickness_m),
        ("turbulence_coefficient", turbulence_coefficient),
    )
    if angular_frequency.ndim != 1 or angular_frequency.numel() == 0:
        raise ValueError("angular_frequency must be a nonempty 1-D tensor.")
    if relative_velocity.ndim != 1 or relative_velocity.numel() == 0:
        raise ValueError("relative_velocity must be a nonempty 1-D tensor.")
    surface_shape = (relative_velocity.shape[0], 2)
    for name, value in (
        ("edge_velocity_ratio", edge_velocity_ratio),
        ("skin_friction_coefficient", skin_friction_coefficient),
        ("boundary_layer_thickness_m", boundary_layer_thickness_m),
        ("turbulence_coefficient", turbulence_coefficient),
    ):
        if value.shape != surface_shape:
            raise ValueError(f"{name} must have shape {surface_shape}.")

    density_tensor = torch.as_tensor(
        density,
        dtype=angular_frequency.dtype,
        device=angular_frequency.device,
    )
    viscosity_tensor = torch.as_tensor(
        kinematic_viscosity,
        dtype=angular_frequency.dtype,
        device=angular_frequency.device,
    )
    sound_speed_tensor = torch.as_tensor(
        sound_speed,
        dtype=angular_frequency.dtype,
        device=angular_frequency.device,
    )
    convection_ratio = float(convection_speed_ratio)
    if not math.isfinite(convection_ratio) or convection_ratio <= 0.0:
        raise ValueError("convection_speed_ratio must be finite and positive.")
    if validate:
        for name, value in (
            ("angular_frequency", angular_frequency),
            ("relative_velocity", relative_velocity),
            ("edge_velocity_ratio", edge_velocity_ratio),
            ("skin_friction_coefficient", skin_friction_coefficient),
            ("boundary_layer_thickness_m", boundary_layer_thickness_m),
            ("turbulence_coefficient", turbulence_coefficient),
            ("density", density_tensor),
            ("kinematic_viscosity", viscosity_tensor),
            ("sound_speed", sound_speed_tensor),
        ):
            _require_finite_positive(name, value)

    nodes, weights = _gauss_legendre(angular_frequency, quadrature_order)
    # Wall-normal integration, with no endpoint at the logarithmic wall limit.
    delta = boundary_layer_thickness_m
    eta = 0.5 * (nodes + 1.0)
    x_2 = delta[..., None] * eta
    x_2_weights = 0.5 * delta[..., None] * weights

    edge_velocity = relative_velocity[:, None] * edge_velocity_ratio
    friction_velocity = edge_velocity * torch.sqrt(0.5 * skin_friction_coefficient)
    mixing_length = (
        _MIXING_LENGTH_LIMIT_RATIO
        * delta[..., None]
        * torch.tanh(_KAPPA * x_2 / (_MIXING_LENGTH_LIMIT_RATIO * delta[..., None]))
    )
    wake_function = 1.0 - torch.cos(torch.pi * x_2 / delta[..., None])
    log_wall = torch.log(friction_velocity[..., None] * x_2 / viscosity_tensor)
    edge_log = torch.log(friction_velocity * delta / viscosity_tensor)
    wake_amplitude = edge_velocity / friction_velocity - edge_log / _KAPPA - _C_NU_K
    profile_velocity = friction_velocity[..., None] * (
        log_wall / _KAPPA + _C_NU_K + 0.5 * wake_amplitude[..., None] * wake_function
    )
    velocity_gradient = friction_velocity[..., None] * (
        1.0 / (_KAPPA * x_2)
        + 0.5
        * wake_amplitude[..., None]
        * (torch.pi / delta[..., None])
        * torch.sin(torch.pi * x_2 / delta[..., None])
    )

    # Very small quadrature nodes can enter the formal log-law sublayer. Its
    # contribution vanishes with L, so a positive floor prevents an unphysical
    # negative convection speed without affecting the resolved integral.
    profile_velocity = torch.clamp(
        profile_velocity,
        min=torch.finfo(profile_velocity.dtype).eps * edge_velocity[..., None],
    )
    convection_velocity = convection_ratio * profile_velocity
    gaussian_width = 0.05 * convection_velocity / mixing_length
    eddy_viscosity = (mixing_length * _KAPPA).square() * torch.abs(velocity_gradient)
    turbulent_kinetic_energy = torch.abs(
        eddy_viscosity * velocity_gradient
    ) / math.sqrt(_C_MU)
    vertical_velocity_variance = (
        turbulence_coefficient[..., None] * turbulent_kinetic_energy
    )
    energy_wavenumber = (
        math.sqrt(math.pi) * _VON_KARMAN_WAVENUMBER_FACTOR / mixing_length
    )

    omega = angular_frequency[:, None, None, None]
    k_1_max = 10.0 * omega / relative_velocity[None, :, None, None]
    z_lower = -omega / gaussian_width[None, ...]
    z_upper = (convection_velocity[None, ...] * k_1_max - omega) / gaussian_width[
        None, ...
    ]
    z_lower = torch.clamp(z_lower, min=-_GAUSSIAN_LIMIT)
    z_upper = torch.clamp(z_upper, max=_GAUSSIAN_LIMIT)
    z_width = torch.clamp(z_upper - z_lower, min=0.0)
    z_midpoint = 0.5 * (z_upper + z_lower)
    z = z_midpoint[..., None] + 0.5 * z_width[..., None] * nodes
    z_weights = 0.5 * z_width[..., None] * weights

    k_1 = (
        omega[..., None] + gaussian_width[None, ..., None] * z
    ) / convection_velocity[None, ..., None]
    tiny = torch.finfo(k_1.dtype).tiny
    k_1 = torch.clamp(k_1, min=tiny)
    normalized_wavenumber = k_1 / energy_wavenumber[None, ..., None]
    normalized_squared = normalized_wavenumber.square()
    phi_22 = (
        4.0
        / (9.0 * math.pi)
        / energy_wavenumber[None, ..., None].square()
        * normalized_squared
        / (1.0 + normalized_squared).pow(7.0 / 3.0)
    )
    moving_axis_measure = torch.exp(-z.square()) / (
        convection_velocity[None, ..., None] * math.sqrt(math.pi)
    )
    wavenumber_integrand = (
        phi_22
        * torch.exp(-2.0 * k_1 * x_2[None, ..., None])
        * moving_axis_measure
        / k_1
    )
    wavenumber_integral = torch.sum(
        wavenumber_integrand * z_weights,
        dim=-1,
    )

    wall_normal_integrand = (
        mixing_length[None, ...]
        * vertical_velocity_variance[None, ...]
        * velocity_gradient[None, ...].square()
        * wavenumber_integral
    )
    spectrum = (
        4.0
        * density_tensor.square()
        * omega.squeeze(-1)
        / sound_speed_tensor
        * torch.sum(wall_normal_integrand * x_2_weights[None, ...], dim=-1)
    )
    return torch.clamp(spectrum, min=0.0).contiguous()


__all__ = [
    "boundary_layer_thickness",
    "kinematic_shape_factor",
    "tno_blade_surface_spectrum",
]
