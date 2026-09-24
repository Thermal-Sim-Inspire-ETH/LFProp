"""Tensor kernels for the improved Fischer--Bertagnolio--Madsen TNO model."""

from __future__ import annotations

import math

import numpy as np
import scipy.special
import torch

_KAPPA = 0.41
_C_NU_K = 5.5
_C_MU = 0.09
_MIXING_LENGTH_LIMIT_RATIO = 0.085
_ALPHA_LAMBDA = 0.43
_BETA_1 = 1.0
_BETA_2 = 0.74
_BETA_3 = 0.9
_DEFAULT_QUADRATURE_ORDER = 24
_GAUSSIAN_LIMIT = 8.0
_SUPPORTED_DTYPES = (torch.float32, torch.float64)

# PyTorch has no fractional-order K Bessel function. A dense logarithmic
# table keeps Fischer et al. Eq. (30) usable on both CPU and CUDA tensors.
_GAMMA_ZETA = np.geomspace(1.0e-6, 60.0, 8192)
_GAMMA_COEFFICIENT = 9.0 / (4.0 * 2.0 ** (4.0 / 3.0) * scipy.special.gamma(1.0 / 3.0))
_GAMMA_VALUES = (
    _GAMMA_COEFFICIENT
    * _GAMMA_ZETA ** (7.0 / 3.0)
    * scipy.special.kv(7.0 / 3.0, _GAMMA_ZETA)
)
_GAMMA_LOG_VALUES = np.log(_GAMMA_VALUES)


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
            raise TypeError(f"{name} must have the same dtype as {reference_name}.")
        if value.device != reference.device:
            raise ValueError(f"{name} must be on the same device as {reference_name}.")


def _require_finite_positive(name: str, value: torch.Tensor) -> None:
    if not bool(torch.all(torch.isfinite(value)).item()):
        raise ValueError(f"{name} must contain only finite values.")
    if not bool(torch.all(value > 0.0).item()):
        raise ValueError(f"{name} must be strictly positive.")


def _gauss_legendre(
    reference: torch.Tensor,
    order: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if order < 4:
        raise ValueError("quadrature_order must be at least four.")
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
            shape_factor, edge_mach_number
        )
    except RuntimeError as error:
        raise ValueError("Inputs must be broadcast-compatible.") from error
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
    r"""Estimate ``delta_99`` using the Drela--Giles integral relation."""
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
        if not bool(torch.all(torch.isfinite(h_k)).item()) or not bool(
            torch.all(h_k > 1.0).item()
        ):
            raise ValueError("kinematic shape factor must be finite and above one.")
    return momentum_thickness * (3.15 + 1.72 / (h_k - 1.0)) + displacement_thickness


def vertical_velocity_correlation(zeta: torch.Tensor) -> torch.Tensor:
    r"""Return Fischer et al. Eq. (30), ``gamma_22^a(zeta)``."""
    if not isinstance(zeta, torch.Tensor) or zeta.dtype not in _SUPPORTED_DTYPES:
        raise TypeError("zeta must be a float32 or float64 torch.Tensor.")
    if bool(torch.any(zeta < 0.0).item()):
        raise ValueError("zeta must be non-negative.")
    grid = torch.as_tensor(_GAMMA_ZETA, dtype=zeta.dtype, device=zeta.device)
    log_values = torch.as_tensor(
        _GAMMA_LOG_VALUES, dtype=zeta.dtype, device=zeta.device
    )
    safe = torch.clamp(zeta, min=grid[0], max=grid[-1])
    log_grid = torch.log(grid)
    query = torch.log(safe)
    upper = torch.searchsorted(log_grid, query).clamp(1, grid.numel() - 1)
    lower = upper - 1
    fraction = (query - log_grid[lower]) / (log_grid[upper] - log_grid[lower])
    interpolated = torch.exp(
        log_values[lower] + fraction * (log_values[upper] - log_values[lower])
    )
    return torch.where(
        zeta < grid[0],
        torch.ones_like(zeta),
        torch.where(zeta >= grid[-1], torch.zeros_like(zeta), interpolated),
    )


def tno_blade_surface_spectrum(
    angular_frequency: torch.Tensor,
    relative_velocity: torch.Tensor,
    edge_velocity_ratio: torch.Tensor,
    skin_friction_coefficient: torch.Tensor,
    boundary_layer_thickness_m: torch.Tensor,
    *,
    density: float | torch.Tensor,
    kinematic_viscosity: float | torch.Tensor,
    sound_speed: float | torch.Tensor,
    convection_speed_ratio: float = 1.0,
    quadrature_order: int = _DEFAULT_QUADRATURE_ORDER,
    validate: bool = False,
) -> torch.Tensor:
    r"""Evaluate the improved M2I TNO strip-source spectrum.

    Fischer, Bertagnolio, and Madsen Eqs. (27)--(33) are evaluated without
    Blake's thin-layer delta-function approximation. Integral boundary-layer
    data are expanded into equilibrium profiles because LFProp does not run a
    RANS turbulence model.
    """
    _validate_same_tensor_contract(
        ("angular_frequency", angular_frequency),
        ("relative_velocity", relative_velocity),
        ("edge_velocity_ratio", edge_velocity_ratio),
        ("skin_friction_coefficient", skin_friction_coefficient),
        ("boundary_layer_thickness_m", boundary_layer_thickness_m),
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
    ):
        if value.shape != surface_shape:
            raise ValueError(f"{name} must have shape {surface_shape}.")

    density_tensor = torch.as_tensor(
        density, dtype=angular_frequency.dtype, device=angular_frequency.device
    )
    viscosity_tensor = torch.as_tensor(
        kinematic_viscosity,
        dtype=angular_frequency.dtype,
        device=angular_frequency.device,
    )
    sound_speed_tensor = torch.as_tensor(
        sound_speed, dtype=angular_frequency.dtype, device=angular_frequency.device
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
            ("density", density_tensor),
            ("kinematic_viscosity", viscosity_tensor),
            ("sound_speed", sound_speed_tensor),
        ):
            _require_finite_positive(name, value)

    nodes, weights = _gauss_legendre(angular_frequency, quadrature_order)
    delta = boundary_layer_thickness_m
    eta = 0.5 * (nodes + 1.0)
    y = delta[..., None] * eta
    y_weight = 0.5 * delta[..., None] * weights

    edge_velocity = relative_velocity[:, None] * edge_velocity_ratio
    friction_velocity = edge_velocity * torch.sqrt(0.5 * skin_friction_coefficient)
    mixing_length = (
        _MIXING_LENGTH_LIMIT_RATIO
        * delta[..., None]
        * torch.tanh(_KAPPA * y / (_MIXING_LENGTH_LIMIT_RATIO * delta[..., None]))
    )
    wake = 1.0 - torch.cos(torch.pi * y / delta[..., None])
    wake_amplitude = (
        edge_velocity / friction_velocity
        - torch.log(friction_velocity * delta / viscosity_tensor) / _KAPPA
        - _C_NU_K
    )
    velocity = friction_velocity[..., None] * (
        torch.log(friction_velocity[..., None] * y / viscosity_tensor) / _KAPPA
        + _C_NU_K
        + 0.5 * wake_amplitude[..., None] * wake
    )
    gradient = friction_velocity[..., None] * (
        1.0 / (_KAPPA * y)
        + 0.5
        * wake_amplitude[..., None]
        * torch.pi
        / delta[..., None]
        * torch.sin(torch.pi * y / delta[..., None])
    )
    velocity = torch.clamp(
        velocity,
        min=torch.finfo(velocity.dtype).eps * edge_velocity[..., None],
    )

    # Equilibrium mixing-length closure supplies the k and epsilon profiles
    # that M2I normally receives from RANS.
    eddy_viscosity = mixing_length.square() * torch.abs(gradient)
    kinetic_energy = torch.abs(eddy_viscosity * gradient) / math.sqrt(_C_MU)
    vertical_variance = (4.0 / 9.0) * kinetic_energy
    dissipation = (
        _C_MU**0.75
        * torch.clamp(kinetic_energy, min=torch.finfo(kinetic_energy.dtype).tiny).pow(
            1.5
        )
        / mixing_length
    )
    length_scale = _ALPHA_LAMBDA * kinetic_energy.pow(1.5) / dissipation
    convection_velocity = convection_ratio * velocity

    y_i = y[..., :, None]
    y_j = y[..., None, :]
    pair_weight = y_weight[..., :, None] * y_weight[..., None, :]
    gradient_pair = gradient[..., :, None] * gradient[..., None, :]
    variance_pair = torch.sqrt(
        vertical_variance[..., :, None] * vertical_variance[..., None, :]
    )
    lambda_pair = torch.sqrt(length_scale[..., :, None] * length_scale[..., None, :])
    convection_pair = 0.5 * (
        convection_velocity[..., :, None] + convection_velocity[..., None, :]
    )
    gaussian_width = 0.05 * convection_pair / lambda_pair

    spectra: list[torch.Tensor] = []
    for omega_value in angular_frequency:
        k_1_max = 10.0 * omega_value / relative_velocity[:, None, None, None]
        z_lower = torch.clamp(-omega_value / gaussian_width, min=-_GAUSSIAN_LIMIT)
        z_upper = torch.clamp(
            (convection_pair * k_1_max - omega_value) / gaussian_width,
            max=_GAUSSIAN_LIMIT,
        )
        z_width = torch.clamp(z_upper - z_lower, min=0.0)
        z_midpoint = 0.5 * (z_upper + z_lower)
        z = z_midpoint[..., None] + 0.5 * z_width[..., None] * nodes
        z_weight = 0.5 * z_width[..., None] * weights
        k_1 = (omega_value + gaussian_width[..., None] * z) / convection_pair[..., None]
        k_1 = torch.clamp(k_1, min=torch.finfo(k_1.dtype).tiny)

        eta_1 = _BETA_1 * lambda_pair[..., None] * k_1
        phi_22 = (
            4.0
            / (9.0 * math.pi)
            * lambda_pair[..., None].square()
            * _BETA_1
            * _BETA_3
            * eta_1.square()
            / (1.0 + eta_1.square()).pow(7.0 / 3.0)
        )
        zeta = (
            torch.abs(y_i - y_j)[..., None]
            / (_BETA_2 * lambda_pair[..., None])
            * torch.sqrt(1.0 + eta_1.square())
        )
        gamma_22 = vertical_velocity_correlation(zeta)
        moving_axis_measure = torch.exp(-z.square()) / (
            convection_pair[..., None] * math.sqrt(math.pi)
        )
        integrand = (
            phi_22
            * gamma_22
            * torch.exp(-k_1 * (y_i + y_j)[..., None])
            * moving_axis_measure
            * (omega_value / (sound_speed_tensor * k_1))
        )
        k_1_integral = torch.sum(integrand * z_weight, dim=-1)
        spectrum = (
            4.0
            * density_tensor.square()
            * torch.sum(
                gradient_pair * variance_pair * k_1_integral * pair_weight,
                dim=(-1, -2),
            )
        )
        spectra.append(torch.clamp(spectrum, min=0.0))
    return torch.stack(spectra, dim=0).contiguous()


__all__ = [
    "boundary_layer_thickness",
    "kinematic_shape_factor",
    "tno_blade_surface_spectrum",
    "vertical_velocity_correlation",
]
