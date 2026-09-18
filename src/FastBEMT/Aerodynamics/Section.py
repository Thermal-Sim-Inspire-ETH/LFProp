"""Blade-element momentum section solver."""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final, Literal

import aerosandbox as asb
import numpy as np
import numpy.typing as npt
import scipy.optimize

from ..Utils.Environment import Environment

BoundaryLayerSide = Literal["upper", "lower"]

NEURALFOIL_CF_STATIONS: Final[tuple[int, ...]] = (27, 28, 29, 30, 31)
"""NeuralFoil stations used for the near-trailing-edge skin-friction fit."""

NEURALFOIL_CF_FIT_START_X_OVER_C: Final[float] = 0.859375
"""First chordwise station used by the skin-friction fit."""

NEURALFOIL_TE_X_OVER_C: Final[float] = 0.984375
"""Chordwise location of NeuralFoil's final boundary-layer station."""

_CF_DERIVATIVE_WEIGHTS: Final[npt.NDArray[np.float64]] = np.asarray(
    (416.0 / 35.0, -432.0 / 35.0, -128.0 / 7.0, -208.0 / 35.0, 864.0 / 35.0),
    dtype=np.float64,
)
_CF_DERIVATIVE_WEIGHTS.setflags(write=False)


@dataclass(frozen=True, slots=True)
class NeuralFoilConfig:
    """Configuration shared by all NeuralFoil queries in a BEMT solve.

    The defaults preserve the previous FastBEMT behavior: the ``xxxlarge``
    model, natural transition with an amplification factor of nine, and no
    forced transition ahead of the trailing edge.
    """

    model_size: str = "xxxlarge"
    n_crit: float = 9.0
    xtr_upper: float = 1.0
    xtr_lower: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.model_size, str) or not self.model_size.strip():
            raise ValueError("model_size must be a non-empty string.")
        if not np.isfinite(self.n_crit) or self.n_crit <= 0.0:
            raise ValueError("n_crit must be finite and positive.")
        for name, value in (
            ("xtr_upper", self.xtr_upper),
            ("xtr_lower", self.xtr_lower),
        ):
            if not np.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be finite and between 0 and 1.")


@dataclass(frozen=True, slots=True)
class BoundaryLayerSideState:
    """Near-trailing-edge boundary-layer state for one airfoil surface."""

    momentum_thickness: float
    displacement_thickness: float
    shape_factor: float
    edge_velocity_ratio: float
    skin_friction_coefficient: float
    transition_x_over_c: float


@dataclass(frozen=True, slots=True)
class BoundaryLayerState:
    """NeuralFoil boundary-layer state for both airfoil surfaces."""

    upper: BoundaryLayerSideState
    lower: BoundaryLayerSideState
    analysis_confidence: float


@dataclass(frozen=True, slots=True)
class SectionSolution:
    """Converged aerodynamic and boundary-layer state for one section."""

    inflow_angle: float
    section_thrust: float
    section_torque: float
    angle_of_attack: float
    induced_velocity: float
    tangential_induction_factor: float
    normal_force_coefficient: float
    tangential_force_coefficient: float
    prandtl_loss_factor: float
    relative_velocity: float
    reynolds_number: float
    mach_number: float
    boundary_layer: BoundaryLayerState


@dataclass(frozen=True, slots=True)
class _CoefficientTable:
    alpha: npt.NDArray[np.float64]
    lift_coefficient: npt.NDArray[np.float64]
    drag_coefficient: npt.NDArray[np.float64]


def derive_trailing_edge_skin_friction(
    momentum_thickness_over_chord: npt.ArrayLike,
    edge_velocity_ratio: npt.ArrayLike,
    shape_factor: float,
) -> float:
    """Derive signed near-TE skin friction from five NeuralFoil stations.

    A quadratic least-squares fit is applied over stations 27 through 31 and
    differentiated at station 31. ``edge_velocity_ratio`` must already use a
    positive chordwise convention. Negative skin friction is intentionally
    retained because it indicates reversed or separated wall flow.
    """
    theta = np.asarray(momentum_thickness_over_chord, dtype=np.float64)
    edge_speed = np.asarray(edge_velocity_ratio, dtype=np.float64)
    expected_shape = (len(NEURALFOIL_CF_STATIONS),)
    if theta.shape != expected_shape or edge_speed.shape != expected_shape:
        raise ValueError(
            "momentum thickness and edge velocity must each contain the "
            f"{len(NEURALFOIL_CF_STATIONS)} trailing-edge stations."
        )
    if (
        not np.isfinite(shape_factor)
        or not np.all(np.isfinite(theta))
        or not np.all(np.isfinite(edge_speed))
        or np.any(theta <= 0.0)
        or np.any(edge_speed <= 0.0)
    ):
        return np.nan

    theta_derivative = float(_CF_DERIVATIVE_WEIGHTS @ theta)
    log_edge_speed_derivative = float(_CF_DERIVATIVE_WEIGHTS @ np.log(edge_speed))
    return float(
        2.0
        * (
            theta_derivative
            + (shape_factor + 2.0) * theta[-1] * log_edge_speed_derivative
        )
    )


class SectionForces:
    """Solve BEMT forces for one radial blade section."""

    def __init__(
        self,
        airfoil: asb.Airfoil,
        r: float,
        dr: float,
        chord: float,
        theta: float,
        environment: Environment,
        omega: float,
        tip_radius: float,
        hub_radius: float,
        n_blades: int,
        neuralfoil_config: NeuralFoilConfig | None = None,
    ) -> None:
        self.airfoil = airfoil
        self.r = r
        self.dr = dr
        self.chord = chord
        self.theta = theta
        self.environment = environment
        self.omega = omega
        self.tip_radius = tip_radius
        self.hub_radius = hub_radius
        self.n_blades = n_blades
        self.neuralfoil_config = neuralfoil_config or NeuralFoilConfig()
        self._tables: dict[tuple[float, float, str], _CoefficientTable] = {}
        self.v_inf = 0.0
        self.re = np.nan
        self.ma = np.nan
        self.delta_star_upper = np.nan
        self.delta_star_lower = np.nan
        self.boundary_layer_state: BoundaryLayerState | None = None
        self._build_prandtl_loss_table()

    @property
    def sigma(self) -> float:
        """Local solidity ratio."""
        return self.n_blades * self.chord / (2.0 * np.pi * self.r)

    def _build_prandtl_loss_table(self) -> None:
        """Precompute combined tip and hub Prandtl loss factors."""
        self._phi_grid = np.linspace(np.radians(-89.9), np.radians(89.9), 401)
        sin_phi = np.maximum(np.abs(np.sin(self._phi_grid)), np.finfo(float).eps)
        denominator = 2.0 * self.r * sin_phi
        f_tip = self.n_blades * (self.tip_radius - self.r) / denominator
        f_hub = self.n_blades * (self.r - self.hub_radius) / denominator
        self._f_grid = (
            2.0
            * np.arccos(np.exp(-np.clip(f_tip, 0.0, 500.0)))
            / np.pi
            * 2.0
            * np.arccos(np.exp(-np.clip(f_hub, 0.0, 500.0)))
            / np.pi
        )

    def prandtl_loss(self, phi: float) -> float:
        """Interpolate the combined tip-hub Prandtl loss factor."""
        return float(np.interp(phi, self._phi_grid, self._f_grid))

    def airfoil_coefficients(
        self,
        alpha: float,
        reynolds_number: float,
        mach_number: float,
        model_size: str | None = None,
    ) -> tuple[float, float]:
        """Return lift and drag coefficients, using cached NeuralFoil tables."""
        reynolds_bin = round(reynolds_number, -3)
        mach_bin = round(mach_number, 0)
        selected_model_size = model_size or self.neuralfoil_config.model_size
        key = (reynolds_bin, mach_bin, selected_model_size)

        if key not in self._tables:
            alpha_grid = np.linspace(-20.0, 40.0, 121)
            output = self._query_neuralfoil(
                alpha=alpha_grid,
                Re=reynolds_bin,
                mach=mach_bin,
                model_size=selected_model_size,
            )
            self._tables[key] = _CoefficientTable(
                alpha=np.asarray(alpha_grid, dtype=np.float64),
                lift_coefficient=np.asarray(output["CL"], dtype=np.float64),
                drag_coefficient=np.asarray(output["CD"], dtype=np.float64),
            )

        table = self._tables[key]
        c_l = float(np.interp(alpha, table.alpha, table.lift_coefficient))
        c_d = float(np.interp(alpha, table.alpha, table.drag_coefficient))

        if np.isnan(c_l) or np.isnan(c_d):
            output = self._query_neuralfoil(
                alpha=alpha,
                Re=reynolds_number,
                mach=mach_number,
                model_size=selected_model_size,
            )
            c_l = self._output_scalar(output, "CL")
            c_d = self._output_scalar(output, "CD")
        return c_l, c_d

    def boundary_layer_characteristics(
        self,
        alpha: float,
        reynolds_number: float,
        mach_number: float,
    ) -> BoundaryLayerState:
        """Query the exact converged NeuralFoil boundary-layer state."""
        output = self._query_neuralfoil(
            alpha=alpha,
            Re=reynolds_number,
            mach=mach_number,
        )
        state = BoundaryLayerState(
            upper=self._extract_boundary_layer_side(output, "upper"),
            lower=self._extract_boundary_layer_side(output, "lower"),
            analysis_confidence=self._output_scalar(
                output,
                "analysis_confidence",
            ),
        )
        self.boundary_layer_state = state
        self.delta_star_upper = state.upper.displacement_thickness
        self.delta_star_lower = state.lower.displacement_thickness
        return state

    def _query_neuralfoil(
        self,
        *,
        alpha: float | npt.NDArray[np.float64],
        Re: float,
        mach: float,
        model_size: str | None = None,
    ) -> Mapping[str, npt.ArrayLike]:
        """Evaluate NeuralFoil with the section's shared configuration."""
        config = self.neuralfoil_config
        return asb.Airfoil.get_aero_from_neuralfoil(
            self.airfoil,
            alpha=alpha,
            Re=Re,
            mach=mach,
            n_crit=config.n_crit,
            xtr_upper=config.xtr_upper,
            xtr_lower=config.xtr_lower,
            model_size=model_size or config.model_size,
        )

    def _extract_boundary_layer_side(
        self,
        output: Mapping[str, npt.ArrayLike],
        side: BoundaryLayerSide,
    ) -> BoundaryLayerSideState:
        """Convert one NeuralFoil surface to dimensional near-TE values."""
        theta_over_chord = np.asarray(
            [
                self._output_scalar(output, f"{side}_bl_theta_{station}")
                for station in NEURALFOIL_CF_STATIONS
            ],
            dtype=np.float64,
        )
        raw_edge_velocity_ratio = np.asarray(
            [
                self._output_scalar(
                    output,
                    f"{side}_bl_ue/vinf_{station}",
                )
                for station in NEURALFOIL_CF_STATIONS
            ],
            dtype=np.float64,
        )
        orientation = 1.0 if side == "upper" else -1.0
        edge_velocity_ratio = orientation * raw_edge_velocity_ratio
        shape_factor = self._output_scalar(output, f"{side}_bl_H_31")
        transition_key = "Top_Xtr" if side == "upper" else "Bot_Xtr"
        momentum_thickness = float(theta_over_chord[-1] * self.chord)
        return BoundaryLayerSideState(
            momentum_thickness=momentum_thickness,
            displacement_thickness=float(shape_factor * momentum_thickness),
            shape_factor=shape_factor,
            edge_velocity_ratio=float(edge_velocity_ratio[-1]),
            skin_friction_coefficient=derive_trailing_edge_skin_friction(
                theta_over_chord,
                edge_velocity_ratio,
                shape_factor,
            ),
            transition_x_over_c=self._output_scalar(
                output,
                transition_key,
            ),
        )

    @staticmethod
    def _output_scalar(
        output: Mapping[str, npt.ArrayLike],
        key: str,
    ) -> float:
        """Return one scalar from a scalar or one-case NeuralFoil output."""
        value = np.asarray(output[key], dtype=np.float64)
        if value.size != 1:
            raise ValueError(f"Expected one NeuralFoil value for {key}.")
        return float(value.item())

    def section_parameters(self, phi: float) -> tuple[float, ...]:
        """Return aerodynamic state for an inflow angle."""
        alpha = np.degrees(self.theta - phi)
        c_l, c_d = self.airfoil_coefficients(alpha, self.re, self.ma)

        cos_phi = np.cos(phi)
        sin_phi = np.sin(phi)
        normal_force_coefficient = c_l * cos_phi - c_d * sin_phi
        tangential_force_coefficient = c_l * sin_phi + c_d * cos_phi
        prandtl_loss_factor = self.prandtl_loss(phi)
        axial_induction_term = (
            self.sigma
            * normal_force_coefficient
            / (4.0 * prandtl_loss_factor * sin_phi * cos_phi)
        )
        tangential_induction_term = (
            self.sigma
            * tangential_force_coefficient
            / (4.0 * prandtl_loss_factor * sin_phi * cos_phi)
        )

        induced_velocity = (
            self.omega
            * self.r
            * axial_induction_term
            / (1.0 + tangential_induction_term)
        )
        tangential_induction_factor = tangential_induction_term / (
            1.0 + tangential_induction_term
        )
        axial_velocity = self.v_inf + induced_velocity
        tangential_velocity = self.omega * self.r * (1.0 - tangential_induction_factor)
        relative_velocity = np.sqrt(axial_velocity**2 + tangential_velocity**2)
        return (
            alpha,
            c_l,
            c_d,
            prandtl_loss_factor,
            induced_velocity,
            tangential_induction_factor,
            relative_velocity,
            normal_force_coefficient,
            tangential_force_coefficient,
            axial_velocity,
            tangential_velocity,
        )

    def residual_function(self, phi: float) -> float:
        """Momentum equation residual."""
        *_, v_a, v_t = self.section_parameters(phi)
        return float(np.tan(phi) - v_a / v_t)

    def solve(
        self,
        v_inf: float,
        prev_phi: float | None = None,
    ) -> SectionSolution:
        """Solve this section for the current operating point."""
        self.v_inf = v_inf
        local_velocity = np.sqrt(self.v_inf**2 + (self.omega * self.r) ** 2)
        self.ma = local_velocity / self.environment.a_inf
        self.re = (
            self.environment.rho * local_velocity * self.chord / self.environment.mu
        )

        bracket = self._initial_phi_bracket(prev_phi)
        try:
            result = scipy.optimize.root_scalar(
                self.residual_function,
                method="brentq",
                xtol=1e-4,
                bracket=bracket,
            )
        except ValueError:
            result = scipy.optimize.root_scalar(
                self.residual_function,
                method="newton",
                xtol=1e-4,
                x0=np.mean(bracket),
            )
        if result.converged:
            phi = float(result.root)
        else:
            warnings.warn(
                f"Root finding did not converge at r = {self.r}",
                RuntimeWarning,
                stacklevel=2,
            )
            phi = prev_phi if prev_phi is not None else float(np.mean(bracket))
        (
            alpha,
            _,
            _,
            prandtl_loss_factor,
            induced_velocity,
            tangential_induction_factor,
            relative_velocity,
            normal_force_coefficient,
            tangential_force_coefficient,
            _,
            _,
        ) = self.section_parameters(phi)

        self.re = (
            self.environment.rho * relative_velocity * self.chord / self.environment.mu
        )
        self.ma = relative_velocity / self.environment.a_inf
        boundary_layer = self.boundary_layer_characteristics(
            alpha,
            self.re,
            self.ma,
        )
        section_thrust = (
            self.sigma
            * np.pi
            * self.environment.rho
            * relative_velocity**2
            * normal_force_coefficient
            * self.r
            * self.dr
        )
        section_torque = (
            self.sigma
            * np.pi
            * self.environment.rho
            * relative_velocity**2
            * tangential_force_coefficient
            * self.r**2
            * self.dr
        )

        return SectionSolution(
            inflow_angle=phi,
            section_thrust=float(section_thrust),
            section_torque=float(section_torque),
            angle_of_attack=float(alpha),
            induced_velocity=float(induced_velocity),
            tangential_induction_factor=float(tangential_induction_factor),
            normal_force_coefficient=float(normal_force_coefficient),
            tangential_force_coefficient=float(tangential_force_coefficient),
            prandtl_loss_factor=float(prandtl_loss_factor),
            relative_velocity=float(relative_velocity),
            reynolds_number=float(self.re),
            mach_number=float(self.ma),
            boundary_layer=boundary_layer,
        )

    def _initial_phi_bracket(self, prev_phi: float | None) -> list[float]:
        residual_at_zero = self.residual_function(1.0e-6)
        if residual_at_zero > 0.0:
            phi_min = np.radians(-89.9)
            phi_max = np.radians(-0.1)
        else:
            phi_min = np.radians(0.1)
            phi_max = np.radians(89.9)

        if prev_phi is None:
            return [phi_min, phi_max]

        center = np.clip(prev_phi, phi_min, phi_max)
        delta = np.radians(1.0)
        while True:
            lower = max(phi_min, center - delta)
            upper = min(phi_max, center + delta)
            f_lower = self._safe_residual(lower)
            f_upper = self._safe_residual(upper)

            if np.isfinite(f_lower) and np.isfinite(f_upper) and f_lower * f_upper < 0:
                return [lower, upper]
            if lower <= phi_min or upper >= phi_max:
                return [phi_min, phi_max]
            delta *= 2.0

    def _safe_residual(self, phi: float) -> float:
        try:
            return self.residual_function(phi)
        except Exception:
            return np.nan
