"""Blade-element momentum section solver."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final, Literal

import aerosandbox as asb
import numpy as np
import numpy.typing as npt
import scipy.optimize

from ._aerodynamic_cache import SectionAerodynamicCache
from ._bemt_physics import induction_state
from .angles import wrap_degrees, wrap_radians
from .environment import Environment

BoundaryLayerSide = Literal["upper", "lower"]

NEURALFOIL_CF_STATIONS: Final[tuple[int, ...]] = (27, 28, 29, 30, 31)
"""NeuralFoil stations used for the near-trailing-edge skin-friction fit."""

NEURALFOIL_CF_FIT_START_X_OVER_C: Final[float] = 0.859375
"""First chordwise station used by the skin-friction fit."""

NEURALFOIL_TE_X_OVER_C: Final[float] = 0.984375
"""Chordwise location of NeuralFoil's final boundary-layer station."""

INFLOW_ROOT_SCAN_POINTS: Final[int] = 361
"""Number of samples used to locate all physical BEMT inflow roots."""

INFLOW_STABILITY_STEP_RAD: Final[float] = np.radians(0.01)
"""Finite-difference step used by the fixed-point stability test."""

"""Confidence difference below which radial continuity breaks a tie."""

_CF_DERIVATIVE_WEIGHTS: Final[npt.NDArray[np.float64]] = np.asarray(
    (416.0 / 35.0, -432.0 / 35.0, -128.0 / 7.0, -208.0 / 35.0, 864.0 / 35.0),
    dtype=np.float64,
)
_CF_DERIVATIVE_WEIGHTS.setflags(write=False)


@dataclass(frozen=True, slots=True)
class NeuralFoilConfig:
    """Configuration shared by all NeuralFoil queries in a BEMT solve.

    The defaults preserve the previous solver behavior: the ``xxxlarge``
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
class SectionCorrectionConfig:
    """Optional 3-D and compressibility corrections for section polars.

    Corrections are off by default to preserve the existing steady BEMT
    results. Prandtl tip and hub losses are already part of the base solver.
    """

    rotational_augmentation: bool = False
    radial_flow_correction: bool = False
    compressibility: bool = False

    def __post_init__(self) -> None:
        for name in (
            "rotational_augmentation",
            "radial_flow_correction",
            "compressibility",
        ):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a bool.")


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
    section_pitching_moment: float
    angle_of_attack: float
    lift_coefficient: float
    drag_coefficient: float
    induced_velocity: float
    tangential_induction_factor: float
    normal_force_coefficient: float
    tangential_force_coefficient: float
    pitching_moment_coefficient: float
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
    pitching_moment_coefficient: npt.NDArray[np.float64]
    analysis_confidence: npt.NDArray[np.float64]


def derive_trailing_edge_skin_friction(
    momentum_thickness_over_chord: npt.ArrayLike,
    edge_velocity_ratio: npt.ArrayLike,
    shape_factor: float,
    edge_mach_number: float = 0.0,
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
        or not np.isfinite(edge_mach_number)
        or edge_mach_number < 0.0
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
            + (shape_factor + 2.0 - edge_mach_number**2)
            * theta[-1]
            * log_edge_speed_derivative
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
        correction_config: SectionCorrectionConfig | None = None,
        fast_root: bool = False,
        radial_velocity: float = 0.0,
        aerodynamic_cache: SectionAerodynamicCache | None = None,
    ) -> None:
        self.airfoil = airfoil
        self.r = r
        self.dr = dr
        self.chord = chord
        self.theta = float(wrap_radians(theta))
        self.environment = environment
        self.omega = omega
        self.tip_radius = tip_radius
        self.hub_radius = hub_radius
        self.n_blades = n_blades
        self.neuralfoil_config = neuralfoil_config or NeuralFoilConfig()
        self.correction_config = correction_config or SectionCorrectionConfig()
        self.fast_root = bool(fast_root)
        self.radial_velocity = float(radial_velocity)
        self._aerodynamic_cache = aerodynamic_cache
        self._tables: dict[tuple[float, float, str], _CoefficientTable] = (
            {}
            if aerodynamic_cache is None
            else aerodynamic_cache.coefficient_tables(self.neuralfoil_config)
        )
        self.v_inf = 0.0
        self.re = np.nan
        self.ma = np.nan
        self.delta_star_upper = np.nan
        self.delta_star_lower = np.nan
        self.pitching_moment_coefficient = np.nan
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
        return float(np.interp(wrap_radians(phi), self._phi_grid, self._f_grid))

    def airfoil_coefficients(
        self,
        alpha: float,
        reynolds_number: float,
        mach_number: float,
        model_size: str | None = None,
    ) -> tuple[float, float, float]:
        """Return lift, drag, and pitching-moment coefficients."""
        alpha = float(wrap_degrees(alpha))
        table = self._coefficient_table(
            reynolds_number,
            mach_number,
            model_size=model_size,
        )
        c_l = float(np.interp(alpha, table.alpha, table.lift_coefficient))
        c_d = float(np.interp(alpha, table.alpha, table.drag_coefficient))
        c_m = float(np.interp(alpha, table.alpha, table.pitching_moment_coefficient))

        if np.isnan(c_l) or np.isnan(c_d) or np.isnan(c_m):
            output = self._query_neuralfoil(
                alpha=alpha,
                Re=reynolds_number,
                mach=mach_number,
                model_size=model_size,
            )
            c_l = self._output_scalar(output, "CL")
            c_d = self._output_scalar(output, "CD")
            c_m = self._output_scalar(output, "CM")
        return c_l, c_d, c_m

    def _coefficient_table_key(self, reynolds_number, mach_number, model_size=None):
        """Use the same operating-state bins for table queries and cache probes."""
        return (
            round(reynolds_number, -3),
            round(mach_number, 2),
            model_size or self.neuralfoil_config.model_size,
        )

    def _coefficient_table(
        self,
        reynolds_number: float,
        mach_number: float,
        *,
        model_size: str | None = None,
    ) -> _CoefficientTable:
        """Return the cached NeuralFoil polar used by the BEMT residual."""
        key = self._coefficient_table_key(reynolds_number, mach_number, model_size)
        reynolds_bin, mach_bin, selected_model_size = key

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
                pitching_moment_coefficient=np.asarray(
                    output["CM"],
                    dtype=np.float64,
                ),
                analysis_confidence=np.asarray(
                    output["analysis_confidence"],
                    dtype=np.float64,
                ),
            )
        return self._tables[key]

    def _preload_coefficient_tables(self, operating_states):
        """Batch missing polars for this airfoil without changing cache bins.

        Three polars amortize NeuralFoil dispatch without the memory/BLAS cost
        observed with larger batches. Boundary-layer queries remain exact.
        """
        keys = list(
            dict.fromkeys(
                self._coefficient_table_key(reynolds, mach)
                for reynolds, mach in operating_states
            )
        )
        missing = [key for key in keys if key not in self._tables]
        alpha = np.linspace(-20.0, 40.0, 121)
        for start in range(0, len(missing), 3):
            batch = missing[start : start + 3]
            if len(batch) == 1:
                self._coefficient_table(*batch[0][:2], model_size=batch[0][2])
                continue
            output = self._query_neuralfoil(
                alpha=np.tile(alpha, len(batch)),
                Re=np.repeat([key[0] for key in batch], len(alpha)),
                mach=np.repeat([key[1] for key in batch], len(alpha)),
                model_size=batch[0][2],
            )
            fields = {
                name: np.asarray(output[name], dtype=np.float64).reshape(
                    len(batch), len(alpha)
                )
                for name in ("CL", "CD", "CM", "analysis_confidence")
            }
            for index, key in enumerate(batch):
                self._tables[key] = _CoefficientTable(
                    alpha=alpha.copy(),
                    lift_coefficient=fields["CL"][index].copy(),
                    drag_coefficient=fields["CD"][index].copy(),
                    pitching_moment_coefficient=fields["CM"][index].copy(),
                    analysis_confidence=fields["analysis_confidence"][index].copy(),
                )

    def boundary_layer_characteristics(
        self,
        alpha: float,
        reynolds_number: float,
        mach_number: float,
    ) -> BoundaryLayerState:
        """Query the exact converged NeuralFoil boundary-layer state."""
        key = (alpha, reynolds_number, mach_number)
        precomputed = getattr(self, "_precomputed_boundary_layer", None)
        if precomputed is not None and precomputed[0] == key:
            output = precomputed[1]
            self._precomputed_boundary_layer = None
        else:
            output = self._query_neuralfoil(
                alpha=alpha,
                Re=reynolds_number,
                mach=mach_number,
            )
        self._last_boundary_layer_output = output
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
        self.pitching_moment_coefficient = self._output_scalar(output, "CM")
        return state

    def _query_neuralfoil(
        self,
        *,
        alpha: float | npt.NDArray[np.float64],
        Re: float | npt.NDArray[np.float64],
        mach: float | npt.NDArray[np.float64],
        model_size: str | None = None,
    ) -> Mapping[str, npt.ArrayLike]:
        """Evaluate NeuralFoil with the section's shared configuration."""
        config = self.neuralfoil_config
        query = (
            self.airfoil.get_aero_from_neuralfoil
            if self._aerodynamic_cache is None
            else self._aerodynamic_cache.query
        )
        return query(
            alpha=wrap_degrees(alpha),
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
                edge_mach_number=self.ma * edge_velocity_ratio[-1],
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

    def apply_coefficient_corrections(
        self,
        alpha: float,
        lift_coefficient: float,
        drag_coefficient: float,
        *,
        normal_speed: float | None = None,
    ) -> tuple[float, float]:
        """Apply configured corrections to an uncorrected 2-D polar sample."""
        alpha = float(wrap_degrees(alpha))
        c_l = float(lift_coefficient)
        c_d = float(drag_coefficient)
        if self.correction_config.rotational_augmentation:
            table = self._coefficient_table(self.re, self.ma)
            alpha_zero = float(table.alpha[np.argmin(np.abs(table.lift_coefficient))])
            cl_alpha = float(
                np.interp(alpha_zero + 1.0, table.alpha, table.lift_coefficient)
                - np.interp(alpha_zero - 1.0, table.alpha, table.lift_coefficient)
            ) / np.radians(2.0)
            attached_lift = cl_alpha * np.radians(alpha - alpha_zero)
            alpha_abs = abs(alpha)
            if alpha_abs <= 30.0:
                blend = 1.0
            elif alpha_abs < 60.0:
                blend = 0.5 * (1.0 + np.cos(np.radians(6.0 * alpha_abs - 180.0)))
            else:
                blend = 0.0
            lambda_r = (
                self.omega
                * self.r
                / max(abs(self.v_inf), 1e-3 * self.omega * self.tip_radius)
            )
            correction = (
                3.1
                * lambda_r**2
                / (1.0 + lambda_r**2)
                * blend
                * (self.chord / self.r) ** 2
            )
            c_l += correction * (attached_lift - c_l)

        if self.correction_config.compressibility:
            # Prandtl-Glauert is an optional correction for incompressible
            # polars. Do not combine it with Mach-resolved input polars.
            beta = max(np.sqrt(max(1.0 - self.ma**2, 0.0)), np.sqrt(1.0 - 0.9**2))
            c_l /= beta
            c_d /= beta

        if self.correction_config.radial_flow_correction:
            flow_speed = (
                np.hypot(self.v_inf, self.omega * self.r)
                if normal_speed is None
                else normal_speed
            )
            flow_speed = max(float(flow_speed), 1e-9)
            c_d *= np.sqrt(1.0 + (self.radial_velocity / flow_speed) ** 2)

        return float(c_l), float(c_d)

    def section_parameters(self, phi: float) -> tuple[float, ...]:
        """Return aerodynamic state for an inflow angle."""
        phi = float(wrap_radians(phi))
        alpha = float(wrap_degrees(np.degrees(self.theta - phi)))
        c_l, c_d, _ = self.airfoil_coefficients(alpha, self.re, self.ma)
        c_l, c_d = self.apply_coefficient_corrections(alpha, c_l, c_d)

        prandtl_loss_factor = self.prandtl_loss(phi)
        (
            normal_force_coefficient,
            tangential_force_coefficient,
            induced_velocity,
            tangential_induction_factor,
            axial_velocity,
            tangential_velocity,
        ) = induction_state(
            phi,
            c_l,
            c_d,
            prandtl_loss_factor,
            self.sigma,
            self.omega * self.r,
            self.v_inf,
        )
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
        phi = float(wrap_radians(phi))
        *_, v_a, v_t = self.section_parameters(phi)
        return float(np.tan(phi) - v_a / v_t)

    def solve(
        self,
        v_inf: float,
        prev_phi: float | None = None,
        *,
        calculate_boundary_layer: bool = True,
        inflow_angle: float | None = None,
    ) -> SectionSolution:
        """Solve this section for the current operating point."""
        self.v_inf = v_inf
        local_velocity = np.sqrt(self.v_inf**2 + (self.omega * self.r) ** 2)
        self.ma = local_velocity / self.environment.a_inf
        self.re = (
            self.environment.rho * local_velocity * self.chord / self.environment.mu
        )

        if prev_phi is not None:
            prev_phi = float(wrap_radians(prev_phi))
        if inflow_angle is not None:
            if not np.isfinite(inflow_angle):
                raise ValueError("inflow_angle must be finite when provided.")
            phi = float(wrap_radians(inflow_angle))
        else:
            phi = self._select_inflow_root(prev_phi)
        (
            alpha,
            lift_coefficient,
            drag_coefficient,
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
        if calculate_boundary_layer:
            boundary_layer = self.boundary_layer_characteristics(
                alpha,
                self.re,
                self.ma,
            )
        else:
            # Load-only callers do not consume pitching moment or boundary-layer
            # state. Avoid a second NeuralFoil polar at the converged velocity;
            # thrust and torque were already obtained from ``section_parameters``.
            self.pitching_moment_coefficient = np.nan
            nan_side = BoundaryLayerSideState(*(float("nan"),) * 6)
            boundary_layer = BoundaryLayerState(
                upper=nan_side,
                lower=nan_side,
                analysis_confidence=float("nan"),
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
        section_pitching_moment = (
            self.n_blades
            * 0.5
            * self.environment.rho
            * relative_velocity**2
            * self.chord**2
            * self.pitching_moment_coefficient
            * self.dr
        )

        return SectionSolution(
            inflow_angle=phi,
            section_thrust=float(section_thrust),
            section_torque=float(section_torque),
            section_pitching_moment=float(section_pitching_moment),
            angle_of_attack=float(alpha),
            lift_coefficient=float(lift_coefficient),
            drag_coefficient=float(drag_coefficient),
            induced_velocity=float(induced_velocity),
            tangential_induction_factor=float(tangential_induction_factor),
            normal_force_coefficient=float(normal_force_coefficient),
            tangential_force_coefficient=float(tangential_force_coefficient),
            pitching_moment_coefficient=float(self.pitching_moment_coefficient),
            prandtl_loss_factor=float(prandtl_loss_factor),
            relative_velocity=float(relative_velocity),
            reynolds_number=float(self.re),
            mach_number=float(self.ma),
            boundary_layer=boundary_layer,
        )

    def _select_inflow_root(self, prev_phi: float | None) -> float:
        """Select the physical residual root with the smallest absolute inflow."""
        if self.fast_root:
            fast_root = self._fixed_point_inflow_root(prev_phi)
            if fast_root is not None and self._valid_inflow_root(fast_root):
                return self._closest_inflow_root(fast_root)

        roots = self._candidate_inflow_roots()
        if not roots:
            roots = [self._fallback_inflow_root(prev_phi)]
        return self._closest_inflow_root(min(roots, key=abs))

    def _closest_inflow_root(self, candidate: float) -> float:
        """Check both sides of zero for roots closer than a valid seed.

        A fixed-point solution bounds the search but does not select its branch.
        Include polar knots and resolve the near-zero region separately, without
        ever bracketing across the zero-flow pole. No new polar queries are needed
        when the operating-state table is already cached.
        """
        limit = abs(candidate)
        if limit <= 1e-8:
            return candidate
        near_zero = min(limit, np.radians(0.1))
        positive = np.unique(
            np.r_[
                np.geomspace(1e-8, near_zero, 48),
                np.linspace(
                    near_zero,
                    limit,
                    max(2, int(np.ceil((limit - near_zero) / np.radians(0.25))) + 1),
                ),
            ]
        )
        table = self._coefficient_table(self.re, self.ma)
        polar_knots = wrap_radians(self.theta - np.radians(table.alpha))
        roots = [candidate]
        for grid in (-positive[::-1], positive):
            knots = polar_knots[(polar_knots > grid[0]) & (polar_knots < grid[-1])]
            roots.extend(self._scan_inflow_grid(np.unique(np.r_[grid, knots])))
        return min(roots, key=lambda root: (abs(root), root))

    def _fixed_point_inflow_root(self, prev_phi: float | None) -> float | None:
        """Use a warm-started relaxed fixed point, with robust fallback."""
        phi_min, phi_max = self._physical_phi_bounds()
        phi = (
            float(wrap_radians(prev_phi))
            if prev_phi is not None
            else float(
                np.arctan2(
                    max(self.v_inf, 0.0) + 0.08 * self.omega * self.r,
                    self.omega * self.r,
                )
            )
        )
        phi = float(np.clip(phi, phi_min, phi_max))
        for _ in range(80):
            try:
                *_, axial_velocity, tangential_velocity = self.section_parameters(phi)
                target = float(np.arctan2(axial_velocity, tangential_velocity))
            except (ArithmeticError, FloatingPointError, ValueError):
                return None
            if not np.isfinite(target) or target < phi_min or target > phi_max:
                return None
            next_phi = 0.55 * phi + 0.45 * target
            if (
                abs(next_phi - phi) < 1e-7
                and abs(self.residual_function(next_phi)) < 1e-6
            ):
                return float(next_phi)
            phi = next_phi
        return None

    def _candidate_inflow_roots(self) -> list[float]:
        """Find physical roots without bracketing across the zero-flow pole."""
        phi_min, phi_max = self._physical_phi_bounds()
        roots = self._scan_inflow_grid(
            np.linspace(phi_min, phi_max, INFLOW_ROOT_SCAN_POINTS)
        )
        if roots:
            return roots

        # The initial signed interval and its 0.1-degree exclusion are search
        # heuristics. Weakly loaded sections can have valid roots nearer zero
        # or on the other side. Resolve both half-intervals separately.
        positive = np.unique(
            np.concatenate(
                (
                    np.geomspace(1e-8, np.radians(0.1), 48),
                    np.linspace(
                        np.radians(0.1), np.pi / 2.0 - 1e-8, INFLOW_ROOT_SCAN_POINTS
                    ),
                )
            )
        )
        table = self._coefficient_table(self.re, self.ma)
        polar_knots = wrap_radians(self.theta - np.radians(table.alpha))
        for grid in (-positive[::-1], positive):
            knots = polar_knots[(polar_knots > grid[0]) & (polar_knots < grid[-1])]
            roots.extend(self._scan_inflow_grid(np.unique(np.r_[grid, knots])))
        return roots

    def _scan_inflow_grid(self, phi_grid: npt.NDArray[np.float64]) -> list[float]:
        """Bracket genuine residual zeros, rejecting poles and failed solves."""
        residual = self._inflow_scan_residuals(phi_grid)
        roots: list[float] = []
        with np.errstate(over="ignore", invalid="ignore"):
            bracketed = (
                np.isfinite(residual[:-1])
                & np.isfinite(residual[1:])
                & ((residual[:-1] == 0.0) | (residual[:-1] * residual[1:] < 0.0))
            )
        for index in np.flatnonzero(bracketed):
            lower, upper = phi_grid[index : index + 2]
            f_lower, f_upper = residual[index : index + 2]
            if f_lower == 0.0:
                root = float(lower)
            elif f_lower * f_upper < 0.0:
                try:
                    result = scipy.optimize.root_scalar(
                        self.residual_function,
                        method="brentq",
                        xtol=1e-12,
                        bracket=[lower, upper],
                    )
                except (ValueError, RuntimeError, ArithmeticError):
                    continue
                if not result.converged:
                    continue
                root = float(result.root)
            else:
                continue
            if not self._valid_inflow_root(root):
                continue
            if not roots or abs(root - roots[-1]) > 1e-6:
                roots.append(root)
        return roots

    def _inflow_scan_residuals(
        self, phi_grid: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        """Evaluate the standard uncorrected residual grid with shared lookups.

        Customized section methods and optional coefficient corrections retain
        the scalar path. Scalar root refinement and physical checks are shared
        by both paths.
        """
        if (
            any(
                getattr(getattr(self, name), "__func__", None) is not method
                for name, method in _SCAN_SCALAR_METHODS.items()
            )
            or self.correction_config.rotational_augmentation
            or self.correction_config.compressibility
            or self.correction_config.radial_flow_correction
        ):
            return np.asarray([self._safe_residual(phi) for phi in phi_grid])
        table = self._coefficient_table(self.re, self.ma)
        phi = wrap_radians(phi_grid)
        alpha = wrap_degrees(np.degrees(self.theta - phi))
        cl = np.interp(alpha, table.alpha, table.lift_coefficient)
        cd = np.interp(alpha, table.alpha, table.drag_coefficient)
        cm = np.interp(alpha, table.alpha, table.pitching_moment_coefficient)
        if np.isnan(cl).any() or np.isnan(cd).any() or np.isnan(cm).any():
            # airfoil_coefficients queries NeuralFoil directly for NaN entries.
            return np.asarray([self._safe_residual(value) for value in phi_grid])
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            loss = np.interp(phi, self._phi_grid, self._f_grid)
            *_, axial_velocity, tangential_velocity = induction_state(
                phi,
                cl,
                cd,
                loss,
                self.sigma,
                self.omega * self.r,
                self.v_inf,
            )
            return np.tan(phi) - axial_velocity / tangential_velocity

    def _fixed_point_slope(self, phi: float) -> float:
        """Return the derivative of the local inflow fixed-point mapping."""

        def mapping(query_phi: float) -> float:
            *_, axial_velocity, tangential_velocity = self.section_parameters(query_phi)
            return float(np.arctan2(axial_velocity, tangential_velocity))

        step = INFLOW_STABILITY_STEP_RAD
        return (mapping(phi + step) - mapping(phi - step)) / (2.0 * step)

    def _inflow_root_confidence(self, phi: float) -> float:
        """Interpolate NeuralFoil confidence at one candidate inflow root."""
        phi = float(wrap_radians(phi))
        alpha = float(wrap_degrees(np.degrees(self.theta - phi)))
        table = self._coefficient_table(self.re, self.ma)
        return float(np.interp(alpha, table.alpha, table.analysis_confidence))

    @staticmethod
    def _nearest_inflow_root(
        roots: list[float],
        prev_phi: float | None,
    ) -> float:
        """Break equivalent-root ties by radial continuation."""
        if prev_phi is None:
            return float(roots[0])
        return float(min(roots, key=lambda root: abs(wrap_radians(root - prev_phi))))

    def _valid_inflow_root(self, root: float) -> bool:
        """Require a finite physical residual root and consistent velocity triangle."""
        if not np.isfinite(root) or not -np.pi / 2.0 < root < np.pi / 2.0:
            return False
        residual = self._safe_residual(root)
        if not np.isfinite(residual) or abs(residual) > 1e-7:
            return False
        try:
            *_, axial, tangential = self.section_parameters(root)
            return bool(
                np.isfinite(axial)
                and np.isfinite(tangential)
                and tangential > 0.0
                and abs(wrap_radians(np.arctan2(axial, tangential) - root)) <= 1e-7
            )
        except (ValueError, RuntimeError, ArithmeticError):
            return False

    def _fallback_inflow_root(self, prev_phi: float | None) -> float:
        """Try local Brent/Newton solves, accepting only physical residual roots."""
        bracket = self._initial_phi_bracket(prev_phi)
        # The signed scan interval is a search heuristic, not the entire
        # admissible domain. Newton may find a valid root across zero or
        # within the scan's 0.1-degree endpoint margin.
        for method in ("brentq", "newton"):
            kwargs = (
                {"bracket": bracket}
                if method == "brentq"
                else {"x0": float(np.mean(bracket))}
            )
            try:
                result = scipy.optimize.root_scalar(
                    self.residual_function,
                    method=method,
                    xtol=1e-10,
                    **kwargs,
                )
                root = float(wrap_radians(result.root))
                if result.converged and self._valid_inflow_root(root):
                    return root
            except (ValueError, RuntimeError, ArithmeticError):
                continue
        raise RuntimeError(
            "BEMT inflow root solve did not converge to a physical root."
        )

    def _physical_phi_bounds(self) -> tuple[float, float]:
        """Return the signed physical inflow-angle interval."""
        residual_at_zero = self.residual_function(1.0e-6)
        if residual_at_zero > 0.0:
            return np.radians(-89.9), np.radians(-0.1)
        return np.radians(0.1), np.radians(89.9)

    def _initial_phi_bracket(self, prev_phi: float | None) -> list[float]:
        phi_min, phi_max = self._physical_phi_bounds()

        if prev_phi is None:
            return [phi_min, phi_max]

        center = np.clip(wrap_radians(prev_phi), phi_min, phi_max)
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


_SCAN_SCALAR_METHODS = {
    name: getattr(SectionForces, name)
    for name in (
        "_safe_residual",
        "residual_function",
        "section_parameters",
        "airfoil_coefficients",
        "apply_coefficient_corrections",
        "prandtl_loss",
        "_coefficient_table",
    )
}
