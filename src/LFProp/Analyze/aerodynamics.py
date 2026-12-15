"""Blade element momentum theory analysis for one or more operating points."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Final, NamedTuple

import numpy as np
import pandas as pd

from ._aerodynamic_cache import BEMTAerodynamicCache, SectionAerodynamicCache
from ._bemt_physics import induction_state
from .angles import wrap_degrees
from .section import NeuralFoilConfig, SectionCorrectionConfig, SectionForces

_DEFAULT_AIRFOIL_COEFFICIENTS = SectionForces.airfoil_coefficients
_DEFAULT_COEFFICIENT_CORRECTIONS = SectionForces.apply_coefficient_corrections
_DEFAULT_SECTION_PARAMETERS = SectionForces.section_parameters
_DEFAULT_COEFFICIENT_TABLE = SectionForces._coefficient_table

if TYPE_CHECKING:
    from ..propeller import Propeller


SOLUTION_COLUMNS: Final[tuple[str, ...]] = (
    "r",
    "dr",
    "chord",
    "twist",
    "inflow_angle_deg",
    "angle_of_attack_deg",
    "lift_coefficient",
    "drag_coefficient",
    "normal_force_coefficient",
    "tangential_force_coefficient",
    "pitching_moment_coefficient",
    "induced_velocity",
    "tangential_induction_factor",
    "section_thrust",
    "section_torque",
    "section_pitching_moment",
    "prandtl_loss_factor",
    "relative_velocity",
    "reynolds_number",
    "mach_number",
    "upper_displacement_thickness",
    "lower_displacement_thickness",
    "upper_momentum_thickness",
    "lower_momentum_thickness",
    "upper_shape_factor",
    "lower_shape_factor",
    "upper_edge_velocity_ratio",
    "lower_edge_velocity_ratio",
    "upper_skin_friction_coefficient",
    "lower_skin_friction_coefficient",
    "upper_transition_x_over_c",
    "lower_transition_x_over_c",
    "neuralfoil_analysis_confidence",
)

PERFORMANCE_COLUMNS: Final[tuple[str, ...]] = (
    "thrust",
    "torque",
    "thrust_coefficient",
    "torque_coefficient",
    "figure_of_merit",
)

OperatingInput = float | Sequence[float] | np.ndarray


class BEMTPerformance(NamedTuple):
    """Integrated propeller performance at one operating point."""

    thrust: float
    torque: float
    thrust_coefficient: float
    torque_coefficient: float
    figure_of_merit: float


class BEMT:
    """Solve BEMT over RPM and freestream or advance-ratio values.

    The analysis is performed during initialization. ``solution_data`` uses a
    ``(rpm, v_inf, section)`` MultiIndex, while ``performance`` uses a
    ``(rpm, v_inf)`` MultiIndex. When ``J`` is provided, the freestream
    velocity is calculated as ``v_inf = J * (rpm / 60) * diameter``.

    Args:
        propeller: Propeller containing the blade geometry.
        rpm: One RPM value or a one-dimensional sequence of RPM values.
        v_inf: One freestream velocity or a one-dimensional sequence of
            freestream velocities. Each value is applied uniformly to all
            radial sections for its operating point. Mutually exclusive with
            ``J``.
        J: One advance ratio or a one-dimensional sequence of advance ratios.
            Each value is combined with every RPM value. Mutually exclusive
            with ``v_inf``.
        neuralfoil_config: NeuralFoil model and transition configuration.
        correction_config: Optional section-level corrections. Defaults
            preserve existing results.
        collective_deg: Uniform pitch increment applied to every blade section.
        fast_root: On scalar solves and vectorized-solver fallbacks, try a
            warm-started fixed-point solve before the robust all-roots scan.
        vectorized_root: Solve active radial sections together with NumPy
            Picard iteration, falling back to scalar root selection for any
            section that does not converge. Set False to use scalar solves.
        calculate_boundary_layer: Whether to compute boundary-layer properties.
            Disable this for load-only evaluations such as an RPM search.
        polar_workers: Worker threads used to generate independent radial-section
            NeuralFoil polar tables. Keep at one when BEMT instances are already
            evaluated concurrently.
        radial_velocity: Optional spanwise flow speed, scalar or one value per
            blade section. Used only by the radial-flow drag correction.
        aerodynamic_cache: Optional geometry-checked cache shared by sequential
            RPM trials. A local cache is created when omitted. Use a separate
            cache for each concurrent candidate. Its default device is CUDA
            when supported and CPU otherwise.
    """

    def __init__(
        self,
        propeller: Propeller,
        rpm: OperatingInput,
        v_inf: OperatingInput | None = None,
        *,
        J: OperatingInput | None = None,
        neuralfoil_config: NeuralFoilConfig | None = None,
        correction_config: SectionCorrectionConfig | None = None,
        collective_deg: float = 0.0,
        fast_root: bool = False,
        vectorized_root: bool = True,
        calculate_boundary_layer: bool = True,
        polar_workers: int = 1,
        radial_velocity: OperatingInput = 0.0,
        aerodynamic_cache: BEMTAerodynamicCache | None = None,
        _load_solution: BEMT | None = None,
    ) -> None:
        self.propeller = propeller
        self.environment = propeller.environment
        self.neuralfoil_config = neuralfoil_config or NeuralFoilConfig()
        self.correction_config = correction_config or SectionCorrectionConfig()
        self.collective_deg = float(collective_deg)
        self.fast_root = bool(fast_root)
        self.vectorized_root = bool(vectorized_root)
        self.calculate_boundary_layer = bool(calculate_boundary_layer)
        self.polar_workers = int(polar_workers)
        if self.polar_workers <= 0:
            raise ValueError("polar_workers must be positive.")
        if not np.isfinite(self.collective_deg):
            raise ValueError("collective_deg must be finite.")
        radial_velocity_array = np.asarray(radial_velocity, dtype=float)
        if radial_velocity_array.ndim == 0:
            self.radial_velocity = np.full(
                self.propeller.n_sections, float(radial_velocity_array)
            )
        elif radial_velocity_array.shape == (self.propeller.n_sections,):
            self.radial_velocity = radial_velocity_array.copy()
        else:
            raise ValueError("radial_velocity must be scalar or one value per section.")
        if not np.all(np.isfinite(self.radial_velocity)):
            raise ValueError("radial_velocity values must be finite.")

        self.rpm = self._normalize_operating_values(rpm)

        if (v_inf is None) == (J is None):
            raise ValueError("Exactly one of v_inf and J must be provided.")

        if J is None:
            self.J: np.ndarray | None = None
            self.v_inf = self._normalize_operating_values(v_inf)
            self.operating_points = pd.MultiIndex.from_product(
                [self.rpm, self.v_inf],
                names=["rpm", "v_inf"],
            )
        else:
            self.J = self._normalize_operating_values(J)
            diameter = 2.0 * float(self.propeller.geometry["tip_radius"])
            computed_v_inf = np.multiply.outer(
                self.rpm / 60.0 * diameter,
                self.J,
            )
            self.v_inf = computed_v_inf.reshape(-1)
            self.operating_points = pd.MultiIndex.from_arrays(
                [
                    np.repeat(self.rpm, self.J.size),
                    self.v_inf,
                ],
                names=["rpm", "v_inf"],
            )

        self._aerodynamic_cache = (
            BEMTAerodynamicCache() if aerodynamic_cache is None else aerodynamic_cache
        )
        self._prepared_airfoils = self._aerodynamic_cache.prepare(
            self.propeller.geometry["airfoils"]
        )
        self._airfoils = [section.airfoil for section in self._prepared_airfoils]
        self._section_cache: dict[float, list[tuple[int, SectionForces]]] = {}
        self._boundary_layer_outputs = {}
        self._root_reuse_key = self._root_input_signature()
        self._inflow_roots = {}
        self._reused_inflow_roots = {}
        if (
            _load_solution is not None
            and getattr(_load_solution, "_root_reuse_key", None) == self._root_reuse_key
        ):
            self._reused_inflow_roots = _load_solution._inflow_roots
        self.solution_data = self._solve()
        self._reused_inflow_roots = {}
        self.performance = self._integrate_performance()

    def _root_input_signature(self):
        """Freeze every root input, including geometry before any later edits."""
        geometry = self.propeller.geometry
        arrays = [
            np.asarray(geometry[name])
            for name in ("airfoils", "r", "dr", "chord", "twist")
        ] + [self.radial_velocity, np.asarray(self.propeller.aerodynamic_section_mask)]
        return (
            tuple((a.shape, a.dtype.str, a.tobytes()) for a in arrays),
            float(geometry["tip_radius"]),
            float(geometry["hub_radius"]),
            self.propeller.n_blades,
            self.environment.rho,
            self.environment.mu,
            self.environment.a_inf,
            self.collective_deg,
            self.neuralfoil_config,
            self.correction_config,
            self.fast_root,
            self.vectorized_root,
            self._aerodynamic_cache.inference_device,
            type(self)._vectorized_inflow_roots,
            SectionForces.section_parameters,
            SectionForces.airfoil_coefficients,
            SectionForces.apply_coefficient_corrections,
            SectionForces._select_inflow_root,
        )

    @property
    def has_single_operating_point(self) -> bool:
        """Whether this analysis contains exactly one RPM/velocity pair."""
        return len(self.operating_points) == 1

    def solution_for(
        self,
        rpm: float | None = None,
        v_inf: float | None = None,
    ) -> pd.DataFrame:
        """Return section results for one operating point.

        If the analysis contains one operating point, both arguments may be
        omitted. Multi-point analyses require both values.
        """
        operating_point = self.resolve_operating_point(rpm, v_inf)
        return self.solution_data.xs(
            operating_point,
            level=("rpm", "v_inf"),
            drop_level=True,
        )

    def surface_fields_for(self, rpm=None, v_inf=None):
        """Return pressure and signed wall shear on native and contour grids.

        Frozen postprocessing at the selected converged operating point. These
        fields do not modify CL/CD-based BEMT loads. Use surface_loads_for to
        integrate pressure and shear instead. Reconstruct on request so changed
        geometry/configuration or section states cannot return stale fields.
        """
        from .surface_fields import surface_fields

        return surface_fields(self, rpm, v_inf)

    def surface_pressure_for(self, rpm=None, v_inf=None):
        return self.surface_fields_for(rpm, v_inf)[0]

    def surface_shear_for(self, rpm=None, v_inf=None):
        return self.surface_fields_for(rpm, v_inf)[1]

    def surface_loads_for(self, rpm=None, v_inf=None, *, include_shear=True):
        """Pressure + shear thrust, torque, power and beam stress, without CL/CD."""
        from .pressure_loads import PressureLoads

        return PressureLoads.from_bemt(self, rpm, v_inf, include_shear=include_shear)

    def performance_for(
        self,
        rpm: float | None = None,
        v_inf: float | None = None,
    ) -> BEMTPerformance:
        """Return integrated performance for one operating point."""
        operating_point = self.resolve_operating_point(rpm, v_inf)
        values = self.performance.loc[operating_point]
        return BEMTPerformance(
            *(float(values[column]) for column in PERFORMANCE_COLUMNS)
        )

    def _solve(self) -> pd.DataFrame:
        """Solve all radial sections for every operating point."""
        case_frames: list[pd.DataFrame] = []

        prepared_rpms = set()
        for rpm, v_inf in self.operating_points:
            self._active_operating_point = (float(rpm), float(v_inf))
            self._last_inflow_roots = None
            sections = self._build_sections(float(rpm))
            if float(rpm) not in prepared_rpms:
                self._preload_operating_polars(sections, float(rpm))
                prepared_rpms.add(float(rpm))
            case_frames.append(
                self._solve_operating_point(
                    sections,
                    float(v_inf),
                    calculate_boundary_layer=self.calculate_boundary_layer,
                )
            )
            if self._last_inflow_roots is not None:
                self._inflow_roots[self._active_operating_point] = dict(
                    self._last_inflow_roots
                )
            if self.calculate_boundary_layer:
                for index, section in sections:
                    output = getattr(section, "_last_boundary_layer_output", None)
                    row = case_frames[-1].iloc[index]
                    if output is not None and np.isfinite(row.inflow_angle_deg):
                        state = (
                            float(row.angle_of_attack_deg),
                            float(row.reynolds_number),
                            float(row.mach_number),
                        )
                        self._boundary_layer_outputs[
                            (float(rpm), float(v_inf), index)
                        ] = (
                            state,
                            self.neuralfoil_config,
                            {
                                name: np.asarray(value).copy()
                                for name, value in output.items()
                                if "bl_ue/vinf_" in name
                                or name == "analysis_confidence"
                            },
                        )

        return pd.concat(
            case_frames,
            keys=list(self.operating_points),
            names=["rpm", "v_inf", "section"],
        )

    def boundary_layer_output(self, rpm, v_inf, section_index, state):
        """Return pressure-recovery inputs only for the exact solved state/config."""
        cached = getattr(self, "_boundary_layer_outputs", {}).get(
            (float(rpm), float(v_inf), section_index)
        )
        if cached is None:
            return None
        inputs = (
            float(state.angle_of_attack_deg),
            float(state.reynolds_number),
            float(state.mach_number),
        )
        if cached[0] != inputs or cached[1] != self.neuralfoil_config:
            return None
        if not np.array_equal(
            self.propeller.geometry["airfoils"][section_index],
            self._prepared_airfoils[section_index].airfoil.coordinates,
        ):
            return None
        return cached[2]

    def _preload_operating_polars(self, sections, rpm):
        """Prepare this RPM's multi-condition polars in per-airfoil batches."""
        speeds = [
            float(speed)
            for point_rpm, speed in self.operating_points
            if point_rpm == rpm
        ]
        if (
            not self.vectorized_root
            or len(speeds) < 2
            or SectionForces._coefficient_table is not _DEFAULT_COEFFICIENT_TABLE
            or SectionForces.airfoil_coefficients is not _DEFAULT_AIRFOIL_COEFFICIENTS
            or SectionForces.section_parameters is not _DEFAULT_SECTION_PARAMETERS
            or any(type(section) is not SectionForces for _, section in sections)
        ):
            return

        def preload(item):
            section, states = item
            section._preload_coefficient_tables(states)

        # Every radial section owns its cache; no shared table is written by
        # multiple workers. Already cached multi-J solves avoid a worker pool.
        pending = []
        for _, section in sections:
            states = []
            for speed in speeds:
                velocity = np.hypot(speed, section.omega * section.r)
                states.append(
                    (
                        section.environment.rho
                        * velocity
                        * section.chord
                        / section.environment.mu,
                        velocity / section.environment.a_inf,
                    )
                )
            if any(
                section._coefficient_table_key(*state) not in section._tables
                for state in states
            ):
                pending.append((section, states))
        if self.polar_workers == 1 or len(pending) < 2:
            for item in pending:
                preload(item)
        else:
            with ThreadPoolExecutor(
                max_workers=min(self.polar_workers, len(pending))
            ) as executor:
                list(executor.map(preload, pending))

    def _build_sections(self, rpm: float) -> list[tuple[int, SectionForces]]:
        """Create fresh section solvers for the active RPM."""
        if rpm in self._section_cache:
            return self._section_cache[rpm]
        geometry = self.propeller.geometry
        omega = 2.0 * np.pi * rpm / 60.0
        tip_radius = float(geometry["tip_radius"])
        hub_radius = float(geometry["hub_radius"])
        sections: list[tuple[int, SectionForces]] = []

        for index in np.flatnonzero(self.propeller.aerodynamic_section_mask):
            airfoil = self._airfoils[index]
            section_radius = float(geometry["r"][index])
            section_width = float(geometry["dr"][index])
            section_chord = float(geometry["chord"][index])
            section_twist = float(geometry["twist"][index]) + self.collective_deg
            sections.append(
                (
                    int(index),
                    SectionForces(
                        airfoil=airfoil,
                        r=section_radius,
                        dr=section_width,
                        chord=section_chord,
                        theta=float(np.radians(section_twist)),
                        environment=self.environment,
                        omega=omega,
                        tip_radius=tip_radius,
                        hub_radius=hub_radius,
                        n_blades=self.propeller.n_blades,
                        neuralfoil_config=self.neuralfoil_config,
                        correction_config=self.correction_config,
                        fast_root=self.fast_root,
                        radial_velocity=float(self.radial_velocity[index]),
                        aerodynamic_cache=self._prepared_airfoils[index],
                    ),
                )
            )

        self._section_cache[rpm] = sections
        return sections

    def _solve_operating_point(
        self,
        sections: list[tuple[int, SectionForces]],
        v_inf: float,
        previous_phi: float | None = None,
        *,
        calculate_boundary_layer: bool = True,
    ) -> pd.DataFrame:
        """Solve one operating point, warm-starting along the blade radius."""
        rows = [
            self._empty_section_row(section_index)
            for section_index in range(self.propeller.n_sections)
        ]
        vectorized_roots = getattr(self, "_reused_inflow_roots", {}).get(
            getattr(self, "_active_operating_point", None)
        )
        if vectorized_roots is None:
            vectorized_roots = (
                self._vectorized_inflow_roots(sections, v_inf, previous_phi)
                if self.vectorized_root
                else None
            )
        self._last_inflow_roots = vectorized_roots
        if calculate_boundary_layer and vectorized_roots is not None:
            self._preload_boundary_layers(sections, vectorized_roots, v_inf)
        for section_index, section in sections:
            inflow_angle = (
                None
                if vectorized_roots is None
                else vectorized_roots.get(section_index)
            )
            if vectorized_roots is not None and inflow_angle is None:
                radius = float(self.propeller.geometry["r"][section_index])
                warnings.warn(
                    "BEMT inflow root did not converge at "
                    f"section {section_index} (r={radius:.9g} m); "
                    "retaining NaN outputs and continuing with other sections.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                continue
            try:
                row = self._solve_section(
                    section,
                    section_index,
                    v_inf,
                    previous_phi,
                    calculate_boundary_layer=calculate_boundary_layer,
                    inflow_angle=inflow_angle,
                )
            except RuntimeError as error:
                radius = float(self.propeller.geometry["r"][section_index])
                warnings.warn(
                    "BEMT section solve failed at "
                    f"section {section_index} (r={radius:.9g} m): {error}; "
                    "retaining NaN outputs and continuing with other sections.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                continue
            if np.isfinite(row[4]):
                previous_phi = float(np.radians(row[4]))
            rows[section_index] = row

        frame = pd.DataFrame(rows, columns=SOLUTION_COLUMNS)
        frame.index = pd.RangeIndex(len(frame), name="section")
        return frame

    def _preload_boundary_layers(self, sections, roots, v_inf):
        """Batch exact converged states across independent radial geometries."""
        if SectionForces.section_parameters is not _DEFAULT_SECTION_PARAMETERS or any(
            type(section) is not SectionForces for _, section in sections
        ):
            return
        selected, states = [], []
        for index, section in sections:
            root = roots.get(index)
            if root is None or section._aerodynamic_cache is None:
                continue
            section.v_inf = v_inf
            velocity = np.sqrt(v_inf**2 + (section.omega * section.r) ** 2)
            section.re = (
                section.environment.rho
                * velocity
                * section.chord
                / section.environment.mu
            )
            section.ma = velocity / section.environment.a_inf
            try:
                state = section.section_parameters(root)
            except (RuntimeError, ValueError, ArithmeticError):
                continue
            alpha, relative_velocity = state[0], state[6]
            query_state = (
                alpha,
                section.environment.rho
                * relative_velocity
                * section.chord
                / section.environment.mu,
                relative_velocity / section.environment.a_inf,
            )
            if np.all(np.isfinite(query_state)):
                selected.append(section)
                states.append(query_state)
        if len(selected) < 2:
            return
        alpha, reynolds, mach = np.asarray(states).T
        config = self.neuralfoil_config
        try:
            output = SectionAerodynamicCache.query_batch(
                [section._aerodynamic_cache for section in selected],
                alpha=wrap_degrees(alpha),
                Re=reynolds,
                mach=mach,
                model_size=config.model_size,
                n_crit=config.n_crit,
                xtr_upper=config.xtr_upper,
                xtr_lower=config.xtr_lower,
            )
        except (RuntimeError, ValueError, ArithmeticError):
            # Retain scalar failure isolation if one query cannot be batched.
            return
        for index, (section, state) in enumerate(zip(selected, states, strict=True)):
            section._precomputed_boundary_layer = (
                state,
                {
                    name: np.asarray(value)[index : index + 1].copy()
                    for name, value in output.items()
                },
            )

    def _vectorized_inflow_roots(
        self,
        sections: list[tuple[int, SectionForces]],
        v_inf: float,
        previous_phi: float | None,
    ) -> dict[int, float | None] | None:
        """Solve active-section inflow angles in one NumPy Picard iteration.

        Coefficient polars remain section-specific, but are stacked into a
        radial table for batched interpolation. Nonconverged sections use the
        existing scalar root selector, preserving its robust fallback.
        """
        if (
            not sections
            or any(type(section) is not SectionForces for _, section in sections)
            or SectionForces.airfoil_coefficients is not _DEFAULT_AIRFOIL_COEFFICIENTS
            or SectionForces.apply_coefficient_corrections
            is not _DEFAULT_COEFFICIENT_CORRECTIONS
            or SectionForces.section_parameters is not _DEFAULT_SECTION_PARAMETERS
        ):
            return None

        radial_count = len(sections)
        radius = np.empty(radial_count)
        chord = np.empty(radial_count)
        theta = np.empty(radial_count)
        radial_velocity = np.empty(radial_count)
        mach = np.empty(radial_count)
        omega = sections[0][1].omega

        for row, (_, section) in enumerate(sections):
            section.v_inf = v_inf
            local_velocity = np.hypot(v_inf, omega * section.r)
            section.ma = local_velocity / section.environment.a_inf
            section.re = (
                section.environment.rho
                * local_velocity
                * section.chord
                / section.environment.mu
            )
            radius[row] = section.r
            chord[row] = section.chord
            theta[row] = section.theta
            radial_velocity[row] = section.radial_velocity
            mach[row] = section.ma

        def coefficient_table(item: tuple[int, SectionForces]):
            section = item[1]
            return section._coefficient_table(section.re, section.ma)

        if self.polar_workers == 1 or self._polar_tables_cached(sections):
            tables = [coefficient_table(item) for item in sections]
        else:
            with ThreadPoolExecutor(
                max_workers=min(self.polar_workers, radial_count)
            ) as executor:
                tables = list(executor.map(coefficient_table, sections))

        alpha_grid = tables[0].alpha
        if any(
            table.alpha.shape != alpha_grid.shape
            or not np.array_equal(table.alpha, alpha_grid)
            for table in tables[1:]
        ):
            return None
        cl_table = np.stack([table.lift_coefficient for table in tables])
        cd_table = np.stack([table.drag_coefficient for table in tables])
        if not np.all(np.isfinite(cl_table)) or not np.all(np.isfinite(cd_table)):
            return None

        tip_radius = sections[0][1].tip_radius
        n_blades = sections[0][1].n_blades
        omega_radius = omega * radius
        solidity = n_blades * chord / (2.0 * np.pi * radius)
        phi_grid = sections[0][1]._phi_grid
        f_grid = np.stack([section._f_grid for _, section in sections])

        rotational_correction = np.zeros(radial_count)
        rotational_alpha_zero = np.zeros(radial_count)
        rotational_cl_alpha = np.zeros(radial_count)
        if self.correction_config.rotational_augmentation:
            for row, table in enumerate(tables):
                alpha_zero = float(
                    table.alpha[np.argmin(np.abs(table.lift_coefficient))]
                )
                rotational_alpha_zero[row] = alpha_zero
                rotational_cl_alpha[row] = (
                    np.interp(alpha_zero + 1.0, table.alpha, table.lift_coefficient)
                    - np.interp(alpha_zero - 1.0, table.alpha, table.lift_coefficient)
                ) / np.radians(2.0)
            lambda_r = omega_radius / np.maximum(abs(v_inf), 1e-3 * omega * tip_radius)
            rotational_correction = (
                3.1 * lambda_r**2 / (1.0 + lambda_r**2) * (chord / radius) ** 2
            )

        if self.correction_config.compressibility:
            beta = np.maximum(
                np.sqrt(np.maximum(1.0 - mach**2, 0.0)), np.sqrt(1.0 - 0.9**2)
            )
        else:
            beta = np.ones(radial_count)
        if self.correction_config.radial_flow_correction:
            radial_drag_factor = np.sqrt(
                1.0
                + (radial_velocity / np.maximum(np.hypot(v_inf, omega_radius), 1e-9))
                ** 2
            )
        else:
            radial_drag_factor = np.ones(radial_count)

        def evaluate(phi: np.ndarray):
            alpha = wrap_degrees(np.degrees(theta - phi))
            alpha_clamped = np.clip(alpha, alpha_grid[0], alpha_grid[-1])
            high = np.clip(
                np.searchsorted(alpha_grid, alpha_clamped, side="right"),
                1,
                alpha_grid.size - 1,
            )
            low = high - 1
            row_indices = np.arange(radial_count)
            weight = (alpha_clamped - alpha_grid[low]) / (
                alpha_grid[high] - alpha_grid[low]
            )
            c_l = cl_table[row_indices, low] + weight * (
                cl_table[row_indices, high] - cl_table[row_indices, low]
            )
            c_d = cd_table[row_indices, low] + weight * (
                cd_table[row_indices, high] - cd_table[row_indices, low]
            )

            if self.correction_config.rotational_augmentation:
                alpha_abs = np.abs(alpha)
                blend = np.where(
                    alpha_abs <= 30.0,
                    1.0,
                    np.where(
                        alpha_abs < 60.0,
                        0.5 * (1.0 + np.cos(np.radians(6.0 * alpha_abs - 180.0))),
                        0.0,
                    ),
                )
                attached_lift = rotational_cl_alpha * np.radians(
                    alpha - rotational_alpha_zero
                )
                correction = rotational_correction * blend
                c_l += correction * (attached_lift - c_l)
            c_l /= beta
            c_d = c_d / beta * radial_drag_factor

            phi_clamped = np.clip(phi, phi_grid[0], phi_grid[-1])
            f_high = np.clip(
                np.searchsorted(phi_grid, phi_clamped, side="right"),
                1,
                phi_grid.size - 1,
            )
            f_low = f_high - 1
            f_weight = (phi_clamped - phi_grid[f_low]) / (
                phi_grid[f_high] - phi_grid[f_low]
            )
            row_indices = np.arange(radial_count)
            loss = f_grid[row_indices, f_low] + f_weight * (
                f_grid[row_indices, f_high] - f_grid[row_indices, f_low]
            )
            *_, axial_velocity, tangential_velocity = induction_state(
                phi,
                c_l,
                c_d,
                loss,
                solidity,
                omega_radius,
                v_inf,
            )
            target = np.arctan2(axial_velocity, tangential_velocity)
            residual = np.tan(phi) - axial_velocity / tangential_velocity
            return target, residual

        phi = np.arctan2(
            max(v_inf, 0.0) + 0.08 * omega_radius,
            omega_radius,
        )
        phi_min = np.full(radial_count, np.radians(0.1))
        phi_max = np.full(radial_count, np.radians(89.9))
        residual_at_zero = evaluate(np.full(radial_count, 1e-6))[1]
        negative = residual_at_zero > 0.0
        phi_min[negative] = np.radians(-89.9)
        phi_max[negative] = np.radians(-0.1)
        phi = np.clip(phi, phi_min, phi_max)

        converged = np.zeros(radial_count, dtype=bool)
        invalid = np.zeros(radial_count, dtype=bool)
        target, _ = evaluate(phi)
        for _ in range(80):
            invalid |= ~np.isfinite(target) | (target < phi_min) | (target > phi_max)
            next_phi = 0.55 * phi + 0.45 * target
            next_target, residual = evaluate(next_phi)
            active = ~(converged | invalid)
            newly_converged = (
                active & (np.abs(next_phi - phi) < 1e-7) & (np.abs(residual) < 1e-6)
            )
            phi = np.where(active, next_phi, phi)
            target = np.where(active, next_target, target)
            converged |= newly_converged
            if np.all(converged | invalid):
                break

        roots: dict[int, float | None] = {}
        radial_continuation = previous_phi
        for row, (section_index, section) in enumerate(sections):
            if converged[row] and section._valid_inflow_root(float(phi[row])):
                phi_val = float(phi[row])
                if abs(phi_val) < 0.1:
                    selected_phi = phi_val
                else:
                    selected_phi = section._closest_inflow_root(phi_val)
            else:
                try:
                    selected_phi = section._select_inflow_root(radial_continuation)
                except RuntimeError:
                    selected_phi = None
            roots[section_index] = selected_phi
            if selected_phi is not None:
                radial_continuation = selected_phi
        return roots

    @staticmethod
    def _polar_tables_cached(sections: list[tuple[int, SectionForces]]) -> bool:
        """Avoid a worker pool when every lookup is already an in-memory hit."""
        return all(
            section._coefficient_table_key(section.re, section.ma) in section._tables
            for _, section in sections
        )

    def _solve_section(
        self,
        section: SectionForces,
        section_index: int,
        v_inf: float,
        previous_phi: float | None,
        *,
        calculate_boundary_layer: bool = True,
        inflow_angle: float | None = None,
    ) -> list[float]:
        """Solve one radial section and format its output row."""
        geometry = self.propeller.geometry
        try:
            solution = section.solve(
                v_inf,
                prev_phi=previous_phi,
                calculate_boundary_layer=calculate_boundary_layer,
                inflow_angle=inflow_angle,
            )
        except RuntimeError as error:
            warnings.warn(
                f"BEMT section at r={geometry['r'][section_index]} m failed: {error}",
                RuntimeWarning,
                stacklevel=2,
            )
            return self._empty_section_row(section_index)

        return [
            float(geometry["r"][section_index]),
            float(geometry["dr"][section_index]),
            float(geometry["chord"][section_index]),
            float(np.degrees(section.theta)),
            float(np.degrees(solution.inflow_angle)),
            solution.angle_of_attack,
            solution.lift_coefficient,
            solution.drag_coefficient,
            solution.normal_force_coefficient,
            solution.tangential_force_coefficient,
            solution.pitching_moment_coefficient,
            solution.induced_velocity,
            solution.tangential_induction_factor,
            solution.section_thrust,
            solution.section_torque,
            solution.section_pitching_moment,
            solution.prandtl_loss_factor,
            solution.relative_velocity,
            solution.reynolds_number,
            solution.mach_number,
            solution.boundary_layer.upper.displacement_thickness,
            solution.boundary_layer.lower.displacement_thickness,
            solution.boundary_layer.upper.momentum_thickness,
            solution.boundary_layer.lower.momentum_thickness,
            solution.boundary_layer.upper.shape_factor,
            solution.boundary_layer.lower.shape_factor,
            solution.boundary_layer.upper.edge_velocity_ratio,
            solution.boundary_layer.lower.edge_velocity_ratio,
            solution.boundary_layer.upper.skin_friction_coefficient,
            solution.boundary_layer.lower.skin_friction_coefficient,
            solution.boundary_layer.upper.transition_x_over_c,
            solution.boundary_layer.lower.transition_x_over_c,
            solution.boundary_layer.analysis_confidence,
        ]

    def _empty_section_row(self, section_index: int) -> list[float]:
        """Return geometry and empty outputs for an unsolved section."""
        geometry = self.propeller.geometry
        return [
            float(geometry["r"][section_index]),
            float(geometry["dr"][section_index]),
            float(geometry["chord"][section_index]),
            float(geometry["twist"][section_index]),
            *([np.nan] * (len(SOLUTION_COLUMNS) - 4)),
        ]

    def _integrate_performance(self) -> pd.DataFrame:
        """Integrate loads and calculate coefficients for every case."""
        rows: list[BEMTPerformance] = []

        for rpm, v_inf in self.operating_points:
            case = self.solution_for(float(rpm), float(v_inf))
            thrust = float(case["section_thrust"].sum())
            torque = float(case["section_torque"].sum())
            revolutions_per_second = float(rpm) / 60.0
            diameter = 2.0 * float(self.propeller.geometry["tip_radius"])
            density = float(self.environment.rho)

            thrust_coefficient = thrust / (
                density * revolutions_per_second**2 * diameter**4
            )
            torque_coefficient = torque / (
                density * revolutions_per_second**2 * diameter**5
            )
            if thrust_coefficient > 0.0 and torque_coefficient > 0.0:
                figure_of_merit = (
                    np.sqrt(2.0 / np.pi)
                    * thrust_coefficient**1.5
                    / (2.0 * np.pi * torque_coefficient)
                )
            else:
                figure_of_merit = np.nan

            rows.append(
                BEMTPerformance(
                    thrust=thrust,
                    torque=torque,
                    thrust_coefficient=float(thrust_coefficient),
                    torque_coefficient=float(torque_coefficient),
                    figure_of_merit=float(figure_of_merit),
                )
            )

        return pd.DataFrame(
            rows,
            index=self.operating_points,
            columns=PERFORMANCE_COLUMNS,
        )

    def resolve_operating_point(
        self,
        rpm: float | None,
        v_inf: float | None,
    ) -> tuple[float, float]:
        """Return one operating-point key."""
        if rpm is None and v_inf is None:
            if self.has_single_operating_point:
                point = self.operating_points[0]
                return float(point[0]), float(point[1])
            raise ValueError(
                "rpm and v_inf are required when the BEMT contains multiple "
                "operating points."
            )
        if rpm is None or v_inf is None:
            raise ValueError("rpm and v_inf must be provided together.")

        return float(rpm), float(v_inf)

    @staticmethod
    def _normalize_operating_values(
        values: OperatingInput,
    ) -> np.ndarray:
        """Return operating values as a one-dimensional float array."""
        return np.atleast_1d(np.asarray(values, dtype=float))
