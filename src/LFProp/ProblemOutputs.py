import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from math import comb
from pathlib import Path
import pickle
from typing import Any

import numpy as np
import torch
from FastBEMT import BEMT, BPM, Environment, F1A, Propeller, Simulation
from FastBEMT.Aeroacoustics import uniform_observer_grid
from FastBEMT.Utils import BladeStressCalculator
from PropGen.DictGenerator import generate_blade_dict

from .Utils import (
    DEFAULT_NURBS_CONTROL_POINTS,
    fibonacci_downward_hemisphere,
    generate_bounds,
    get_downward_hemisphere_acoustic_intensity,
    get_oaspl_contour_area,
)


@dataclass(frozen=True, slots=True)
class CandidateEvaluation:
    """One completed candidate evaluation for progress reporting or plotting."""

    geometry: Mapping[str, Any]
    rpm: float
    tip_radius: float
    figure_of_merit: float
    acoustic_intensity: float
    thrust: float | None
    max_stress: float | None
    feasible: bool
    violates_thrust: bool
    violates_stress: bool
    error: str | None
    run_index: int | None
    generation: int | None
    evaluation_number: int | None
    batch_index: int
    batch_size: int


class ProblemOutputs:
    """Compute low-fidelity propeller performance and acoustics outputs."""

    def __init__(
        self,
        environment: Environment,
        simulation: Simulation,
        rpm: float,
        gan: Any,
        n_downward_hemisphere_observers: int,
        sphere_radius: float,
        min_thrust: float,
        material_strength: float,
        n_observers_per_side: int = 20,
        size: float = 5.0,
        contour_level: float = 60.0,
        downwards_surface_weight: float = 10.0,
        material_density: float = 1700.0,
        r_hub: float = 0.02794,
        r_tip: float = 0.127,
        rpm_bounds: tuple[float, float] | None = None,
        rpm_search_tolerance: float = 1.0,
        rpm_search_max_iterations: int = 50,
        r_tip_bounds: tuple[float, float] | None = None,
        parametrization: str = 'parametric',
        parametrization_kwargs: dict[str, Any] | None = None,
        n_airfoils: int = 2,
        airfoil_interpolation: str = 'coordinates',
        pca_path: Path | None = None,
        n_pca_components: int = 3,
        n_sections: int = 30,
        n_blades: int = 2,
        v_inf: float = 0.0,
        bpm_turbulence_length_scale: float = 1,
        bpm_turbulence_intensity: float = 1e-4,
        observer_batch_size: int | None = 75,
        candidate_callback: Callable[[CandidateEvaluation], None] | None = None,
    ) -> None:
        """Initialize the output evaluator.

        Args:
            environment: FastBEMT environment properties.
            simulation: FastBEMT time discretization and compute device.
            rpm: Propeller rotational speed.
            gan: GAN model used to decode airfoil parameters.
            n_downward_hemisphere_observers: Number of equal-area observer
                samples on the downward ``y < 0`` acoustic hemisphere.
            sphere_radius: Radius of the observer sphere in metres.
            min_thrust: Minimum thrust constraint value.
            material_strength: Maximum allowable stress in MPa.
            n_observers_per_side: Resolution of the planar grid used only for
                the reported acoustic contour area.
            size: Half-width of that observer grid in metres.
            contour_level: A-weighted OASPL threshold for acoustic area.
            downwards_surface_weight: Multiplier applied to the mirrored
                downward half of the acoustic contour area.
            material_density: Propeller material density in kg/m^3.
            r_hub: Blade hub radius in metres. For ``apc_bezier``, this and
                ``r_tip`` define the fixed hub-to-tip radius ratio applied to
                every area-derived candidate radius.
            r_tip: Fixed blade tip radius in metres, or the nominal/fallback
                value when ``r_tip_bounds`` is provided.
            rpm_bounds: Optional lower/upper bounds for an inner binary search
                that selects the smallest RPM satisfying ``min_thrust``.
                Without bounds, ``rpm`` remains fixed.
            rpm_search_tolerance: Stop the RPM binary search when its bracket
                is no wider than this value.
            rpm_search_max_iterations: Maximum binary-search iterations.
            r_tip_bounds: Optional lower/upper blade tip-radius bounds in
                metres. Providing them appends tip radius to the optimization
                vector, except for ``apc_bezier``, whose radius is derived from
                its selected ``c/R`` distribution and reference planform area.
            parametrization: Parametrization for blade dictionary generation (default: 'parametric').
            parametrization_kwargs: Additional keyword arguments to pass to generate_blade_dict.
            n_airfoils: Number of GAN airfoil anchors distributed over the span.
            airfoil_interpolation: ``coordinates`` or ``latent`` span interpolation.
            pca_path: Path to PCA data file (required for 'pca' parametrization).
            n_pca_components: Number of PCA components to use (default: 3).
            n_sections: Number of generated radial sections.
            n_blades: Number of propeller blades.
            v_inf: Freestream velocity passed to BEMT.
            bpm_turbulence_length_scale: BPM turbulence length scale.
            bpm_turbulence_intensity: BPM turbulence intensity.
            observer_batch_size: Optional observer batch size for F1A and BPM.
            candidate_callback: Optional function called after every candidate.
        """
        self.environment = environment
        self.simulation = simulation
        self.rpm = float(rpm)
        if not np.isfinite(self.rpm) or self.rpm <= 0.0:
            raise ValueError("rpm must be a finite value greater than zero.")
        self.rpm_bounds = _validate_optional_bounds(
            rpm_bounds,
            name="rpm_bounds",
            lower_limit=0.0,
        )
        self.rpm_search_tolerance = float(rpm_search_tolerance)
        self.rpm_search_max_iterations = int(rpm_search_max_iterations)
        if (
            not np.isfinite(self.rpm_search_tolerance)
            or self.rpm_search_tolerance <= 0.0
        ):
            raise ValueError("rpm_search_tolerance must be finite and positive.")
        if self.rpm_search_max_iterations <= 0:
            raise ValueError("rpm_search_max_iterations must be positive.")
        self.v_inf = float(v_inf)
        self.device = simulation.device
        self.gan = gan
        self.n_downward_hemisphere_observers = int(
            n_downward_hemisphere_observers
        )
        self.sphere_radius = float(sphere_radius)
        if self.n_downward_hemisphere_observers < 2:
            raise ValueError(
                "n_downward_hemisphere_observers must be at least 2."
            )
        if not np.isfinite(self.sphere_radius) or self.sphere_radius <= 0.0:
            raise ValueError("sphere_radius must be finite and positive.")
        self.n_observers_per_side = int(n_observers_per_side)
        self.size = float(size)
        self.contour_level = float(contour_level)
        self.downwards_surface_weight = float(downwards_surface_weight)
        if self.n_observers_per_side < 2:
            raise ValueError("n_observers_per_side must be at least 2.")
        if not np.isfinite(self.size) or self.size <= 0.0:
            raise ValueError("size must be finite and positive.")
        if not np.isfinite(self.contour_level):
            raise ValueError("contour_level must be finite.")
        if (
            not np.isfinite(self.downwards_surface_weight)
            or self.downwards_surface_weight < 0.0
        ):
            raise ValueError(
                "downwards_surface_weight must be finite and non-negative."
            )
        self.min_thrust = float(min_thrust)
        if not np.isfinite(self.min_thrust) or self.min_thrust <= 0.0:
            raise ValueError("min_thrust must be finite and positive.")
        self.material_density = float(material_density)
        self.material_strength = float(material_strength)
        if not np.isfinite(self.material_density) or self.material_density <= 0.0:
            raise ValueError("material_density must be finite and positive.")
        if not np.isfinite(self.material_strength) or self.material_strength <= 0.0:
            raise ValueError("material_strength must be finite and positive.")
        self.parametrization = parametrization.strip().lower()
        self.parametrization_kwargs = dict(parametrization_kwargs or {})
        self.n_airfoils = n_airfoils
        self.airfoil_interpolation = str(airfoil_interpolation).strip().lower()
        if self.airfoil_interpolation not in {'coordinates', 'latent'}:
            raise ValueError(
                'airfoil_interpolation must be "coordinates" or "latent".'
            )
        self.pca_path = pca_path
        self.n_pca_components = n_pca_components
        self.n_sections = int(n_sections)
        if self.n_airfoils > self.n_sections:
            raise ValueError("n_airfoils must not exceed n_sections.")
        self.n_blades = int(n_blades)
        self.bpm_turbulence_length_scale = float(bpm_turbulence_length_scale)
        self.bpm_turbulence_intensity = float(bpm_turbulence_intensity)
        self.observer_batch_size = observer_batch_size
        self.candidate_callback = candidate_callback
        self.r_hub = float(r_hub)
        self.r_tip = float(r_tip)
        if not np.isfinite(self.r_hub) or not np.isfinite(self.r_tip):
            raise ValueError("Geometry radii must be finite.")
        if not 0.0 < self.r_hub < self.r_tip - 0.002:
            raise ValueError(
                "Geometry radii must satisfy 0 < r_hub < r_tip - 0.002 m."
            )
        self.hub_to_tip_ratio = self.r_hub / self.r_tip
        self.r_tip_bounds = _validate_optional_bounds(
            r_tip_bounds,
            name="r_tip_bounds",
            lower_limit=self.r_hub + 0.002,
        )
        if self.parametrization == "apc_bezier" and self.r_tip_bounds is not None:
            raise ValueError(
                "r_tip_bounds must be omitted for apc_bezier: tip radius is "
                "derived from the selected c/R distribution and target area."
            )
        self.reference_planform_area: float | None = None
        self.reference_planform_distribution: (
            tuple[np.ndarray, np.ndarray] | None
        ) = None
        self.reference_tip_radius: float | None = None
        self.reference_twist_bounds: tuple[float, float] | None = None
        
        # Generate bounds based on parametrization mode
        if self.parametrization == 'pca':
            self.parametrization_kwargs['pca_path'] = self.pca_path
            self.parametrization_kwargs['n_pca_components'] = self.n_pca_components
        elif self.parametrization == 'nurbs':
            self.parametrization_kwargs.setdefault(
                'n_nurbs_control_points',
                DEFAULT_NURBS_CONTROL_POINTS,
            )
        elif self.parametrization in {'area_spline', 'apc_bezier'}:
            self._configure_area_spline_reference()
        
        shape_bounds = generate_bounds(
            parametrization=self.parametrization,
            latent_dim=self.gan.latent_dim,
            noise_dim=getattr(self.gan, 'noise_dim', 0),
            n_airfoils=self.n_airfoils,
            latent_bounds=self.gan.bounds,
            **self.parametrization_kwargs
        )
        self.shape_dim = int(shape_bounds.shape[0])
        complete_bounds = [shape_bounds]
        self.rpm_index: int | None = None
        self.r_tip_index: int | None = None
        if self.r_tip_bounds is not None:
            self.r_tip_index = sum(len(values) for values in complete_bounds)
            complete_bounds.append(np.asarray([self.r_tip_bounds], dtype=float))

        self.bounds = torch.tensor(
            np.vstack(complete_bounds).T,
            dtype=torch.float64,
            device=self.device,
        )
        
        self.dim = self.bounds.shape[1]
        largest_tip_radius = (
            self.r_tip
            if self.r_tip_bounds is None
            else self.r_tip_bounds[1]
        )
        if self.sphere_radius <= largest_tip_radius:
            raise ValueError(
                "sphere_radius must be greater than the largest blade tip radius."
            )
        self.hemisphere_observers = fibonacci_downward_hemisphere(
            radius=self.sphere_radius,
            n_points=self.n_downward_hemisphere_observers,
        )
        self.acoustic_area_observers = uniform_observer_grid(
            size=self.size,
            nx=self.n_observers_per_side,
            ny=self.n_observers_per_side,
        )
        self.r_observers = np.vstack((
            self.hemisphere_observers,
            self.acoustic_area_observers,
        ))

    def _configure_area_spline_reference(self) -> None:
        """Load active-span reference area and twist envelope for area splines."""
        reference_path_value = self.parametrization_kwargs.get(
            "reference_blade_path"
        )
        if reference_path_value is None:
            raise ValueError(
                "reference_blade_path is required for reference-area "
                "parametrizations."
            )
        reference_path = Path(reference_path_value)
        if not reference_path.is_file():
            raise FileNotFoundError(
                f"Reference blade dictionary not found: {reference_path}"
            )
        with reference_path.open("rb") as handle:
            reference = pickle.load(handle)
        if not isinstance(reference, Mapping):
            raise ValueError("Reference blade pickle must contain a mapping.")

        try:
            radii = np.asarray(reference["r"], dtype=float)
            chords = np.asarray(reference["chord"], dtype=float)
            twists = np.asarray(reference["twist"], dtype=float)
            hub_radius = float(reference["hub_radius"])
            tip_radius = float(reference["tip_radius"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                "Reference blade must contain valid r, chord, twist, "
                "hub_radius, and tip_radius values."
            ) from exc
        if (
            radii.ndim != 1
            or chords.shape != radii.shape
            or twists.shape != radii.shape
            or len(radii) < 2
            or not np.all(np.isfinite(radii))
            or not np.all(np.isfinite(chords))
            or not np.all(np.isfinite(twists))
            or np.any(np.diff(radii) <= 0.0)
        ):
            raise ValueError(
                "Reference r, chord, and twist must be finite one-dimensional "
                "arrays on a strictly increasing radial grid."
            )
        if not radii[0] <= hub_radius < tip_radius <= radii[-1]:
            raise ValueError(
                "Reference hub/tip radii must lie within its radial grid."
            )
        if not hub_radius <= self.r_hub < tip_radius:
            raise ValueError(
                "Configured r_hub must lie between the reference blade's "
                "hub and tip radii for the selected parametrization."
            )
        reference_r_over_R = radii / tip_radius
        nominal_lower = (self.r_hub + 0.001) / self.r_tip
        nominal_upper = (self.r_tip - 0.001) / self.r_tip
        area_grid = np.concatenate((
            [nominal_lower],
            reference_r_over_R[
                (reference_r_over_R > nominal_lower)
                & (reference_r_over_R < nominal_upper)
            ],
            [nominal_upper],
        ))
        area_radii = area_grid * tip_radius
        area_chords = np.interp(area_grid, reference_r_over_R, chords)
        reference_area = float(np.trapezoid(area_chords, x=area_radii))
        if not np.isfinite(reference_area) or reference_area <= 0.0:
            raise ValueError("Reference blade planform area must be positive.")

        aerodynamic_mask = (radii > hub_radius) & (radii < tip_radius)
        aerodynamic_twists = twists[aerodynamic_mask]
        if aerodynamic_twists.size == 0:
            raise ValueError(
                "Reference blade needs at least one aerodynamic twist station."
            )
        twist_lower = float(np.min(aerodynamic_twists))
        twist_upper = float(np.max(aerodynamic_twists))
        if twist_upper <= twist_lower:
            raise ValueError(
                "Reference blade twist must span more than one angle."
            )

        self.reference_planform_area = reference_area
        self.reference_planform_distribution = (
            reference_r_over_R,
            chords.copy(),
        )
        self.reference_tip_radius = tip_radius
        self.reference_twist_bounds = (twist_lower, twist_upper)
        self.parametrization_kwargs["reference_blade_path"] = reference_path

    def decode_design_variables(
        self,
        x: torch.Tensor | np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Split designs into shape parameters, nominal RPM, and tip radii."""
        if torch.is_tensor(x):
            values = x.detach().cpu().numpy()
        else:
            values = np.asarray(x, dtype=float)
        if values.ndim == 1:
            values = values[np.newaxis, :]
        if values.ndim != 2:
            raise ValueError("x must be a one- or two-dimensional array.")
        if values.shape[1] != self.dim:
            raise ValueError(
                f"Expected {self.dim} design variables, got {values.shape[1]}."
            )

        batch_size = values.shape[0]
        shape_parameters = values[:, :self.shape_dim]
        rpms = np.full(batch_size, self.rpm, dtype=float)
        if self.parametrization == "apc_bezier":
            tip_radii = np.asarray([
                self._apc_bezier_tip_radius(shape)
                for shape in shape_parameters
            ])
        else:
            tip_radii = (
                np.full(batch_size, self.r_tip, dtype=float)
                if self.r_tip_index is None
                else values[:, self.r_tip_index]
            )
        return shape_parameters, rpms, tip_radii

    def generate_blade_dicts(
        self,
        x: torch.Tensor | np.ndarray,
    ) -> list[dict[str, Any]]:
        """Reconstruct geometries and resolve each design's operating RPM."""
        shape_parameters, rpms, tip_radii = self.decode_design_variables(x)
        blade_dicts = []
        for shape, rpm, tip_radius in zip(shape_parameters, rpms, tip_radii):
            blade_dict = self._generate_blade_dict(shape, rpm, tip_radius)
            propeller = Propeller(
                geometry=blade_dict,
                environment=self.environment,
                simulation=self.simulation,
            )
            selected_rpm, _, _ = self._select_rpm_for_thrust(propeller)
            blade_dict["design_rpm"] = selected_rpm
            blade_dicts.append(blade_dict)
        return blade_dicts

    def __call__(
        self,
        x: torch.Tensor,
        *,
        run_index: int | None = None,
        generation: int | None = None,
        evaluation_start: int | None = None,
    ) -> torch.Tensor:
        """Evaluate the objectives and constraints for input parameters.

        Returns objectives and constraints for each blade configuration:
        - Figure of merit (higher is better)
        - Negative downward-hemisphere acoustic intensity contribution
        - Constraint: min_thrust - actual_thrust (feasible when <= 0)
        - Constraint: max stress margin (feasible when <= 0)

        Args:
            x: Tensor of blade parameters with shape (batch_size, n_params).
            run_index: One-based optimization run number, when available.
            generation: One-based Pymoo generation number, when available.
            evaluation_start: One-based number assigned to the first candidate.

        Returns:
            Tensor of shape (batch_size, 4) with
            [FoM, -I_a_down, thrust_margin, stress_margin], where I_a_down is
            in W/m^2.
        """
        outputs: list[list[float]] = []
        shape_parameters, rpms, tip_radii = self.decode_design_variables(x)
        batch_size = len(shape_parameters)

        for idx, (shape, rpm, tip_radius) in enumerate(
            zip(shape_parameters, rpms, tip_radii)
        ):
            error_message: str | None = None
            blade_dict: Mapping[str, Any] = {
                "hub_radius": self._hub_radius_for_tip(float(tip_radius)),
                "tip_radius": float(tip_radius),
                "design_rpm": float(rpm),
            }
            try:
                blade_dict = self._generate_blade_dict(
                    shape,
                    float(rpm),
                    float(tip_radius),
                )
                propeller = Propeller(
                    geometry=blade_dict,
                    environment=self.environment,
                    simulation=self.simulation,
                )
                rpm, bemt, performance = self._select_rpm_for_thrust(propeller)
                blade_dict["design_rpm"] = float(rpm)
                thrust = performance.thrust
                figure_of_merit = performance.figure_of_merit

                f1a = F1A(propeller=propeller, bemt=bemt)
                f1a.run(
                    observers=self.r_observers,
                    observer_duration=self.simulation.observer_duration,
                    n_observer_times=self.simulation.n_timesteps,
                    observer_batch_size=self.observer_batch_size,
                )
                bpm = BPM(
                    propeller=propeller,
                    bemt=bemt,
                    kinematics=f1a.kinematics,
                    turbulence_length_scale=self.bpm_turbulence_length_scale,
                    turbulence_intensity=self.bpm_turbulence_intensity,
                )
                bpm.run(
                    observers=self.r_observers,
                    observer_duration=self.simulation.observer_duration,
                    n_observer_times=self.simulation.n_timesteps,
                    observer_batch_size=self.observer_batch_size,
                )

                # F1A and BPM are treated as incoherent sources, so their
                # mean-square pressures add.  Use unweighted OSPL because the
                # requested integral is defined in terms of physical pressure.
                total_mean_square_pressure = (
                    float(self.environment.p_ref) ** 2
                    * torch.sum(
                        torch.pow(
                            10.0,
                            torch.stack((f1a.ospl, bpm.ospl)) / 10.0,
                        ),
                        dim=0,
                    )
                )
                acoustic_intensity = (
                    get_downward_hemisphere_acoustic_intensity(
                        total_mean_square_pressure[
                            :self.n_downward_hemisphere_observers
                        ].detach().cpu().numpy(),
                        radius=self.sphere_radius,
                        density=self.environment.rho,
                        speed_of_sound=self.environment.a_inf,
                    )
                )
                total_oaspl = (
                    10.0
                    * torch.log10(
                        torch.sum(
                            torch.pow(
                                10.0,
                                torch.stack((f1a.oaspl, bpm.oaspl)) / 10.0,
                            ),
                            dim=0,
                        ).clamp_min(torch.finfo(f1a.oaspl.dtype).tiny)
                    )
                )
                acoustic_area_grid = (
                    total_oaspl[self.n_downward_hemisphere_observers:]
                    .detach()
                    .cpu()
                    .numpy()
                    .reshape(
                        self.n_observers_per_side,
                        self.n_observers_per_side,
                    )
                )
                mirrored_oaspl = np.vstack((
                    acoustic_area_grid[::-1, :],
                    acoustic_area_grid[1:, :],
                ))
                acoustic_area = get_oaspl_contour_area(
                    mirrored_oaspl,
                    self.contour_level,
                    self.size,
                    self.downwards_surface_weight,
                )
                stress_calc = BladeStressCalculator(propeller=propeller)
                sigma_c, sigma_b = stress_calc.compute_stress(
                    material_density=self.material_density,
                    bemt=bemt,
                )
                max_stress = (
                    np.nanmax(np.abs(sigma_b + sigma_c[:, np.newaxis])) / 1e6
                )
                values = np.array(
                    [
                        figure_of_merit,
                        acoustic_intensity,
                        thrust,
                        max_stress,
                        acoustic_area,
                    ],
                    dtype=float,
                )
                if not np.all(np.isfinite(values)):
                    raise ValueError(f"Non-finite evaluation results: {values}.")

                output = [
                    figure_of_merit,
                    -acoustic_intensity,
                    (self.min_thrust - thrust) / self.min_thrust,
                    (max_stress - self.material_strength)
                    / self.material_strength,
                ]
                outputs.append(output)
                print(
                    f"FoM = {figure_of_merit:.4f} | "
                    f"I_a,down = {acoustic_intensity:.6e} W/m^2 | "
                    f"RPM = {rpm:.0f} | "
                    f"Radius = {tip_radius:.4f} m | "
                    f"Weighted Acoustic Area @ {self.contour_level:g} "
                    f"dB(A) = {acoustic_area:.4f} m^2 | "
                    f"Thrust = {thrust:.4f} N | "
                    f"Max Stress = {max_stress:.2f} MPa"
                )
            except Exception as e:
                print(f"Error processing blade {idx}: {e}")
                print(shape)
                error_message = str(e)
                figure_of_merit = 0.0
                # Keep the optimization penalty finite while reporting the
                # unavailable physical metric as NaN to callbacks/plots.
                acoustic_intensity = np.nan
                thrust = None
                max_stress = None
                output = [0.0, -1e6, 1.0, 10.0]
                outputs.append(output)

            evaluation_number = (
                None if evaluation_start is None else evaluation_start + idx
            )
            self._notify_candidate(
                CandidateEvaluation(
                    geometry=blade_dict,
                    rpm=float(rpm),
                    tip_radius=float(tip_radius),
                    figure_of_merit=float(figure_of_merit),
                    acoustic_intensity=float(acoustic_intensity),
                    thrust=None if thrust is None else float(thrust),
                    max_stress=(
                        None if max_stress is None else float(max_stress)
                    ),
                    feasible=(
                        error_message is None
                        and output[2] <= 0.0
                        and output[3] <= 0.0
                    ),
                    violates_thrust=(
                        error_message is None and output[2] > 0.0
                    ),
                    violates_stress=(
                        error_message is None and output[3] > 0.0
                    ),
                    error=error_message,
                    run_index=run_index,
                    generation=generation,
                    evaluation_number=evaluation_number,
                    batch_index=idx + 1,
                    batch_size=batch_size,
                )
            )
        return torch.tensor(outputs, dtype=torch.float64, device=self.device)

    def _select_rpm_for_thrust(
        self,
        propeller: Propeller,
    ) -> tuple[float, BEMT, Any]:
        """Return the lowest thrust-feasible RPM within the configured bracket.

        The returned upper endpoint is known to be feasible to within
        ``rpm_search_tolerance``. If the upper RPM cannot meet the target, it is
        returned so the outer thrust constraint can mark the design infeasible.
        """

        def evaluate(rpm: float) -> tuple[BEMT, Any]:
            bemt = BEMT(
                propeller=propeller,
                rpm=float(rpm),
                v_inf=self.v_inf,
            )
            return bemt, bemt.performance_for()

        if self.rpm_bounds is None:
            bemt, performance = evaluate(self.rpm)
            return self.rpm, bemt, performance

        lower, upper = self.rpm_bounds
        lower_bemt, lower_performance = evaluate(lower)
        if float(lower_performance.thrust) >= self.min_thrust:
            return lower, lower_bemt, lower_performance

        upper_bemt, upper_performance = evaluate(upper)
        if float(upper_performance.thrust) < self.min_thrust:
            return upper, upper_bemt, upper_performance

        for _ in range(self.rpm_search_max_iterations):
            if upper - lower <= self.rpm_search_tolerance:
                break
            midpoint = 0.5 * (lower + upper)
            midpoint_bemt, midpoint_performance = evaluate(midpoint)
            if float(midpoint_performance.thrust) >= self.min_thrust:
                upper = midpoint
                upper_bemt = midpoint_bemt
                upper_performance = midpoint_performance
            else:
                lower = midpoint

        return upper, upper_bemt, upper_performance

    def _generate_blade_dict(
        self,
        shape_parameters: np.ndarray,
        rpm: float,
        tip_radius: float,
    ) -> dict[str, Any]:
        hub_radius = self._hub_radius_for_tip(tip_radius)
        generator_mode = self.parametrization
        generator_parameters = np.asarray(shape_parameters, dtype=float)
        generator_kwargs = self.parametrization_kwargs
        if self.parametrization == "area_spline":
            (
                generator_parameters,
                generator_kwargs,
            ) = self._area_spline_generator_input(generator_parameters)
            generator_mode = "nurbs"
        elif self.parametrization == "apc_bezier":
            (
                generator_parameters,
                generator_kwargs,
            ) = self._apc_bezier_generator_input(
                generator_parameters,
                hub_radius=hub_radius,
                tip_radius=tip_radius,
            )
            generator_mode = "nurbs"

        generated = generate_blade_dict(
            x=generator_parameters,
            parametrization=generator_mode,
            gan=self.gan,
            r_hub=hub_radius,
            r_tip=tip_radius,
            n_sections=self.n_sections,
            n_blades=self.n_blades,
            parametrization_kwargs=generator_kwargs,
            n_airfoils=self.n_airfoils,
            airfoil_interpolation=self.airfoil_interpolation,
        )
        if isinstance(generated, list):
            if len(generated) != 1:
                raise ValueError(
                    "Expected one blade dictionary for one design candidate."
                )
            generated = generated[0]
        blade_dict = dict(generated)
        if self.parametrization == "area_spline":
            blade_dict = self._align_sections_midchord(blade_dict)
            blade_dict = self._normalize_planform_area(blade_dict)
        elif self.parametrization == "apc_bezier":
            blade_dict = self._align_sections_midchord(blade_dict)
            blade_dict = self._annotate_apc_planform(blade_dict)
        blade_dict["design_rpm"] = float(rpm)
        return blade_dict

    def _hub_radius_for_tip(self, tip_radius: float) -> float:
        """Return the candidate hub radius for the active parametrization."""
        if self.parametrization == "apc_bezier":
            return self.hub_to_tip_ratio * float(tip_radius)
        return self.r_hub

    @staticmethod
    def _align_sections_midchord(
        blade_dict: dict[str, Any],
    ) -> dict[str, Any]:
        """Place the twisted geometric midchord of every section on the axis."""
        chords = np.asarray(blade_dict["chord"], dtype=float)
        twists = np.asarray(blade_dict["twist"], dtype=float)
        if (
            chords.ndim != 1
            or twists.shape != chords.shape
            or not np.all(np.isfinite(chords))
            or not np.all(np.isfinite(twists))
        ):
            raise ValueError(
                "Generated chord and twist must be finite matching vectors."
            )

        theta = np.radians(twists)
        half_chord = 0.5 * chords
        aligned = dict(blade_dict)
        # bladeGeometry places a section as x = -sweep + x_body and
        # z = rake + z_body.  These offsets therefore put the chord-line point
        # (x/c, z/c) = (0.5, 0.0) at (0, 0) after twist is applied.
        aligned["sweep"] = half_chord * np.cos(theta)
        aligned["rake"] = half_chord * np.sin(theta)
        aligned["section_alignment"] = "midchord"
        return aligned

    def _area_spline_generator_input(
        self,
        shape_parameters: np.ndarray,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Map normalized area-spline variables to PropGen NURBS inputs."""
        n_control_points = int(
            self.parametrization_kwargs.get("n_spline_control_points", 6)
        )
        code_dim = int(self.gan.latent_dim) + int(
            getattr(self.gan, "noise_dim", 0)
        )
        n_airfoil_parameters = self.n_airfoils * code_dim
        n_chord_variables = n_control_points
        expected_size = (
            n_airfoil_parameters + n_chord_variables + n_control_points
        )
        if shape_parameters.shape != (expected_size,):
            raise ValueError(
                f"Expected {expected_size} area-spline shape parameters, got "
                f"{shape_parameters.shape}."
            )

        airfoil_parameters = shape_parameters[:n_airfoil_parameters]
        chord_coordinates = shape_parameters[
            n_airfoil_parameters:n_airfoil_parameters + n_chord_variables
        ]
        twist_coordinates = shape_parameters[
            n_airfoil_parameters + n_chord_variables:
        ]

        chord_control_points = _single_peak_chord_controls(
            chord_coordinates
        )

        if self.reference_twist_bounds is None:
            raise RuntimeError("Area-spline reference twist bounds are not set.")
        twist_lower, twist_upper = self.reference_twist_bounds
        twist_control_points = _monotonic_twist_controls(
            twist_coordinates,
            lower=twist_lower,
            upper=twist_upper,
        )

        generator_parameters = np.concatenate((
            airfoil_parameters,
            chord_control_points,
            twist_control_points,
        ))
        generator_kwargs = dict(self.parametrization_kwargs)
        generator_kwargs["n_nurbs_control_points"] = n_control_points
        return generator_parameters, generator_kwargs

    def _apc_bezier_generator_input(
        self,
        shape_parameters: np.ndarray,
        *,
        hub_radius: float,
        tip_radius: float,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Map APC-bounded variables to global Bezier chord/twist controls."""
        n_control_points = int(
            self.parametrization_kwargs.get("n_bezier_control_points", 10)
        )
        if n_control_points != 10:
            raise ValueError(
                "n_bezier_control_points must be 10 for the APC-inferred "
                "degree-9 parametrization."
            )
        code_dim = int(self.gan.latent_dim) + int(
            getattr(self.gan, "noise_dim", 0)
        )
        n_airfoil_parameters = self.n_airfoils * code_dim
        n_chord_variables = n_control_points + 1
        n_twist_variables = 4
        expected_size = (
            n_airfoil_parameters + n_chord_variables + n_twist_variables
        )
        if shape_parameters.shape != (expected_size,):
            raise ValueError(
                f"Expected {expected_size} APC-Bezier shape parameters, got "
                f"{shape_parameters.shape}."
            )

        airfoil_parameters = shape_parameters[:n_airfoil_parameters]
        chord_coordinates = shape_parameters[
            n_airfoil_parameters:n_airfoil_parameters + n_chord_variables
        ]
        twist_parameters = shape_parameters[
            n_airfoil_parameters + n_chord_variables:
        ]
        chord_over_radius_controls = _apc_bezier_chord_controls(
            chord_coordinates
        )
        chord_control_points = tip_radius * chord_over_radius_controls
        twist_control_points = _apc_inverse_twist_controls(
            twist_parameters,
            r_hub=hub_radius,
            r_tip=tip_radius,
            n_control_points=n_control_points,
        )

        generator_parameters = np.concatenate((
            airfoil_parameters,
            chord_control_points,
            twist_control_points,
        ))
        generator_kwargs = dict(self.parametrization_kwargs)
        generator_kwargs["n_nurbs_control_points"] = n_control_points
        # Degree n-1 with n controls is one global Bezier polynomial. Do not
        # apply PropGen's separate piecewise tip closure: the APC-inferred tip
        # control ratio already supplies the taper without a curvature break.
        generator_kwargs["nurbs_degree"] = n_control_points - 1
        for key in (
            "nurbs_tip_closure_start_fraction",
            "nurbs_tip_closure_p",
            "nurbs_tip_closure_q",
        ):
            generator_kwargs.pop(key, None)
        return generator_parameters, generator_kwargs

    def _apc_bezier_tip_radius(
        self,
        shape_parameters: np.ndarray,
    ) -> float:
        """Derive radius so the selected c/R curve has the target blade area."""
        if self.reference_planform_area is None:
            raise RuntimeError("APC-Bezier reference planform area is not set.")
        n_control_points = int(
            self.parametrization_kwargs.get("n_bezier_control_points", 10)
        )
        code_dim = int(self.gan.latent_dim) + int(
            getattr(self.gan, "noise_dim", 0)
        )
        n_airfoil_parameters = self.n_airfoils * code_dim
        chord_coordinates = np.asarray(shape_parameters, dtype=float)[
            n_airfoil_parameters:n_airfoil_parameters + n_control_points + 1
        ]
        chord_over_radius_controls = _apc_bezier_chord_controls(
            chord_coordinates
        )
        radius = _radius_for_planform_area(
            chord_over_radius_controls,
            target_area=self.reference_planform_area,
            hub_radius_fraction=self.hub_to_tip_ratio,
            n_sections=self.n_sections,
        )
        if radius >= self.sphere_radius:
            raise ValueError(
                f"Derived tip radius {radius:.6g} m must be smaller than the "
                f"observer-sphere radius {self.sphere_radius:.6g} m."
            )
        return radius

    def _annotate_apc_planform(
        self,
        blade_dict: dict[str, Any],
    ) -> dict[str, Any]:
        """Record and verify the area of a radius-scaled c/R planform."""
        if self.reference_planform_area is None:
            raise RuntimeError("APC-Bezier reference planform area is not set.")
        radii = np.asarray(blade_dict["r"], dtype=float)
        chords = np.asarray(blade_dict["chord"], dtype=float)
        tip_radius = float(blade_dict["tip_radius"])
        area = float(np.trapezoid(chords, x=radii))
        if not np.isclose(
            area,
            self.reference_planform_area,
            rtol=2e-10,
            atol=1e-14,
        ):
            raise RuntimeError(
                "Radius-scaled APC-Bezier planform did not preserve the "
                f"target area: {area:.12g} != "
                f"{self.reference_planform_area:.12g} m^2."
            )
        annotated = dict(blade_dict)
        annotated["chord_over_radius"] = chords / tip_radius
        annotated["planform_area"] = area
        annotated["reference_planform_area"] = self.reference_planform_area
        annotated["hub_to_tip_ratio"] = (
            float(blade_dict["hub_radius"]) / tip_radius
        )
        annotated["optimized_r_over_R_range"] = (
            float(radii[0] / tip_radius),
            float(radii[-1] / tip_radius),
        )
        return annotated

    def _normalize_planform_area(
        self,
        blade_dict: dict[str, Any],
    ) -> dict[str, Any]:
        """Match area over the optimized span to the same 10x7E r/R range."""
        if (
            self.reference_planform_distribution is None
            or self.reference_tip_radius is None
        ):
            raise RuntimeError("Area-spline reference planform is not set.")
        radii = np.asarray(blade_dict["r"], dtype=float)
        chords = np.asarray(blade_dict["chord"], dtype=float)
        tip_radius = float(blade_dict["tip_radius"])
        if (
            radii.ndim != 1
            or radii.size < 2
            or chords.shape != radii.shape
            or not np.all(np.isfinite(radii))
            or not np.all(np.isfinite(chords))
            or np.any(np.diff(radii) <= 0.0)
            or not np.isfinite(tip_radius)
            or tip_radius <= 0.0
        ):
            raise ValueError(
                "Generated r and chord must be finite matching vectors on a "
                "strictly increasing grid, and tip_radius must be positive."
            )

        optimized_r_over_R = radii / tip_radius
        reference_r_over_R, reference_chords = (
            self.reference_planform_distribution
        )
        lower = float(optimized_r_over_R[0])
        upper = float(optimized_r_over_R[-1])
        if (
            lower < reference_r_over_R[0]
            or upper > reference_r_over_R[-1]
            or upper <= lower
        ):
            raise ValueError(
                "Optimized r/R range lies outside the reference blade span."
            )

        reference_grid = np.concatenate((
            [lower],
            reference_r_over_R[
                (reference_r_over_R > lower)
                & (reference_r_over_R < upper)
            ],
            [upper],
        ))
        reference_area_radii = reference_grid * self.reference_tip_radius
        reference_area_chords = np.interp(
            reference_grid,
            reference_r_over_R,
            reference_chords,
        )
        target_area = float(
            np.trapezoid(reference_area_chords, x=reference_area_radii)
        )
        current_area = float(np.trapezoid(chords, x=radii))
        if not np.isfinite(current_area) or current_area <= 0.0:
            raise ValueError("Generated chord distribution has non-positive area.")
        if not np.isfinite(target_area) or target_area <= 0.0:
            raise ValueError("Reference optimized-span area must be positive.")

        scale = target_area / current_area
        normalized = dict(blade_dict)
        normalized["chord"] = chords * scale
        # Midchord-aligned offsets scale linearly with section chord.
        normalized["sweep"] = np.asarray(blade_dict["sweep"], dtype=float) * scale
        normalized["rake"] = np.asarray(blade_dict["rake"], dtype=float) * scale
        normalized["planform_area"] = float(
            np.trapezoid(normalized["chord"], x=radii)
        )
        normalized["reference_planform_area"] = target_area
        normalized["optimized_r_over_R_range"] = (lower, upper)
        return normalized

    def _notify_candidate(self, event: CandidateEvaluation) -> None:
        """Call the optional observer without changing optimization results."""
        if self.candidate_callback is None:
            return
        try:
            self.candidate_callback(event)
        except Exception as exc:
            self.candidate_callback = None
            warnings.warn(
                f"Candidate plotting failed and has been disabled: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )


def _validate_optional_bounds(
    bounds: tuple[float, float] | None,
    *,
    name: str,
    lower_limit: float,
) -> tuple[float, float] | None:
    if bounds is None:
        return None
    values = np.asarray(bounds, dtype=float)
    if values.shape != (2,) or not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must contain two finite values.")
    lower, upper = (float(value) for value in values)
    if lower <= lower_limit or upper <= lower:
        raise ValueError(
            f"{name} must satisfy {lower_limit} < lower < upper."
        )
    return lower, upper


def _apc_bezier_chord_controls(coordinates: np.ndarray) -> np.ndarray:
    """Build positive degree-9 Bezier controls for nondimensional ``c/R``."""
    values = np.asarray(coordinates, dtype=float)
    n_control_points = 10
    n_coordinates = n_control_points + 1
    if values.shape != (n_coordinates,) or not np.all(np.isfinite(values)):
        raise ValueError(
            "APC-Bezier chord coordinates must contain 11 finite values."
        )

    peak_fraction, peak_over_radius, root_ratio, tip_ratio = values[:4]
    if not 1.0 / 9.0 <= peak_fraction <= 5.0 / 9.0:
        raise ValueError("Chord peak fraction must lie within [1/9, 5/9].")
    if peak_over_radius <= 0.0:
        raise ValueError("Peak chord/radius ratio must be positive.")
    if not 0.0 < root_ratio <= 1.0:
        raise ValueError("Chord root/peak ratio must lie within (0, 1].")
    if not 0.0 < tip_ratio <= 1.0:
        raise ValueError("Chord tip/peak ratio must lie within (0, 1].")
    shape_coordinates = values[4:]
    if np.any((shape_coordinates < 0.0) | (shape_coordinates > 1.0)):
        raise ValueError("Chord shape coordinates must lie within [0, 1].")

    peak_index = int(np.clip(np.rint(9.0 * peak_fraction), 1, 5))
    n_left_shape_coordinates = peak_index - 1
    left_coordinates = shape_coordinates[:n_left_shape_coordinates]
    right_coordinates = shape_coordinates[n_left_shape_coordinates:]
    left_weights = (
        np.ones(1, dtype=float)
        if left_coordinates.size == 0
        else _simplex_weights(left_coordinates)
    )
    right_weights = _simplex_weights(right_coordinates)

    controls = np.empty(n_control_points, dtype=float)
    controls[0] = root_ratio
    controls[1:peak_index + 1] = (
        root_ratio + (1.0 - root_ratio) * np.cumsum(left_weights)
    )
    controls[peak_index + 1:] = (
        1.0 - (1.0 - tip_ratio) * np.cumsum(right_weights)
    )
    controls[peak_index] = 1.0
    controls[-1] = tip_ratio
    return peak_over_radius * controls


def _radius_for_planform_area(
    chord_over_radius_controls: np.ndarray,
    *,
    target_area: float,
    hub_radius_fraction: float,
    n_sections: int,
    section_margin: float = 0.001,
) -> float:
    """Solve for ``R`` at fixed hub/R so the blade reaches target area."""
    controls = np.asarray(chord_over_radius_controls, dtype=float)
    if (
        controls.ndim != 1
        or controls.size < 2
        or not np.all(np.isfinite(controls))
        or np.any(controls <= 0.0)
    ):
        raise ValueError("c/R controls must be a finite positive vector.")
    if not np.isfinite(target_area) or target_area <= 0.0:
        raise ValueError("Target planform area must be finite and positive.")
    if (
        not np.isfinite(hub_radius_fraction)
        or not 0.0 < hub_radius_fraction < 1.0
    ):
        raise ValueError("Hub-radius fraction must lie strictly between 0 and 1.")
    if n_sections < 2:
        raise ValueError("At least two radial sections are required.")
    if not np.isfinite(section_margin) or section_margin <= 0.0:
        raise ValueError("Section margin must be finite and positive.")

    degree = controls.size - 1
    indices = np.arange(controls.size)
    coefficients = np.asarray([
        float(comb(degree, int(index)))
        for index in indices
    ])

    def area(radius: float) -> float:
        r_hub = hub_radius_fraction * radius
        span = radius - r_hub
        s = np.linspace(
            section_margin / span,
            1.0 - section_margin / span,
            n_sections,
        )
        basis = (
            coefficients
            * s[:, np.newaxis] ** indices
            * (1.0 - s[:, np.newaxis]) ** (degree - indices)
        )
        chord_over_radius = basis @ controls
        radii = np.linspace(
            r_hub + section_margin,
            radius - section_margin,
            n_sections,
        )
        return float(np.trapezoid(radius * chord_over_radius, x=radii))

    lower = (
        2.0 * section_margin / (1.0 - hub_radius_fraction)
        + np.finfo(float).eps
    )
    upper = max(2.0 * lower, np.sqrt(target_area / np.min(controls)))
    while area(upper) < target_area:
        upper *= 2.0
        if upper > 100.0:
            raise RuntimeError("Could not bracket the area-matching tip radius.")
    for _ in range(80):
        midpoint = 0.5 * (lower + upper)
        if area(midpoint) < target_area:
            lower = midpoint
        else:
            upper = midpoint
    return 0.5 * (lower + upper)


def _apc_inverse_twist_controls(
    parameters: np.ndarray,
    *,
    r_hub: float,
    r_tip: float,
    n_control_points: int = 10,
) -> np.ndarray:
    """Sample the fitted decreasing inverse-power law at Bezier control nodes."""
    values = np.asarray(parameters, dtype=float)
    if values.shape != (4,) or not np.all(np.isfinite(values)):
        raise ValueError("APC inverse-twist parameters must be four finite values.")
    root_twist, tip_twist, exponent, offset = values
    if root_twist <= tip_twist:
        raise ValueError("Root twist must be greater than tip twist.")
    if exponent <= 0.0 or offset < 0.0:
        raise ValueError("Twist exponent must be positive and offset nonnegative.")
    if not np.isfinite(r_hub) or not np.isfinite(r_tip) or not 0.0 < r_hub < r_tip:
        raise ValueError("Twist radii must satisfy 0 < r_hub < r_tip.")
    if n_control_points < 2:
        raise ValueError("At least two twist control points are required.")

    root_fraction = r_hub / r_tip
    x = np.linspace(root_fraction, 1.0, n_control_points)
    shifted = x + offset
    tip_term = (1.0 + offset) ** (-exponent)
    denominator = shifted[0] ** (-exponent) - tip_term
    if not np.isfinite(denominator) or denominator <= 0.0:
        raise ValueError("Inverse-twist normalization is not positive and finite.")
    shape = (shifted ** (-exponent) - tip_term) / denominator
    controls = tip_twist + (root_twist - tip_twist) * shape
    controls[0] = root_twist
    controls[-1] = tip_twist
    return controls


def _single_peak_chord_controls(
    coordinates: np.ndarray,
) -> np.ndarray:
    """Map normalized coordinates to positive, single-peaked controls."""
    values = np.asarray(coordinates, dtype=float)
    n_control_points = values.size
    if values.ndim != 1 or n_control_points < 3:
        raise ValueError("Chord coordinates must contain at least 3 values.")
    if not np.all(np.isfinite(values)):
        raise ValueError("Chord coordinates must be finite.")

    clipped = np.clip(values, 0.0, 1.0)
    n_peak_locations = n_control_points - 2
    peak_offset = min(
        int(clipped[0] * n_peak_locations),
        n_peak_locations - 1,
    )
    peak_index = peak_offset + 1

    epsilon = np.finfo(float).eps
    upper_ratio = np.nextafter(1.0, 0.0)
    edge_ratios = np.clip(clipped[1:], epsilon, upper_ratio)
    controls = np.ones(n_control_points, dtype=float)
    for edge_index in range(peak_index - 1, -1, -1):
        controls[edge_index] = (
            controls[edge_index + 1] * edge_ratios[edge_index]
        )
    for edge_index in range(peak_index, n_control_points - 1):
        controls[edge_index + 1] = (
            controls[edge_index] * edge_ratios[edge_index]
        )

    # Only relative values matter because the physical curve is area-normalized.
    return controls / np.sum(controls)


def _monotonic_twist_controls(
    coordinates: np.ndarray,
    *,
    lower: float,
    upper: float,
) -> np.ndarray:
    """Map normalized coordinates to root-to-tip nonincreasing twist."""
    values = np.asarray(coordinates, dtype=float)
    n_control_points = values.size
    if values.ndim != 1 or n_control_points < 3:
        raise ValueError("Twist coordinates must contain at least 3 values.")
    if not np.all(np.isfinite(values)):
        raise ValueError("Twist coordinates must be finite.")
    if not np.isfinite(lower) or not np.isfinite(upper) or upper <= lower:
        raise ValueError("Twist bounds must be finite and strictly increasing.")

    clipped = np.clip(values, 0.0, 1.0)
    root_fraction = clipped[0]
    tip_fraction = root_fraction * clipped[1]
    drop_weights = _simplex_weights(clipped[2:])
    total_drop = root_fraction - tip_fraction

    normalized = np.empty(n_control_points, dtype=float)
    normalized[0] = root_fraction
    normalized[1:] = root_fraction - total_drop * np.cumsum(drop_weights)
    normalized[-1] = tip_fraction
    return lower + normalized * (upper - lower)


def _simplex_weights(coordinates: np.ndarray) -> np.ndarray:
    """Map n bounded coordinates to n+1 positive weights summing to one."""
    values = np.asarray(coordinates, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("Simplex coordinates must be a non-empty vector.")

    epsilon = np.finfo(float).eps
    clipped = np.clip(values, epsilon, 1.0 - epsilon)
    logits = np.concatenate((
        np.log(clipped / (1.0 - clipped)),
        [0.0],
    ))
    logits -= np.max(logits)
    weights = np.exp(logits)
    return weights / np.sum(weights)
