import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from FastBEMT import BEMT, BPM, Environment, F1A, Propeller, Simulation
from FastBEMT.Aeroacoustics import sum_spl_spectra, uniform_observer_grid
from FastBEMT.Utils import BladeStressCalculator
from PropGen.DictGenerator import generate_blade_dict

from .Utils import (
    DEFAULT_NURBS_CONTROL_POINTS,
    generate_bounds,
    get_oaspl_contour_area,
)


@dataclass(frozen=True, slots=True)
class CandidateEvaluation:
    """One completed candidate evaluation for progress reporting or plotting."""

    geometry: Mapping[str, Any]
    figure_of_merit: float
    contour_area: float
    thrust: float | None
    max_stress: float | None
    feasible: bool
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
        n_observers_per_side: int,
        size: float,
        min_thrust: float,
        material_strength: float,
        contour_level: int,
        downwards_surface_weight: float,
        parametrization: str = 'parametric',
        parametrization_kwargs: dict[str, Any] | None = None,
        pca_path: Path | None = None,
        n_pca_components: int = 3,
        n_sections: int = 30,
        n_blades: int = 2,
        v_inf: float = 0.0,
        bpm_turbulence_length_scale: float = 1,
        bpm_turbulence_intensity: float = 1e-4,
        bpm_alpha_stall: float = 15.0,
        observer_batch_size: int | None = 75,
        candidate_callback: Callable[[CandidateEvaluation], None] | None = None,
    ) -> None:
        """Initialize the output evaluator.

        Args:
            environment: FastBEMT environment properties.
            simulation: FastBEMT time discretization and compute device.
            rpm: Propeller rotational speed.
            gan: GAN model used to decode airfoil parameters.
            n_observers_per_side: Grid resolution for observer positions.
            size: Extent of the observer grid in each direction.
            min_thrust: Minimum thrust constraint value.
            material_strength: Maximum allowable stress in MPa.
            contour_level: Contour level for OASPL area calculation.
            downwards_surface_weight: Weight for downward-facing surface area.
            parametrization: Parametrization for blade dictionary generation (default: 'parametric').
            parametrization_kwargs: Additional keyword arguments to pass to generate_blade_dict.
            pca_path: Path to PCA data file (required for 'pca' parametrization).
            n_pca_components: Number of PCA components to use (default: 3).
            n_sections: Number of generated radial sections.
            n_blades: Number of propeller blades.
            v_inf: Freestream velocity passed to BEMT.
            bpm_turbulence_length_scale: BPM turbulence length scale.
            bpm_turbulence_intensity: BPM turbulence intensity.
            bpm_alpha_stall: BPM stall angle in degrees.
            observer_batch_size: Optional observer batch size for F1A and BPM.
            candidate_callback: Optional function called after every candidate.
        """
        self.environment = environment
        self.simulation = simulation
        self.rpm = float(rpm)
        self.v_inf = float(v_inf)
        self.device = simulation.device
        self.gan = gan
        self.n_observers_per_side = n_observers_per_side
        self.size = size
        self.min_thrust = min_thrust
        self.material_strength = material_strength
        self.parametrization = parametrization.strip().lower()
        self.parametrization_kwargs = dict(parametrization_kwargs or {})
        self.pca_path = pca_path
        self.n_pca_components = n_pca_components
        self.n_sections = int(n_sections)
        self.n_blades = int(n_blades)
        self.bpm_turbulence_length_scale = float(bpm_turbulence_length_scale)
        self.bpm_turbulence_intensity = float(bpm_turbulence_intensity)
        self.bpm_alpha_stall = float(bpm_alpha_stall)
        self.observer_batch_size = observer_batch_size
        self.candidate_callback = candidate_callback
        
        # Generate bounds based on parametrization mode
        if self.parametrization == 'pca':
            self.parametrization_kwargs['pca_path'] = self.pca_path
            self.parametrization_kwargs['n_pca_components'] = self.n_pca_components
        elif self.parametrization == 'nurbs':
            self.parametrization_kwargs.setdefault(
                'n_nurbs_control_points',
                DEFAULT_NURBS_CONTROL_POINTS,
            )
        
        self.bounds = torch.tensor(
            generate_bounds(
                parametrization=self.parametrization,
                latent_dim=self.gan.latent_dim,
                noise_dim=getattr(self.gan, 'noise_dim', 0),
                latent_bounds=self.gan.bounds,
                **self.parametrization_kwargs
            ).T,
            dtype=torch.float64,
            device=self.device,
        )
        
        self.dim = self.bounds.shape[1]
        self.contour_level = contour_level
        self.downwards_surface_weight = downwards_surface_weight
        self.worst_possible_area = (1 + self.downwards_surface_weight) * 2 * self.size ** 2

        self.r_observers = uniform_observer_grid(
            size=size,
            nx=n_observers_per_side,
            ny=n_observers_per_side,
        )

        self.r_hub = 0.02794
        self.r_tip = 0.127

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
        - Negative normalized area at OASPL contour (lower is better since negated)
        - Constraint: min_thrust - actual_thrust (feasible when <= 0)
        - Constraint: max stress margin (feasible when <= 0)

        Args:
            x: Tensor of blade parameters with shape (batch_size, n_params).
            run_index: One-based optimization run number, when available.
            generation: One-based Pymoo generation number, when available.
            evaluation_start: One-based number assigned to the first candidate.

        Returns:
            Tensor of shape (batch_size, 4) with [FoM, -area, thrust_margin, stress_margin].
        """
        outputs: list[list[float]] = []

        # Generate blade dictionaries from parameters
        generated_blades = generate_blade_dict(
            x=x.cpu().detach().numpy(),
            parametrization=self.parametrization,
            gan=self.gan,
            r_hub=self.r_hub,
            r_tip=self.r_tip,
            n_sections=self.n_sections,
            n_blades=self.n_blades,
            parametrization_kwargs=self.parametrization_kwargs,
        )
        blade_dict_list = (
            generated_blades
            if isinstance(generated_blades, list)
            else [generated_blades]
        )

        for idx, blade_dict in enumerate(blade_dict_list):
            error_message: str | None = None
            try:
                propeller = Propeller(
                    geometry=blade_dict,
                    environment=self.environment,
                    simulation=self.simulation,
                )
                bemt = BEMT(
                    propeller=propeller,
                    environment=self.environment,
                    rpm=self.rpm,
                    v_inf=self.v_inf,
                )
                performance = bemt.performance_for()
                thrust = performance.thrust
                figure_of_merit = performance.figure_of_merit

                f1a = F1A(propeller=propeller, bemt=bemt)
                f1a.run(
                    observers=self.r_observers,
                    observer_time_range=self.simulation.observer_time_range,
                    num_observer_times=self.simulation.num_obs_times,
                    observer_batch_size=self.observer_batch_size,
                )
                bpm = BPM(
                    propeller=propeller,
                    bemt=bemt,
                    kinematics=f1a.kinematics,
                    lt=self.bpm_turbulence_length_scale,
                    i=self.bpm_turbulence_intensity,
                    alpha_stall=self.bpm_alpha_stall,
                )
                bpm.run(
                    observers=self.r_observers,
                    observer_time_range=self.simulation.observer_time_range,
                    num_observer_times=self.simulation.num_obs_times,
                    observer_batch_size=self.observer_batch_size,
                )

                total_oaspl = (
                    sum_spl_spectra(
                        torch.stack((f1a.oaspl, bpm.oaspl)),
                        component_dim=0,
                    )
                    .detach()
                    .cpu()
                    .numpy()
                    .reshape(
                        self.n_observers_per_side,
                        self.n_observers_per_side,
                    )
                )
                mirrored_oaspl = np.vstack([
                    total_oaspl[::-1, :],
                    total_oaspl[1:, :],
                ])
                area = get_oaspl_contour_area(
                    mirrored_oaspl,
                    self.contour_level,
                    self.size,
                    self.downwards_surface_weight,
                )
                stress_calc = BladeStressCalculator(propeller=propeller)
                sigma_c, sigma_b = stress_calc.blade_stress_report(
                    material_rho=2700,
                    bemt=bemt,
                    show=False,
                )
                max_stress = (
                    np.nanmax(np.abs(sigma_b + sigma_c[:, np.newaxis])) / 1e6
                )
                values = np.array(
                    [figure_of_merit, area, thrust, max_stress],
                    dtype=float,
                )
                if not np.all(np.isfinite(values)):
                    raise ValueError(f"Non-finite evaluation results: {values}.")

                output = [
                    figure_of_merit,
                    -area / self.worst_possible_area,
                    (self.min_thrust - thrust) / self.min_thrust,
                    (max_stress - self.material_strength)
                    / self.material_strength,
                ]
                outputs.append(output)
                print(
                    f"FoM = {figure_of_merit:.4f} | "
                    f"Weighted Area @ {self.contour_level} dB(A) = "
                    f"{area:.4f} m^2 | "
                    f"Thrust = {thrust:.4f} N | "
                    f"Max Stress = {max_stress:.2f} MPa"
                )
            except Exception as e:
                print(f"Error processing blade {idx}: {e}")
                print(x[idx])
                error_message = str(e)
                figure_of_merit = 0.0
                area = self.worst_possible_area
                thrust = None
                max_stress = None
                output = [0.0, -1.0, 1.0, 10.0]
                outputs.append(output)

            evaluation_number = (
                None if evaluation_start is None else evaluation_start + idx
            )
            self._notify_candidate(
                CandidateEvaluation(
                    geometry=blade_dict,
                    figure_of_merit=float(figure_of_merit),
                    contour_area=float(area),
                    thrust=None if thrust is None else float(thrust),
                    max_stress=(
                        None if max_stress is None else float(max_stress)
                    ),
                    feasible=(
                        error_message is None
                        and output[2] <= 0.0
                        and output[3] <= 0.0
                    ),
                    error=error_message,
                    run_index=run_index,
                    generation=generation,
                    evaluation_number=evaluation_number,
                    batch_index=idx + 1,
                    batch_size=len(blade_dict_list),
                )
            )
        return torch.tensor(outputs, dtype=torch.float64, device=self.device)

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
