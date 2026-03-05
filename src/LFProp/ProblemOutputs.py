from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from FastBEMT.JobParameters import LowFidelityParameters
from FastBEMT.Propeller import Propeller
from FastBEMT.Stress import BladeStressCalculator

from PropGen.BladeDictGenerator import generate_blade_dict

from .Utils import get_oaspl_contour_area, generate_bounds


class ProblemOutputs:
    """Compute low-fidelity propeller performance and acoustics outputs."""

    def __init__(
        self,
        params: LowFidelityParameters,
        gan: Any,
        n_observers_per_side: int,
        size: float,
        min_thrust: float,
        material_strength: float,
        contour_level: int,
        downwards_surface_weight: float,
        parametrization: str = 'parametric',
        parametrization_kwargs: Optional[Dict[str, Any]] = None,
        pca_path: Optional[Path] = None,
        n_pca_components: int = 3,
    ) -> None:
        """Initialize the output evaluator.

        Args:
            params: Low-fidelity solver parameters.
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
        """
        self.params = params
        self.gan = gan
        self.n_observers_per_side = n_observers_per_side
        self.size = size
        self.min_thrust = min_thrust
        self.material_strength = material_strength
        self.parametrization = parametrization
        self.parametrization_kwargs = parametrization_kwargs
        self.pca_path = pca_path
        self.n_pca_components = n_pca_components
        
        # Generate bounds based on parametrization mode
        if self.parametrization == 'pca':
            self.parametrization_kwargs['pca_path'] = self.pca_path
            self.parametrization_kwargs['n_pca_components'] = self.n_pca_components

        if self.parametrization_kwargs is None:
            self.parametrization_kwargs = {}
        
        self.bounds = torch.tensor(
            generate_bounds(
                parametrization=self.parametrization,
                latent_dim=self.gan.latent_dim,
                **self.parametrization_kwargs
            ).T,
            dtype=torch.float64,
            device=self.params.device
        )
        
        self.dim = self.bounds.shape[1]
        self.contour_level = contour_level
        self.downwards_surface_weight = downwards_surface_weight
        self.worst_possible_area = (1 + self.downwards_surface_weight) * 2 * self.size ** 2

        # Create observer grid for noise evaluation
        # Grid extends from -size to size in x, and 0 to size in y (half-plane)
        x_range = np.linspace(-size, size, n_observers_per_side)
        y_range = np.linspace(0, size, n_observers_per_side)
        grid_x, grid_y = np.meshgrid(x_range, y_range)
        grid_z = np.zeros_like(grid_x)  # All observers at z=0 plane
        self.r_observers = np.stack(
            [grid_x.flatten(), grid_y.flatten(), grid_z.flatten()], axis=1
        )

        self.r_hub = 0.02794
        self.r_tip = 0.127

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluate the objectives and constraints for input parameters.

        Returns objectives and constraints for each blade configuration:
        - Figure of merit (higher is better)
        - Negative normalized area at OASPL contour (lower is better since negated)
        - Constraint: min_thrust - actual_thrust (must be >= 0)
        - Constraint: max stress margin (must be >= 0)

        Args:
            x: Tensor of blade parameters with shape (batch_size, n_params).

        Returns:
            Tensor of shape (batch_size, 4) with [FoM, -area, thrust_margin, stress_margin].
        """
        outputs: List[List[float]] = []

        # Generate blade dictionaries from parameters
        blade_dict_list = generate_blade_dict(
            x=x.cpu().detach().numpy(),
            parametrization=self.parametrization,
            gan=self.gan,
            r_hub=self.r_hub,
            r_tip=self.r_tip,
            **self.parametrization_kwargs
        )

        # Ensure blade_dict_list is always iterable (handle single blade case)
        if not isinstance(blade_dict_list, list):
            blade_dict_list = [blade_dict_list]

        for idx, blade_dict in enumerate(blade_dict_list):
            propeller = Propeller(
                geometry=blade_dict,
                params=self.params,
                use_cuda_timing=False
            )
            try:
                propeller.run_bemt(v_inf=0.0)
                thrust, _torque, ct, cq = propeller.compute_total_forces()
                figure_of_merit = np.sqrt(2 / np.pi) * ct**1.5 / 2 / np.pi / cq
                propeller.run_aeroacoustics(
                    observer_positions=self.r_observers,
                    lt=0.01,
                    i=5e-4,
                    alpha_stall=15,
                    keep_bpm_components=False,
                )
                propeller.postprocess()
                propeller.third_octave_total_oaspl = propeller.third_octave_total_oaspl.reshape(self.n_observers_per_side, self.n_observers_per_side)
                propeller.third_octave_total_oaspl = np.vstack([
                    propeller.third_octave_total_oaspl[::-1, :],     # Flip for negative y
                    propeller.third_octave_total_oaspl[1:, :]        # Original positive y, skip y=0 to avoid duplication
                ])
                area = get_oaspl_contour_area(propeller, self.contour_level, self.size, self.downwards_surface_weight)
                stress_calc = BladeStressCalculator(propeller=propeller)
                sigma_c, sigma_b = stress_calc.blade_stress_report(material_rho=2700, show = False)
                outputs.append([figure_of_merit, 
                                -area/self.worst_possible_area, 
                                (self.min_thrust - thrust) / self.min_thrust, 
                                (np.max(np.abs(sigma_b + sigma_c[:, np.newaxis])) / 1e6 - self.material_strength) / self.material_strength])
                print(
                    f"FoM = {figure_of_merit:.4f} | "
                    f"Weighted Area @ 60 dB(A) = {area:.4f} m^2 | "
                    f"Thrust = {thrust:.4f} N | "
                    f"Max Stress = {np.max(np.abs(sigma_b + sigma_c[:, np.newaxis])) / 1e6:.2f} MPa"
                )
            except Exception as e:
                print(f"Error processing blade {idx}: {e}")
                print(x[idx])
                outputs.append([0, -1, 0, 10])
                print(
                    f"FoM = {figure_of_merit:.4f} | "
                    f"Weighted Area @ 60 dB(A) = {area:.4f} m^2 | "
                    f"Thrust = {thrust:.4f} N | "
                    f"Max Stress = {np.max(np.abs(sigma_b + sigma_c[:, np.newaxis])) / 1e6:.2f} MPa"
                    "(Error)"
                )
        return torch.tensor(outputs, dtype=torch.float64, device=self.params.device)


