from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from FastBEMT.JobParameters import LowFidelityParameters
from FastBEMT.Propeller import Propeller
from FastBEMT.Stress import BladeStressCalculator

from LFProp.Utils import (
    get_oaspl_contour_area,
#     generate_bounds,
#     params_to_blade_dict,
)

from PropGen.Utils import generate_bounds, params_to_blade_dict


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
        downwards_surface_weight: float
    ) -> None:
        """Initialize the output evaluator.

        Args:
            params: Low-fidelity solver parameters.
            gan: GAN model used to decode airfoil parameters.
            n_observers_per_side: Grid resolution for observer positions.
            size: Extent of the observer grid in each direction.
            min_thrust: Minimum thrust constraint value.
            material_strength: Maximum allowable stress in MPa.
        """
        self.params = params
        self.gan = gan
        self.n_observers_per_side = n_observers_per_side
        self.size = size
        self.min_thrust = min_thrust
        self.material_strength = material_strength
        # self.bounds = torch.tensor(generate_bounds(self.gan.latent_dim).T, dtype=torch.float64, device=self.params.device)
        self.bounds = torch.tensor(generate_bounds(pca_path = Path('../Datasets/APC_PCA.npz'), 
                                                   n_pca_components=3, 
                                                   latent_dim=self.gan.latent_dim).T, 
                                                   dtype=torch.float64, 
                                                   device=self.params.device)
        self.dim = self.bounds.shape[1]
        self.contour_level = contour_level
        self.downwards_surface_weight = downwards_surface_weight
        self.worst_possible_area = (1 + self.downwards_surface_weight) * 2 * self.size ** 2

        x_range = np.linspace(-size, size, n_observers_per_side)
        y_range = np.linspace(0, size, n_observers_per_side)
        grid_x, grid_y = np.meshgrid(x_range, y_range)
        grid_z = np.zeros_like(grid_x)
        self.r_observers = np.stack(
            [grid_x.flatten(), grid_y.flatten(), grid_z.flatten()], axis=1
        )

        self.r_hub = 0.02794
        self.r_tip = 0.127

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluate the objectives and constraints for input parameters.

        Args:
            x: Tensor of blade parameters.

        Returns:
            Tensor with [FoM, -area, min_thrust - thrust] for each blade.
        """
        outputs: List[List[float]] = []
        # blade_dict_list = params_to_blade_dict(
        #     x.cpu().numpy(),
        #     gan=self.gan,
        #     r_hub=self.r_hub,
        #     r_tip=self.r_tip,
        # )

        blade_dict_list = params_to_blade_dict(
            x.cpu().numpy(),
            gan=self.gan,
            r_hub=self.r_hub,
            r_tip=self.r_tip,
            pca_path = Path('../Datasets/APC_PCA.npz'), 
            n_pca_components=3, 
            latent_dim=self.gan.latent_dim
        )

        if not isinstance(blade_dict_list, list):
            blade_dict_list = [blade_dict_list]

        for idx, blade_dict in enumerate(blade_dict_list):
            propeller = Propeller(
                propeller_geometry=blade_dict,
                params=self.params,
                use_cuda_timing=False
            )
            try:
                propeller.run_bemt(v_inf=0.0)
                thrust, _torque, ct, cq = propeller.compute_total_forces()
                figure_of_merit = ct ** (3 / 2) / cq / np.sqrt(2)
                propeller.run_aeroacoustics(
                    observer_positions=self.r_observers,
                    lt=1,
                    i=1e-3,
                    alpha_stall=12.5,
                    keep_bpm_components=False,
                )
                propeller.postprocess()
                propeller.third_octave_total_oaspl = propeller.third_octave_total_oaspl.reshape(self.n_observers_per_side, self.n_observers_per_side)
                area = get_oaspl_contour_area(propeller, self.contour_level, self.downwards_surface_weight)
                stress_calc = BladeStressCalculator(propeller=propeller)
                sigma_c, sigma_b = stress_calc.blade_stress_report(material_rho=2700, show = False)

                stress_margin = np.max(sigma_c + np.max(np.abs(sigma_b), axis=1)) / 1e6 - self.material_strength
                outputs.append([figure_of_merit, -area/self.worst_possible_area, self.min_thrust - thrust, stress_margin])
                print(
                    f"FoM = {figure_of_merit:.4f} | "
                    f"Weighted Area @ 60 dB(A) = {area:.4f} m^2 | "
                    f"Thrust = {thrust:.4f} N | "
                    f"Max Stress = {np.max(sigma_c + np.max(np.abs(sigma_b), axis=1)) / 1e6:.2f} MPa"
                )
            except:
                print(x[idx])


        return torch.tensor(outputs, dtype=torch.float64, device=self.params.device)


