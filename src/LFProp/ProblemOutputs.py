from typing import Any, Dict, List

import numpy as np
import torch
from FastBEMT.JobParameters import LowFidelityParameters
from FastBEMT.Propeller import Propeller

from LFProp.Utils import compute_weighted_oaspl_countour_area, params_to_blade_dict, generate_bounds


class ProblemOutputs:
    """Compute low-fidelity propeller performance and acoustics outputs."""

    def __init__(
        self,
        params: LowFidelityParameters,
        gan: Any,
        n_observers_per_side: int,
        size: float,
        min_thrust: float,
    ) -> None:
        """Initialize the output evaluator.

        Args:
            params: Low-fidelity solver parameters.
            gan: GAN model used to decode airfoil parameters.
            n_observers_per_side: Grid resolution for observer positions.
            size: Extent of the observer grid in each direction.
            min_thrust: Minimum thrust constraint value.
        """
        self.params = params
        self.gan = gan
        self.n_observers_per_side = n_observers_per_side
        self.size = size
        self.min_thrust = min_thrust
        self.bounds = torch.tensor(generate_bounds(self.gan.latent_dim).T, dtype=torch.float64, device=self.params.device)
        self.dim = 4 + 3 + 2 * self.gan.latent_dim

        x_range = np.linspace(-size, size, n_observers_per_side)
        y_range = np.linspace(-size, size, n_observers_per_side)
        grid_x, grid_y = np.meshgrid(x_range, y_range)
        grid_z = np.zeros_like(grid_x)
        self.r_observers = np.stack(
            [grid_x.flatten(), grid_y.flatten(), grid_z.flatten()], axis=1
        )

        self.r_hub = 0.02794
        self.r_tip = 0.1245

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluate the objectives and constraints for input parameters.

        Args:
            x: Tensor of blade parameters.

        Returns:
            Tensor with [FoM, -area, min_thrust - thrust] for each blade.
        """
        print(x)
        outputs: List[List[float]] = []
        blade_dict_list = params_to_blade_dict(
            x.cpu().numpy(),
            gan=self.gan,
            r_hub=self.r_hub,
            r_tip=self.r_tip,
        )

        if not isinstance(blade_dict_list, list):
            blade_dict_list = [blade_dict_list]

        for blade_dict in blade_dict_list:
            propeller = Propeller(
                propeller_geometry=blade_dict,
                params=self.params,
                use_cuda_timing=False
            )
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
            area = compute_weighted_oaspl_countour_area(propeller, 70, 1)
            if area == 0:
                area += 100
            outputs.append([figure_of_merit, -area, self.min_thrust - thrust])
            print([figure_of_merit, -area, self.min_thrust - thrust])

        return torch.tensor(outputs, dtype=torch.float64, device=self.params.device)


