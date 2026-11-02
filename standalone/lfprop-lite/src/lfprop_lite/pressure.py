"""Reconstruct surface-edge pressure estimates at solved BEMT conditions."""

from dataclasses import dataclass

import aerosandbox as asb
import neuralfoil as nf
import numpy as np


@dataclass
class SurfacePressure:
    """Pressure and Cp at the stored contour points of every radial section.

    Cp = 1 - (Ue / Uinf)^2 is an incompressible Bernoulli estimate from
    NeuralFoil boundary-layer edge velocity, not a CFD surface-pressure solve.
    Pressure is gauge pressure relative to the local freestream, in Pa.
    Inactive hub/tip stations carry NaN; they are not pressure predictions.
    Endpoint values outside NeuralFoil's x/c range use constant extrapolation.
    """

    pressure_Pa: tuple[np.ndarray, ...]
    cp: tuple[np.ndarray, ...]
    x_over_c: np.ndarray
    upper_cp: np.ndarray
    lower_cp: np.ndarray


def surface_pressure(result) -> SurfacePressure:
    geometry = result.propeller.geometry
    config = result.bemt.neuralfoil_config
    x = np.asarray(nf.bl_x_points)
    upper = np.full((len(geometry["r"]), len(x)), np.nan)
    lower = upper.copy()
    pressures, coefficients = [], []
    active = result.propeller.aerodynamic_section_mask
    for index, profile in enumerate(geometry["airfoils"]):
        state = result.sections.iloc[index]
        cp = np.full(len(profile), np.nan)
        if active[index]:
            query = asb.Airfoil(coordinates=profile).get_aero_from_neuralfoil(
                alpha=float(state.angle_of_attack_deg),
                Re=float(state.reynolds_number),
                mach=float(state.mach_number),
                model_size=config.model_size,
                n_crit=config.n_crit,
                xtr_upper=config.xtr_upper,
                xtr_lower=config.xtr_lower,
            )
            for side, output in (("upper", upper), ("lower", lower)):
                ue = np.array(
                    [
                        float(np.asarray(query[f"{side}_bl_ue/vinf_{j}"]).item())
                        for j in range(len(x))
                    ]
                )
                output[index] = 1 - ue**2
            leading_edge = int(np.argmin(profile[:, 0]))
            cp[: leading_edge + 1] = np.interp(
                profile[: leading_edge + 1, 0],
                x,
                upper[index],
            )
            cp[leading_edge + 1 :] = np.interp(
                profile[leading_edge + 1 :, 0],
                x,
                lower[index],
            )
        q = 0.5 * result.propeller.environment.rho * float(state.relative_velocity) ** 2
        coefficients.append(cp)
        pressures.append(cp * q)
    return SurfacePressure(tuple(pressures), tuple(coefficients), x.copy(), upper, lower)
