"""Contour surface fields at a frozen BEMT operating point, in Pa."""

from dataclasses import dataclass

import aerosandbox as asb
import neuralfoil as nf
import numpy as np

from .surface_shear import surface_shear


@dataclass
class SurfacePressure:
    pressure_Pa: tuple[np.ndarray, ...]
    cp: tuple[np.ndarray, ...]
    x_over_c: np.ndarray
    upper_cp: np.ndarray
    lower_cp: np.ndarray


@dataclass
class SurfaceShear:
    """Signed LE-to-TE wall shear; unavailable samples remain NaN.

    Native fields have shape [station, x/c]. Contour arrays match geometry.
    Reconstruction is a steady incompressible 2D estimate; see surface_shear.
    """

    shear_Pa: tuple[np.ndarray, ...]
    x_over_c: np.ndarray
    upper_shear_Pa: np.ndarray
    lower_shear_Pa: np.ndarray
    confidence: np.ndarray


def surface_fields(bemt, rpm=None, v_inf=None):
    rpm, v_inf = bemt.resolve_operating_point(rpm, v_inf)
    geometry = bemt.propeller.geometry
    states = bemt.solution_for(rpm, v_inf)
    x = np.asarray(nf.bl_x_points)
    pressure = np.full((len(states), 2, len(x)), np.nan)
    shear = pressure.copy()
    confidence = np.full(len(states), np.nan)
    # One full exact-state inference supplies both fields.
    table = surface_shear(bemt, rpm, v_inf)
    for (station, side), values in table.groupby(["station", "side"]):
        face = 0 if side == "upper" else 1
        pressure[station, face] = values.pressure_coefficient
        shear[station, face] = values.wall_shear_pa
        confidence[station] = values.confidence.iloc[0]
    contours_cp, contours_p, contours_tau = [], [], []
    for i, coordinates in enumerate(geometry["airfoils"]):
        normalized = asb.Airfoil(coordinates=coordinates).normalize().coordinates
        leading = int(np.argmin(normalized[:, 0]))
        cp, tau = np.full(len(coordinates), np.nan), np.full(len(coordinates), np.nan)
        for face, ids in ((0, slice(None, leading + 1)), (1, slice(leading + 1, None))):
            cp[ids] = np.interp(normalized[ids, 0], x, pressure[i, face])
            tau[ids] = np.interp(normalized[ids, 0], x, shear[i, face])
        q = 0.5 * bemt.environment.rho * states.iloc[i].relative_velocity ** 2
        contours_cp.append(cp)
        contours_p.append(cp * q)
        contours_tau.append(tau)
    return (
        SurfacePressure(
            tuple(contours_p),
            tuple(contours_cp),
            x.copy(),
            pressure[:, 0],
            pressure[:, 1],
        ),
        SurfaceShear(
            tuple(contours_tau), x.copy(), shear[:, 0], shear[:, 1], confidence
        ),
    )
