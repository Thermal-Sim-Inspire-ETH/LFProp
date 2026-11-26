"""AeroSandbox 4.2.9 aerodynamic corrections applied to reusable NeuralFoil outputs.

Adapted from KulfanAirfoil.get_aero_from_neuralfoil, copyright (c) 2019-2023
Peter Sharpe, MIT license (see LICENSES/AeroSandbox.txt). Only the no-control-
surface, default 360-degree branch is supported here; callers use the public
AeroSandbox evaluator for other options or dependency versions. This module
contains correction equations, not a copy or replacement of the neural network.
"""

# MIT License
#
# Copyright (c) 2019-2023 Peter Sharpe
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import aerosandbox.numpy as np
import neuralfoil as nf
from aerosandbox.modeling.splines.hermite import cosine_hermite_patch


def apply_aero_corrections(airfoil, alpha, Re, mach, nf_aero, max_thickness=None):
    """Correct raw outputs; ``max_thickness`` skips remeasuring a known airfoil."""
    CL = nf_aero["CL"]
    CD = nf_aero["CD"] * 1.0
    CM = nf_aero["CM"]
    Cpmin_0 = np.softmin(
        *[
            1 - nf_aero[f"upper_bl_ue/vinf_{i}"] ** 2
            for i in range(len(nf.bl_x_points))
        ],
        *[
            1 - nf_aero[f"lower_bl_ue/vinf_{i}"] ** 2
            for i in range(len(nf.bl_x_points))
        ],
        softness=0.01,
    )
    Top_Xtr = nf_aero["Top_Xtr"]
    Bot_Xtr = nf_aero["Bot_Xtr"]
    from aerosandbox.aerodynamics.aero_2D.airfoil_polar_functions import (
        airfoil_coefficients_post_stall,
    )

    CL_if_separated, CD_if_separated, CM_if_separated = airfoil_coefficients_post_stall(
        airfoil=airfoil, alpha=alpha
    )
    import aerosandbox.library.aerodynamics as lib_aero

    alpha_stall_positive = 20
    alpha_stall_negative = -20
    is_separated = (
        np.softmax(alpha - alpha_stall_positive, alpha_stall_negative - alpha) / 3
    )
    CL = np.blend(is_separated, CL_if_separated, CL)
    CD = np.exp(
        np.blend(
            is_separated,
            np.log(
                CD_if_separated + lib_aero.Cf_flat_plate(Re_L=Re, method="turbulent")
            ),
            np.log(CD),
        )
    )
    CM = np.blend(is_separated, CM_if_separated, CM)
    Cpmin_0 = np.blend(is_separated, -1 - 0.5 * np.sind(alpha) ** 2, Cpmin_0)
    Top_Xtr = np.blend(is_separated, 0.5 - 0.5 * np.tanh(10 * np.sind(alpha)), Top_Xtr)
    Bot_Xtr = np.blend(is_separated, 0.5 + 0.5 * np.tanh(10 * np.sind(alpha)), Bot_Xtr)
    Cpmin_0 = np.softmin(Cpmin_0, 0, softness=0.001)
    mach_crit = (
        1.011571026701678
        - Cpmin_0
        + 0.6582431351007195 * (-Cpmin_0) ** 0.6724789439840343
    ) ** (-0.5504677038358711)
    mach_dd = mach_crit + (0.1 / 320) ** (1 / 3)
    beta_squared_ideal = 1 - mach**2
    beta = np.softmax(beta_squared_ideal, -beta_squared_ideal, softness=0.5) ** 0.5
    CL = CL / beta
    CM = CM / beta
    Cpmin = Cpmin_0 / beta
    buffet_factor = np.blend(
        50 * (mach - (mach_dd + 0.04)), np.blend((mach - 1) / 0.1, 1, 0.5), 1
    )
    cla_supersonic_ratio_factor = np.blend((mach - 1) / 0.1, 4 / (2 * np.pi), 1)
    CL = CL * buffet_factor * cla_supersonic_ratio_factor
    t_over_c = airfoil.max_thickness() if max_thickness is None else max_thickness
    CD_wave = np.where(
        mach < mach_crit,
        0,
        np.where(
            mach < mach_dd,
            80 * (mach - mach_crit) ** 4,
            np.where(
                mach < 1.1,
                cosine_hermite_patch(
                    mach,
                    x_a=mach_dd,
                    x_b=1.1,
                    f_a=80 * (0.1 / 320) ** (4 / 3),
                    f_b=0.8 * t_over_c,
                    dfdx_a=0.1,
                    dfdx_b=-0.8 * t_over_c * 8,
                ),
                np.blend(
                    8 * 2 * (mach - 1.1) / (1.2 - 0.8),
                    0.8 * 0.8 * t_over_c,
                    1.2 * 0.8 * t_over_c,
                ),
            ),
        ),
    )
    CD = CD + CD_wave
    has_aerodynamic_center_shift = (mach - (mach_dd + 0.06)) / 0.06
    has_aerodynamic_center_shift = np.softmax(
        is_separated, has_aerodynamic_center_shift, softness=0.1
    )
    CM = CM + np.blend(
        has_aerodynamic_center_shift,
        -0.25 * np.cosd(alpha) * CL - 0.25 * np.sind(alpha) * CD,
        0,
    )
    N = len(nf.bl_x_points)
    return {
        "analysis_confidence": nf_aero["analysis_confidence"],
        "CL": CL,
        "CD": CD,
        "CM": CM,
        "Cpmin": Cpmin,
        "Top_Xtr": Top_Xtr,
        "Bot_Xtr": Bot_Xtr,
        "mach_crit": mach_crit,
        "mach_dd": mach_dd,
        "Cpmin_0": Cpmin_0,
        **{f"upper_bl_theta_{i}": nf_aero[f"upper_bl_theta_{i}"] for i in range(N)},
        **{f"upper_bl_H_{i}": nf_aero[f"upper_bl_H_{i}"] for i in range(N)},
        **{f"upper_bl_ue/vinf_{i}": nf_aero[f"upper_bl_ue/vinf_{i}"] for i in range(N)},
        **{f"lower_bl_theta_{i}": nf_aero[f"lower_bl_theta_{i}"] for i in range(N)},
        **{f"lower_bl_H_{i}": nf_aero[f"lower_bl_H_{i}"] for i in range(N)},
        **{f"lower_bl_ue/vinf_{i}": nf_aero[f"lower_bl_ue/vinf_{i}"] for i in range(N)},
    }
