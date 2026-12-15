"""Experimental mean wall shear reconstructed from NeuralFoil integral states.

This is a steady, incompressible, two-dimensional boundary-layer estimate.
It does not resolve spanwise shear, rotation, or turbulent fluctuations.
"""

from __future__ import annotations

from dataclasses import asdict

import neuralfoil as nf
import numpy as np
import pandas as pd

from ._aerodynamic_cache import SectionAerodynamicCache


def reconstruct_skin_friction(
    x_over_c,
    theta_over_c,
    shape_factor,
    edge_velocity_ratio,
    *,
    surface_slope=None,
    transition_x_over_c=1.0,
    window=5,
):
    """Return signed Cf based on edge dynamic pressure at the input stations.

    Edge velocity must be positive downstream (reverse NeuralFoil's lower
    surface convention before calling). Quadratic local least-squares fits
    differentiate theta/c and log(Ue/V). Fits never cross invalid points or
    predicted transition. Segments with fewer than three samples return NaN.
    The surface metric converts x/c derivatives to surface-distance derivatives.
    Negative Cf is retained, but can also reflect prediction/derivative error.
    """
    x, theta, h, u = (
        np.asarray(a, dtype=float)
        for a in (x_over_c, theta_over_c, shape_factor, edge_velocity_ratio)
    )
    if (
        x.ndim != 1
        or len(x) < 3
        or not np.isfinite(x).all()
        or np.any(np.diff(x) <= 0)
        or any(a.shape != x.shape for a in (theta, h, u))
    ):
        raise ValueError("Provide matching 1D arrays with increasing, finite x/c.")
    if not isinstance(window, int) or window < 3 or window % 2 != 1:
        raise ValueError("window must be an odd integer of at least three.")
    if not np.isfinite(transition_x_over_c) or not 0 <= transition_x_over_c <= 1:
        raise ValueError("transition_x_over_c must be between zero and one.")
    slope = np.zeros_like(x) if surface_slope is None else np.asarray(surface_slope)
    if slope.shape != x.shape:
        raise ValueError("surface_slope must match x/c.")
    valid = (
        np.isfinite(theta)
        & (theta > 0)
        & np.isfinite(h)
        & (h > 0)
        & np.isfinite(u)
        & (u > 0)
        & np.isfinite(slope)
    )
    cf = np.full_like(x, np.nan)
    # A trip at the trailing edge leaves the sampled surface laminar, including x=1.
    phase = (x >= transition_x_over_c) & (transition_x_over_c < 1)
    breaks = np.flatnonzero((phase[1:] != phase[:-1]) | ~valid[1:] | ~valid[:-1]) + 1
    for segment in np.split(np.arange(len(x)), breaks):
        if len(segment) < 3 or not valid[segment].all():
            continue
        count = min(window, len(segment))
        for local, index in enumerate(segment):
            start = min(max(local - count // 2, 0), len(segment) - count)
            selected = segment[start : start + count]
            # Centering the fit makes its linear coefficient the derivative here.
            offsets = x[selected] - x[index]
            dtheta = np.polynomial.polynomial.polyfit(offsets, theta[selected], 2)[1]
            dlogu = np.polynomial.polynomial.polyfit(offsets, np.log(u[selected]), 2)[1]
            cf[index] = (
                2
                * (dtheta + (h[index] + 2) * theta[index] * dlogu)
                / np.hypot(1, slope[index])
            )
    return cf


def surface_shear(bemt, rpm=None, v_inf=None, *, window=5):
    """Return a long-form DataFrame of both surfaces at one solved BEMT point.

    The table includes pressure, shear in Pa, edge-referenced Cf, boundary-layer
    states, transition, and confidence. A three-point fit accompanies the chosen
    fit as a sensitivity check. Inactive/failed radial stations are omitted.
    Full NeuralFoil states are queried at the exact converged alpha/Re/Mach and
    with the BEMT's own model and transition settings; the pressure-only BEMT
    cache does not retain the chordwise theta and H arrays.

    x/c and theta/c refer to the normalized fitted airfoil used by NeuralFoil.
    Pressure and shear use constant density, so this API is intended for low Mach.
    """
    rpm, v_inf = bemt.resolve_operating_point(rpm, v_inf)
    solution = bemt.solution_for(rpm, v_inf)
    propeller = bemt.propeller
    indices = np.flatnonzero(propeller.aerodynamic_section_mask)
    required = [
        "angle_of_attack_deg",
        "reynolds_number",
        "mach_number",
        "relative_velocity",
    ]
    indices = indices[np.isfinite(solution.iloc[indices][required]).all(axis=1)]
    if not len(indices):
        raise ValueError("No converged aerodynamic sections available.")
    states = solution.iloc[indices]
    caches = [
        SectionAerodynamicCache(propeller.geometry["airfoils"][i]) for i in indices
    ]
    output = SectionAerodynamicCache.query_batch(
        caches,
        alpha=states.angle_of_attack_deg.to_numpy(),
        Re=states.reynolds_number.to_numpy(),
        mach=states.mach_number.to_numpy(),
        **asdict(bemt.neuralfoil_config),
    )
    x = np.asarray(nf.bl_x_points)
    tables = []
    for row, (index, cache) in enumerate(zip(indices, caches, strict=True)):
        state = states.iloc[row]
        fitted = cache.airfoil.normalize().to_kulfan_airfoil(
            normalize_coordinates=False
        )
        q = 0.5 * propeller.environment.rho * state.relative_velocity**2
        confidence = float(np.asarray(output["analysis_confidence"]).reshape(-1)[row])
        for side, orientation, trip_key in (
            ("upper", 1, "Top_Xtr"),
            ("lower", -1, "Bot_Xtr"),
        ):

            def field(name):
                return np.array(
                    [
                        np.asarray(output[f"{side}_bl_{name}_{j}"]).reshape(-1)[row]
                        for j in range(len(x))
                    ]
                )

            theta, h, u = field("theta"), field("H"), orientation * field("ue/vinf")
            transition = float(np.asarray(output[trip_key]).reshape(-1)[row])
            coordinates = getattr(fitted, f"{side}_coordinates")
            step = 1e-5
            slope = (coordinates(x + step)[:, 1] - coordinates(x - step)[:, 1]) / (
                2 * step
            )
            fit_args = dict(surface_slope=slope, transition_x_over_c=transition)
            cf = reconstruct_skin_friction(x, theta, h, u, window=window, **fit_args)
            cf_three = reconstruct_skin_friction(x, theta, h, u, window=3, **fit_args)
            tables.append(
                pd.DataFrame(
                    dict(
                        station=index,
                        r_over_R=state.r / propeller.geometry["tip_radius"],
                        side=side,
                        x_over_c=x,
                        theta_over_c=theta,
                        shape_factor=h,
                        edge_velocity_ratio=u,
                        surface_slope=slope,
                        relative_velocity_m_s=state.relative_velocity,
                        reynolds_number=state.reynolds_number,
                        angle_of_attack_deg=state.angle_of_attack_deg,
                        edge_mach_number=state.mach_number * np.abs(u),
                        transition_x_over_c=transition,
                        confidence=confidence,
                        pressure_coefficient=1 - u**2,
                        pressure_pa=q * (1 - u**2),
                        cf_edge=cf,
                        cf_edge_three_point=cf_three,
                        wall_shear_pa=q * u**2 * cf,
                        wall_shear_three_point_pa=q * u**2 * cf_three,
                    )
                )
            )
    result = pd.concat(tables, ignore_index=True)
    result.attrs.update(
        rpm=float(rpm),
        v_inf=float(v_inf),
        window=window,
        model="steady incompressible 2D momentum integral",
    )
    return result
