"""Prototype vectorized radial-section solve on the APC 10x7E.

This diagnostic vectorizes LFProp's cached polar lookup and warm-start Picard
iteration over active sections, then compares with its scalar-section path.
Polar generation and boundary-layer post-processing are excluded from timing.
"""

from __future__ import annotations

import statistics
import time
from unittest.mock import patch

import numpy as np
import scipy.optimize
from bemt_external_comparison import RPM, build_shared_polars, make_propeller
from zbemt_difference_diagnosis import run_lfprop_without_swirl

from LFProp.Analyze import BEMT

CASES = (0.144, 0.394, 0.721)
REPEATS = 7


def _scalar_fast_root(propeller, tables, j: float):
    """Run normal LFProp fast-root mode under the no-swirl ablation."""
    original_init = BEMT.__init__

    def init_fast(self, *args, **kwargs):
        kwargs["fast_root"] = True
        original_init(self, *args, **kwargs)

    with patch.object(BEMT, "__init__", init_fast):
        return run_lfprop_without_swirl(propeller, tables, j)


def _interp_rows(x: np.ndarray, xp: np.ndarray, fp: np.ndarray) -> np.ndarray:
    """Linear interpolation for one x value per row of an (n, m) table."""
    x = np.clip(x, xp[0], xp[-1])
    idx_hi = np.clip(np.searchsorted(xp, x, side="right"), 1, xp.size - 1)
    idx_lo = idx_hi - 1
    row = np.arange(x.size)
    fraction = (x - xp[idx_lo]) / (xp[idx_hi] - xp[idx_lo])
    return fp[row, idx_lo] + fraction * (fp[row, idx_hi] - fp[row, idx_lo])


def _vectorized_no_swirl(propeller, tables, j: float) -> dict[str, float]:
    """Vectorized equivalent of LFProp's no-swirl warm-start Picard path."""
    geometry = propeller.geometry
    indices = np.flatnonzero(propeller.aerodynamic_section_mask)
    r = np.asarray(geometry["r"], dtype=float)[indices]
    dr = np.asarray(geometry["dr"], dtype=float)[indices]
    chord = np.asarray(geometry["chord"], dtype=float)[indices]
    theta = np.radians(np.asarray(geometry["twist"], dtype=float)[indices])
    radius = float(geometry["tip_radius"])
    hub = float(geometry["hub_radius"])
    omega = 2 * np.pi * RPM / 60
    v_inf = j * RPM / 60 * 2 * radius
    alpha_grid = tables[0].alpha_deg
    cl_table = np.stack([table.lift for table in tables])
    cd_table = np.stack([table.drag for table in tables])
    solidity = propeller.n_blades * chord / (2 * np.pi * r)

    # Match SectionForces' interpolated Prandtl table.
    phi_grid = np.linspace(np.radians(-89.9), np.radians(89.9), 401)
    sin_grid = np.maximum(np.abs(np.sin(phi_grid)), np.finfo(float).eps)
    denom = 2 * r[:, None] * sin_grid[None, :]
    f_tip = propeller.n_blades * (radius - r[:, None]) / denom
    f_hub = propeller.n_blades * (r[:, None] - hub) / denom
    f_grid = (
        2
        * np.arccos(np.exp(-np.clip(f_tip, 0, 500)))
        / np.pi
        * 2
        * np.arccos(np.exp(-np.clip(f_hub, 0, 500)))
        / np.pi
    )

    phi = np.arctan2(v_inf + 0.08 * omega * r, omega * r)
    for iteration in range(80):
        alpha = np.degrees(theta - phi)
        cl = _interp_rows(alpha, alpha_grid, cl_table)
        cd = _interp_rows(alpha, alpha_grid, cd_table)
        cos_phi = np.cos(phi)
        sin_phi = np.sin(phi)
        cn = cl * cos_phi - cd * sin_phi
        phi_hi = np.clip(np.searchsorted(phi_grid, phi, side="right"), 1, 400)
        phi_lo = phi_hi - 1
        row = np.arange(r.size)
        fraction = (phi - phi_grid[phi_lo]) / (phi_grid[phi_hi] - phi_grid[phi_lo])
        loss = f_grid[row, phi_lo] + fraction * (
            f_grid[row, phi_hi] - f_grid[row, phi_lo]
        )
        axial_term = solidity * cn / (4 * loss * sin_phi * cos_phi)
        axial_velocity = v_inf + omega * r * axial_term
        target = np.arctan2(axial_velocity, omega * r)
        next_phi = 0.55 * phi + 0.45 * target
        if np.max(np.abs(next_phi - phi)) < 1e-7:
            phi = next_phi
            break
        phi = next_phi
    else:
        raise RuntimeError("Vectorized Picard iteration did not converge.")

    alpha = np.degrees(theta - phi)
    cl = _interp_rows(alpha, alpha_grid, cl_table)
    cd = _interp_rows(alpha, alpha_grid, cd_table)
    sin_phi = np.sin(phi)
    cos_phi = np.cos(phi)
    cn = cl * cos_phi - cd * sin_phi
    ct = cl * sin_phi + cd * cos_phi
    loss = f_grid[row, phi_lo] + fraction * (f_grid[row, phi_hi] - f_grid[row, phi_lo])
    axial_term = solidity * cn / (4 * loss * sin_phi * cos_phi)
    axial_velocity = v_inf + omega * r * axial_term
    relative_velocity_sq = axial_velocity**2 + (omega * r) ** 2
    rho = propeller.environment.rho
    thrust = np.sum(solidity * np.pi * rho * relative_velocity_sq * cn * r * dr)
    torque = np.sum(solidity * np.pi * rho * relative_velocity_sq * ct * r**2 * dr)
    n_rps = RPM / 60
    diameter = 2 * radius
    residual = np.tan(phi) - axial_velocity / (omega * r)
    return {
        "CT": float(thrust / (rho * n_rps**2 * diameter**4)),
        "CP": float(torque * omega / (rho * n_rps**3 * diameter**5)),
        "residual": float(np.max(np.abs(residual))),
        "iterations": float(iteration + 1),
        "phi_deg": np.degrees(phi),
    }


def _enumerate_no_swirl_roots(propeller, tables, j: float):
    """Enumerate roots and fixed-point slopes for every APC radial section."""
    geometry = propeller.geometry
    indices = np.flatnonzero(propeller.aerodynamic_section_mask)
    r = np.asarray(geometry["r"], dtype=float)[indices]
    chord = np.asarray(geometry["chord"], dtype=float)[indices]
    theta = np.radians(np.asarray(geometry["twist"], dtype=float)[indices])
    radius = float(geometry["tip_radius"])
    omega = 2 * np.pi * RPM / 60
    v_inf = j * RPM / 60 * 2 * radius
    alpha_grid = tables[0].alpha_deg
    cl_table = np.stack([table.lift for table in tables])
    cd_table = np.stack([table.drag for table in tables])
    solidity = propeller.n_blades * chord / (2 * np.pi * r)
    phi_table = np.linspace(np.radians(-89.9), np.radians(89.9), 401)
    sin_table = np.maximum(np.abs(np.sin(phi_table)), np.finfo(float).eps)
    denom = 2 * r[:, None] * sin_table[None, :]
    tip = propeller.n_blades * (radius - r[:, None]) / denom
    hub = propeller.n_blades * (r[:, None] - float(geometry["hub_radius"])) / denom
    loss_table = (
        2
        * np.arccos(np.exp(-np.clip(tip, 0, 500)))
        / np.pi
        * 2
        * np.arccos(np.exp(-np.clip(hub, 0, 500)))
        / np.pi
    )

    def loss_at(phi: float, section: int) -> float:
        return float(np.interp(phi, phi_table, loss_table[section]))

    def residual(phi: float, section: int) -> float:
        alpha = np.degrees(theta[section] - phi)
        cl = float(np.interp(alpha, alpha_grid, cl_table[section]))
        cd = float(np.interp(alpha, alpha_grid, cd_table[section]))
        cn = cl * np.cos(phi) - cd * np.sin(phi)
        axial = (
            solidity[section]
            * cn
            / (4 * loss_at(phi, section) * np.sin(phi) * np.cos(phi))
        )
        return float(
            np.tan(phi) - (v_inf + omega * r[section] * axial) / (omega * r[section])
        )

    phi_scan = np.linspace(np.radians(0.1), np.radians(89.9), 721)
    roots_by_section = []
    for section in range(r.size):
        residual_scan = np.asarray([residual(phi, section) for phi in phi_scan])
        roots = []
        for lo, hi, flo, fhi in zip(
            phi_scan[:-1],
            phi_scan[1:],
            residual_scan[:-1],
            residual_scan[1:],
            strict=True,
        ):
            if flo == 0:
                root = float(lo)
            elif flo * fhi < 0:
                root = float(scipy.optimize.brentq(residual, lo, hi, args=(section,)))
            else:
                continue
            if not roots or abs(root - roots[-1]) > 1e-7:
                roots.append(root)

        candidates = []
        for root in roots:
            eps = np.radians(0.01)

            def mapping(angle: float) -> float:
                alpha = np.degrees(theta[section] - angle)
                cl = float(np.interp(alpha, alpha_grid, cl_table[section]))
                cd = float(np.interp(alpha, alpha_grid, cd_table[section]))
                cn = cl * np.cos(angle) - cd * np.sin(angle)
                axial = (
                    solidity[section]
                    * cn
                    / (4 * loss_at(angle, section) * np.sin(angle) * np.cos(angle))
                )
                return float(
                    np.arctan2(v_inf + omega * r[section] * axial, omega * r[section])
                )

            slope = (mapping(root + eps) - mapping(root - eps)) / (2 * eps)
            candidates.append((root, slope, residual(root, section)))
        roots_by_section.append(candidates)
    return roots_by_section


def main() -> None:
    propeller = make_propeller()
    print(
        "J     method                      CT         CP       median ms   iters  residual"
    )
    for j in CASES:
        tables = build_shared_polars(propeller, RPM, j)
        scalar_ms = []
        scalar = None
        for _ in range(REPEATS):
            start = time.perf_counter()
            scalar = _scalar_fast_root(propeller, tables, j)
            scalar_ms.append((time.perf_counter() - start) * 1000)

        vector_ms = []
        vector = None
        for _ in range(REPEATS):
            start = time.perf_counter()
            vector = _vectorized_no_swirl(propeller, tables, j)
            vector_ms.append((time.perf_counter() - start) * 1000)

        print(
            f"{j:.3f} scalar fast-root          "
            f"{scalar.thrust_coefficient:.7f} {scalar.power_coefficient:.7f} "
            f"{statistics.median(scalar_ms):9.2f}      -         -"
        )
        print(
            f"{j:.3f} vectorized Picard         "
            f"{vector['CT']:.7f} {vector['CP']:.7f} "
            f"{statistics.median(vector_ms):9.2f} "
            f"{vector['iterations']:7.0f} {vector['residual']:.2e}"
        )
        print(
            f"      delta vs scalar: CT="
            f"{100 * (vector['CT'] / scalar.thrust_coefficient - 1):+.4f}%  "
            f"CP={100 * (vector['CP'] / scalar.power_coefficient - 1):+.4f}%"
        )
        roots = _enumerate_no_swirl_roots(propeller, tables, j)
        lf_phi = np.radians(scalar.inflow_angle_deg)
        vector_phi = np.radians(vector["phi_deg"])
        selected_roots = []
        previous = None
        for candidates in roots:
            stable = [item for item in candidates if abs(item[1]) < 1.0]
            credible = stable or candidates
            if not credible:
                selected_roots.append(np.nan)
                continue
            selected = (
                credible[0]
                if previous is None
                else min(credible, key=lambda item: abs(item[0] - previous))
            )
            selected_roots.append(selected[0])
            previous = selected[0]
        root_errors = np.abs(np.asarray(selected_roots) - lf_phi)
        vector_errors = np.abs(vector_phi - lf_phi)
        stable_root_count = sum(
            any(abs(item[1]) < 1.0 for item in candidates) for candidates in roots
        )
        multiple_root_sections = sum(len(candidates) > 1 for candidates in roots)
        max_equation_residual = max(
            (abs(item[2]) for candidates in roots for item in candidates),
            default=np.nan,
        )
        print(
            f"      root audit: roots/section max={max(map(len, roots))}, "
            f"multi-root sections={multiple_root_sections}, "
            f"stable-root sections={stable_root_count}, "
            f"LFProp selection mismatch={np.count_nonzero(root_errors > 1e-5)}, "
            f"max selection delta={np.degrees(np.nanmax(root_errors)):.3e} deg, "
            f"max root residual={max_equation_residual:.2e}"
        )
        for section_index, (radius_ratio, lf_angle, candidates) in enumerate(
            zip(scalar.radius, lf_phi, roots, strict=True)
        ):
            if len(candidates) > 1:
                previous_phi = (
                    np.degrees(lf_phi[section_index - 1])
                    if section_index > 0
                    else np.nan
                )
                details = "; ".join(
                    f"phi={np.degrees(root):.4f} deg, slope={slope:.4f}, "
                    f"residual={resid:.1e}"
                    for root, slope, resid in candidates
                )
                print(
                    f"      multiroot section r/R={radius_ratio:.4f}; "
                    f"previous phi={previous_phi:.4f} deg, "
                    f"LFProp chose phi={np.degrees(lf_angle):.4f} deg: {details}"
                )
        if np.max(vector_errors) > np.radians(0.01):
            print(
                "      section-level discrepancies: r/R, LF phi, vector phi, roots(phi/slope)"
            )
            for radius_ratio, lf_angle, vector_angle, candidates in zip(
                scalar.radius, lf_phi, vector_phi, roots, strict=True
            ):
                if abs(lf_angle - vector_angle) > np.radians(0.01):
                    details = "; ".join(
                        f"{np.degrees(root):.3f}/{slope:.3f}"
                        for root, slope, _ in candidates
                    )
                    print(
                        f"        {radius_ratio:.4f}  {np.degrees(lf_angle):.3f}  "
                        f"{np.degrees(vector_angle):.3f}  [{details}]"
                    )


if __name__ == "__main__":
    main()
