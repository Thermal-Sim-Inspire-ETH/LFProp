"""Compare BEMT inflow solver algorithms on the APC 10x7E propeller.

All methods use the same shared NeuralFoil tables and axial-only (no wake
swirl) equations. This intentionally compares solver machinery rather than
the optional aerodynamic corrections available in either package.
"""

from __future__ import annotations

import csv
import statistics
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
from bemt_external_comparison import (
    RPM,
    ZBEMT_ROOT,
    build_shared_polars,
    check_external_solvers,
    make_propeller,
    run_lfprop,
)
from zbemt_difference_diagnosis import _section_parameters_without_swirl

from LFProp.Analyze import BEMT
from LFProp.Analyze.section import SectionForces

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT = REPO_ROOT / "Figures" / "bemt_solver_machinery.csv"
ZBEMT_METHODS = ("newton", "fixed_point", "aitken", "bisection")
CASES = (0.144, 0.394, 0.721)
REPEATS = 5


def _run_lfprop(propeller, tables, advance_ratio: float, *, fast: bool):
    """Run LFProp with swirl disabled, preserving its selected root policy."""
    original_init = BEMT.__init__

    def init_with_root_policy(self, *args, **kwargs):
        kwargs["fast_root"] = fast
        original_init(self, *args, **kwargs)

    with (
        patch.object(
            SectionForces, "section_parameters", _section_parameters_without_swirl
        ),
        patch.object(BEMT, "__init__", init_with_root_policy),
    ):
        return run_lfprop(propeller, tables, advance_ratio)


def _run_zbemt(propeller, tables, advance_ratio: float, method: str):
    if str(ZBEMT_ROOT) not in sys.path:
        sys.path.insert(0, str(ZBEMT_ROOT))
    from zbemt.bemt import (  # noqa: PLC0415
        BEMTConfig,
        MultiSectionTableAirfoil,
        Rotor,
        aggregate_results,
        solve_bemt,
    )

    geometry = propeller.geometry
    radius = float(geometry["tip_radius"])
    diameter = 2.0 * radius
    v_inf = advance_ratio * (RPM / 60.0) * diameter
    airfoil = MultiSectionTableAirfoil(
        {table.r_over_R: (table.alpha_deg, table.lift, table.drag) for table in tables}
    )
    rotor = Rotor(
        R=radius,
        Nb=propeller.n_blades,
        Omega_rpm=RPM,
        r_root_norm_geom=float(geometry["hub_radius"]) / radius,
        r_tip_norm_geom=1.0,
        r_geom=np.asarray(geometry["r"], dtype=float) / radius,
        chord_geom=np.asarray(geometry["chord"], dtype=float),
        theta_geom_deg=np.asarray(geometry["twist"], dtype=float),
    )
    cfg = BEMTConfig(
        Ne=100,
        Npsi=4,
        rho=propeller.environment.rho,
        a_sound=propeller.environment.a_inf,
        nu_air=propeller.environment.mu / propeller.environment.rho,
        is_propeller=True,
        inflow_field_model="glauert_local",
        prandtl_loss_mode="both",
        use_compressibility=False,
        reverse_flow_model="simple_flip",
        use_rotational_augmentation=False,
        use_radial_flow_correction=False,
        solver=method,
        max_iter=400,
        tol=1.0e-8,
        early_exit_fraction=1.0,
        stagnation_min_frac=1.0,
    )
    t0 = time.perf_counter()
    maps = solve_bemt(rotor, airfoil, cfg, mu_x=0.0, Vz=v_inf)
    wall_s = time.perf_counter() - t0
    integrated = aggregate_results(rotor, cfg, maps, export_settings=False)
    residual = np.asarray(maps["lambda_i_next"]) - np.asarray(maps["lambda_i"])
    return {
        "CT": float(integrated["CT_prop"]),
        "CP": float(integrated["CP_prop"]),
        "elapsed_ms": wall_s * 1000,
        "internal_ms": float(maps["elapsed"]) * 1000,
        "iterations": float(maps["total_iterations"]),
        "converged_pct": 100.0 * float(np.mean(maps["converged"])),
        "residual_max": float(np.max(np.abs(residual))),
    }


def main() -> None:
    check_external_solvers()
    propeller = make_propeller()
    rows: list[dict[str, object]] = []
    for j in CASES:
        print(f"Preparing shared APC 10x7E polars at J={j:.3f}")
        tables = build_shared_polars(propeller, RPM, j)
        for label, fast in (
            ("LFProp robust scan + Brent", False),
            ("LFProp Picard warm-start", True),
        ):
            timings = []
            result = None
            for _ in range(REPEATS):
                start = time.perf_counter()
                result = _run_lfprop(propeller, tables, j, fast=fast)
                timings.append((time.perf_counter() - start) * 1000)
            rows.append(
                {
                    "J": j,
                    "method": label,
                    "CT": result.thrust_coefficient,
                    "CP": result.power_coefficient,
                    "median_ms": statistics.median(timings),
                    "iterations": "",
                    "converged_pct": 100.0,
                    "max_residual": "",
                    "timing_scope": "end-to-end BEMT",
                }
            )
        for method in ZBEMT_METHODS:
            results = [_run_zbemt(propeller, tables, j, method) for _ in range(REPEATS)]
            final = results[-1]
            rows.append(
                {
                    "J": j,
                    "method": f"zBEMT {method}",
                    "CT": final["CT"],
                    "CP": final["CP"],
                    "median_ms": statistics.median(
                        item["elapsed_ms"] for item in results
                    ),
                    "iterations": final["iterations"],
                    "converged_pct": final["converged_pct"],
                    "max_residual": final["residual_max"],
                    "timing_scope": "end-to-end solve_bemt",
                }
            )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(
        "J       method                          CT        CP       ms     iters  conv%  residual"
    )
    for row in rows:
        print(
            f"{row['J']:.3f}   {row['method']:<30s} "
            f"{row['CT']:.6f} {row['CP']:.6f} "
            f"{row['median_ms']:7.1f} {str(row['iterations']):>7s} "
            f"{row['converged_pct']:6.1f} {str(row['max_residual']):>10s}"
        )
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
