"""Validate LFProp's production vectorized radial solve with wake swirl.

The matrix covers three APC Thin Electric planforms, three RPMs, and three
advance ratios. UIUC's 9x4.5/10x5 planforms use the documented 10x7E airfoil
family reconstruction; 10x7E uses the repository geometry.
"""

from __future__ import annotations

import csv
import statistics
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
from bemt_external_comparison import build_shared_polars, make_propeller, run_lfprop
from bemt_multi_geometry_comparison import CASES, make_case_propeller

from LFProp.Analyze import BEMT
from LFProp.Analyze.section import SectionForces

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT = REPO_ROOT / "Figures" / "bemt_vectorized_root_validation.csv"
RPMS = (2500.0, 4007.0, 6000.0)
ADVANCE_RATIOS = (0.20, 0.40, 0.65)
REPEATS = 3


def _run_scalar(propeller, tables, rpm: float, j: float, *, fast: bool):
    original_init = BEMT.__init__

    def init_scalar(self, *args, **kwargs):
        kwargs["vectorized_root"] = False
        kwargs["fast_root"] = fast
        original_init(self, *args, **kwargs)

    with patch.object(BEMT, "__init__", init_scalar):
        return run_lfprop(
            propeller, tables, j, rpm=rpm, use_polar_confidence=True
        )


def _run_vectorized(propeller, tables, rpm: float, j: float):
    """Run the production default and record sections sent to scalar fallback."""
    fallback_radii: list[float] = []
    original_select = SectionForces._select_inflow_root

    def track_fallback(section: SectionForces, previous_phi: float | None) -> float:
        fallback_radii.append(float(section.r / section.tip_radius))
        return original_select(section, previous_phi)

    with patch.object(SectionForces, "_select_inflow_root", track_fallback):
        result = run_lfprop(
            propeller, tables, j, rpm=rpm, use_polar_confidence=True
        )
    return result, np.asarray(fallback_radii)


def _max_phi_difference_deg(first, second, mask: np.ndarray | None = None) -> float:
    first_phi = np.asarray(first.inflow_angle_deg, dtype=float)
    second_phi = np.asarray(second.inflow_angle_deg, dtype=float)
    valid = np.isfinite(first_phi) & np.isfinite(second_phi)
    if mask is not None:
        valid &= mask
    if not np.any(valid):
        return float("nan")
    return float(np.max(np.abs(first_phi[valid] - second_phi[valid])))


def main() -> None:
    rows: list[dict[str, object]] = []
    geometries = [("APC 10x7E exact", make_propeller())]
    geometries.extend((case.name, make_case_propeller(case)) for case in CASES[:2])

    for geometry_name, propeller in geometries:
        for rpm in RPMS:
            for j in ADVANCE_RATIOS:
                print(f"{geometry_name}, {rpm:.0f} rpm, J={j:.2f}: shared polars")
                tables = build_shared_polars(propeller, rpm, j)

                robust_times = []
                robust = None
                for _ in range(REPEATS):
                    start = time.perf_counter()
                    robust = _run_scalar(propeller, tables, rpm, j, fast=False)
                    robust_times.append((time.perf_counter() - start) * 1000)

                scalar_fast_times = []
                for _ in range(REPEATS):
                    start = time.perf_counter()
                    _run_scalar(propeller, tables, rpm, j, fast=True)
                    scalar_fast_times.append((time.perf_counter() - start) * 1000)

                vector_times = []
                vectorized = None
                fallback_radii = np.empty(0)
                for _ in range(REPEATS):
                    start = time.perf_counter()
                    vectorized, fallback_radii = _run_vectorized(
                        propeller, tables, rpm, j
                    )
                    vector_times.append((time.perf_counter() - start) * 1000)

                candidate_mask = ~np.isin(vectorized.radius, fallback_radii)
                ct_error = 100 * (
                    vectorized.thrust_coefficient / robust.thrust_coefficient - 1
                )
                cp_error = 100 * (
                    vectorized.power_coefficient / robust.power_coefficient - 1
                )
                robust_ms = statistics.median(robust_times)
                scalar_fast_ms = statistics.median(scalar_fast_times)
                vector_ms = statistics.median(vector_times)
                rows.append(
                    {
                        "geometry": geometry_name,
                        "geometry_note": (
                            "exact"
                            if geometry_name == "APC 10x7E exact"
                            else "UIUC planform; 10x7E airfoil family reconstructed"
                        ),
                        "rpm": rpm,
                        "J": j,
                        "CT_robust": robust.thrust_coefficient,
                        "CP_robust": robust.power_coefficient,
                        "CT_vectorized": vectorized.thrust_coefficient,
                        "CP_vectorized": vectorized.power_coefficient,
                        "CT_error_percent_vs_robust": ct_error,
                        "CP_error_percent_vs_robust": cp_error,
                        "max_phi_error_deg_vs_robust": _max_phi_difference_deg(
                            vectorized, robust
                        ),
                        "max_phi_error_deg_no_fallback": _max_phi_difference_deg(
                            vectorized, robust, candidate_mask
                        ),
                        "scalar_fallback_sections": len(fallback_radii),
                        "active_sections": len(vectorized.radius),
                        "robust_median_ms": robust_ms,
                        "scalar_picard_median_ms": scalar_fast_ms,
                        "vectorized_median_ms": vector_ms,
                        "speedup_vs_robust": robust_ms / vector_ms,
                        "speedup_vs_scalar_picard": scalar_fast_ms / vector_ms,
                    }
                )
                print(
                    f"  CT/CP delta={ct_error:+.4f}%/{cp_error:+.4f}% "
                    f"phi max={rows[-1]['max_phi_error_deg_vs_robust']:.3e} deg "
                    f"fallback={len(fallback_radii)}/{len(vectorized.radius)} "
                    f"speedup robust={robust_ms/vector_ms:.1f}x "
                    f"scalar Picard={scalar_fast_ms/vector_ms:.1f}x"
                )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
