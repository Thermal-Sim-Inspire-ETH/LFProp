"""Production API accuracy, mode refinement and cold/warm performance."""

import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from LFProp import Propeller
from LFProp.Analyze import BladeStressCalculator

ROOT = next(
    p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists()
)
OUT = Path(__file__).resolve().parent


def main():
    saved = np.load(ROOT / "validation/stress/solid_fem/loads.npz")
    p = Propeller.from_file(ROOT / "Data/10x7E.pkl")
    calc = BladeStressCalculator(p)
    b = SimpleNamespace(
        collective_deg=0.0, resolve_operating_point=lambda rpm, v: (7000.0, 0.0)
    )
    rows = []
    for order, sub in [(4, 1), (4, 2), (4, 4), (4, 8), (6, 4)]:
        print("PREPARE", order, sub, flush=True)
        start = time.perf_counter()
        result = calc.compute_enriched_stress(
            1700,
            b,
            21.37e9,
            0.35,
            pressure=saved["pressure"],
            pressure_x=saved["x_nf"],
            order=order,
            span_subdivisions=sub,
        )
        cold = time.perf_counter() - start
        model = calc.prepare_enriched_stress(
            21.37e9, 0.35, pressure_x=saved["x_nf"], order=order, span_subdivisions=sub
        )
        assert result.metrics["preparation_reused"] is False
        timings = []
        for _ in range(21):
            start = time.perf_counter()
            result = calc.compute_enriched_stress(
                1700,
                b,
                21.37e9,
                0.35,
                pressure=saved["pressure"],
                pressure_x=saved["x_nf"],
                order=order,
                span_subdivisions=sub,
            )
            timings.append(time.perf_counter() - start)
            assert result.metrics["preparation_reused"] is True
        metrics = dict(
            result.metrics,
            cold_call_seconds=cold,
            warm_median_seconds=float(np.median(timings)),
            warm_p10_seconds=float(np.percentile(timings, 10)),
            warm_p90_seconds=float(np.percentile(timings, 90)),
        )
        station = int(np.argmin(abs(result.section_radius - saved["r"][10])))
        metrics["critical_J_m4"] = float(model.section_torsion_constant[station])
        metrics["cuts"] = []
        for ri in [0.22, 0.24212, 0.33966, 0.5838]:
            k = int(np.argmin(abs(result.section_radius / 0.127 - ri)))
            metrics["cuts"].append(
                dict(
                    r_R=float(result.section_radius[k] / 0.127),
                    force_error=float(
                        np.linalg.norm(
                            result.section_force[k] - result.applied_section_force[k]
                        )
                        / max(np.linalg.norm(result.applied_section_force[k]), 1e-30)
                    ),
                    moment_error=float(
                        np.linalg.norm(
                            result.section_moment[k] - result.applied_section_moment[k]
                        )
                        / max(np.linalg.norm(result.applied_section_moment[k]), 1e-30)
                    ),
                )
            )
        np.savez_compressed(
            OUT / f"enriched_p{order}_s{sub}.npz",
            points=result.points,
            stress=result.stress_tensor,
            vm=result.von_mises_stress,
            displacement=result.displacement,
            section_force=result.section_force,
            section_moment=result.section_moment,
            applied_force=result.applied_section_force,
            applied_moment=result.applied_section_moment,
            r=result.section_radius,
        )
        rows.append(metrics)
        (OUT / "validation_results.json").write_text(json.dumps(rows, indent=2))
        print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
