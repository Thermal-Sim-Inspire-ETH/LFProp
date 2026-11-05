"""Compare every full-field stress array against pressure/assembly controls."""

from __future__ import annotations

import cProfile
import json
import pstats
from dataclasses import fields
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from benchmark_pressure_stress_mach import baseline_assembly
from threadpoolctl import threadpool_limits

from LFProp import Propeller
from LFProp.Analyze import _structural_pressure, enriched
from LFProp.Analyze.stress import BladeStressCalculator
from LFProp.Optimize.common.launcher import build_problem_from_config


def main():
    directory = Path(__file__).parent
    with threadpool_limits(1, user_api="blas"):
        problem = build_problem_from_config(Path("sdsc_resume_config.toml"))
        x = torch.tensor(
            json.loads((directory / "designs.json").read_text())["X"],
            dtype=torch.float64,
        )
        shape, rpms, tips = problem.decode_design_variables(x)
        propeller = Propeller(
            geometry=problem._generate_blade_dict(shape[0], rpms[0], tips[0]),
            environment=problem.environment,
            simulation=problem.simulation,
        )
        _, cases, _ = problem._select_rpm_for_thrust(propeller)
        report = dict(
            scope="First saved design; full stress arrays for J=0/0.3/0.6 at the selected shared RPM; fresh calculator/model in each mode.",
            profiles={},
            comparisons=[],
        )
        values = {}
        for mode in ["control", "reused"]:
            profiler = cProfile.Profile()
            if mode == "control":
                with (
                    patch.object(
                        _structural_pressure,
                        "_saved_boundary_layer",
                        lambda *args: None,
                    ),
                    patch.object(enriched, "_quadrature", enriched.leg.leggauss),
                    patch.object(
                        enriched.EnrichedBladeModel, "_assemble", baseline_assembly()
                    ),
                ):
                    profiler.enable()
                    values[mode] = problem._compute_stress_batch(
                        BladeStressCalculator(propeller), cases
                    )
                    profiler.disable()
            else:
                profiler.enable()
                values[mode] = problem._compute_stress_batch(
                    BladeStressCalculator(propeller), cases
                )
                profiler.disable()
            profiler.dump_stats(str(directory / f"stress_reuse_{mode}.prof"))
            stats = pstats.Stats(profiler)
            functions = [
                dict(
                    file=file,
                    line=line,
                    function=name,
                    calls=calls,
                    own_seconds=own,
                    cumulative_seconds=cumulative,
                )
                for (file, line, name), (
                    _,
                    calls,
                    own,
                    cumulative,
                    _,
                ) in stats.stats.items()
            ]
            functions.sort(key=lambda row: row["cumulative_seconds"], reverse=True)
            report["profiles"][mode] = dict(
                total_seconds=stats.total_tt, functions=functions
            )
        for index, (before, after) in enumerate(
            zip(values["control"], values["reused"], strict=True)
        ):
            comparison = dict(condition=index, fields={})
            for field in fields(before):
                a, b = getattr(before, field.name), getattr(after, field.name)
                if field.name == "metrics":
                    continue
                if a is None:
                    assert b is None
                    continue
                a, b = np.asarray(a), np.asarray(b)
                peak = float(np.max(np.abs(a)))
                np.testing.assert_allclose(
                    b, a, rtol=1e-7, atol=1e-10 * max(peak, 1e-10)
                )
                error = float(np.max(np.abs(b - a)))
                comparison["fields"][field.name] = dict(
                    shape=list(a.shape),
                    max_absolute_difference=error,
                    difference_relative_to_field_peak=error / max(peak, 1e-30),
                )
            report["comparisons"].append(comparison)
        report["complete"] = True
        (directory / "stress_reuse_field_validation.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
        print(
            {mode: row["total_seconds"] for mode, row in report["profiles"].items()},
            flush=True,
        )
        print(
            "Every full-field stress/resultant array agrees; all three conditions checked.",
            flush=True,
        )


if __name__ == "__main__":
    main()
