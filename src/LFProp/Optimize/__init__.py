"""Geometry generation and multi-objective optimization machinery."""

from __future__ import annotations

from .._lazy import lazy_exports

_EXPORTS = {
    "FFDBox": (".deformative.ffd", "FFDBox"),
    "AirfoilGenerator": (".generative.airfoil_generator", "AirfoilGenerator"),
    "CandidateEvaluation": (".common.problem", "CandidateEvaluation"),
    "LiveOptimizationPlotter": (".common.plotting", "LiveOptimizationPlotter"),
    "ProblemOutputs": (".common.problem", "ProblemOutputs"),
    "PymooProblemAdapter": (".common.launcher", "PymooProblemAdapter"),
    "build_problem_from_config": (".common.launcher", "build_problem_from_config"),
    "build_optimized_blade_section_mesh_numpy": (
        ".common.plotting",
        "build_optimized_blade_section_mesh_numpy",
    ),
    "sample_parametrized_chord_twist": (
        ".common.plotting",
        "sample_parametrized_chord_twist",
    ),
    "generate_blade_dataset": (".common.dataset", "generate_blade_dataset"),
    "generate_blade_dict": (".generative.geometry_generation", "generate_blade_dict"),
    "run_optimization_from_config": (
        ".common.launcher",
        "run_optimization_from_config",
    ),
}

__all__ = sorted(_EXPORTS)

__getattr__, __dir__ = lazy_exports(globals(), _EXPORTS)
