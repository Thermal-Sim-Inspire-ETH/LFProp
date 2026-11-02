"""Geometry generation and multi-objective optimization machinery."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS = {
    "FFDBox": (".deformative.ffd", "FFDBox"),
    "AirfoilGenerator": (".airfoil_generator", "AirfoilGenerator"),
    "CandidateEvaluation": (".problem", "CandidateEvaluation"),
    "LiveOptimizationPlotter": (".plotting", "LiveOptimizationPlotter"),
    "ProblemOutputs": (".problem", "ProblemOutputs"),
    "PymooProblemAdapter": (".launcher", "PymooProblemAdapter"),
    "build_problem_from_config": (".launcher", "build_problem_from_config"),
    "build_optimized_blade_section_mesh_numpy": (
        ".plotting",
        "build_optimized_blade_section_mesh_numpy",
    ),
    "sample_parametrized_chord_twist": (
        ".plotting",
        "sample_parametrized_chord_twist",
    ),
    "export_blades_after_run": (".export", "export_blades_after_run"),
    "generate_blade_dataset": (".dataset", "generate_blade_dataset"),
    "generate_blade_dict": (".geometry_generation", "generate_blade_dict"),
    "run_optimization_from_config": (".launcher", "run_optimization_from_config"),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    """Load public optimization objects on first access."""
    try:
        module_name, attribute_name = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    value = getattr(import_module(module_name, __name__), attribute_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted((*globals(), *__all__))
