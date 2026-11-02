"""Generate and analyze propellers with a small standalone API."""

from ._core.Analyze.environment import Environment
from .api import (
    Analysis,
    AnalysisSet,
    Material,
    analyze,
    analyze_many,
    generate,
    load_blades,
    save_blades,
)
from .catalog import available_apc, load_apc
from .plotting import plot_pressure, plot_sections, plot_stress

__all__ = [
    "Analysis",
    "AnalysisSet",
    "Material",
    "Environment",
    "analyze",
    "analyze_many",
    "generate",
    "load_blades",
    "save_blades",
    "available_apc",
    "load_apc",
    "plot_pressure",
    "plot_sections",
    "plot_stress",
]
