"""Aerodynamic, aeroacoustic, and structural analysis models."""

from __future__ import annotations

from .._lazy import lazy_exports

_EXPORTS = {
    "PressureLoads": (".pressure_loads", "PressureLoads"),
    "SurfacePressure": (".surface_fields", "SurfacePressure"),
    "SurfaceShear": (".surface_fields", "SurfaceShear"),
    "BEMT": (".aerodynamics", "BEMT"),
    "BEMTAerodynamicCache": ("._aerodynamic_cache", "BEMTAerodynamicCache"),
    "BEMTPerformance": (".aerodynamics", "BEMTPerformance"),
    "BPM": (".aeroacoustics.bpm", "BPM"),
    "BladeStressCalculator": (".stress", "BladeStressCalculator"),
    "BladeDeformationResult": (".stress", "BladeDeformationResult"),
    "BladeStressResult": (".stress", "BladeStressResult"),
    "EnrichedBladeModel": (".enriched", "EnrichedBladeModel"),
    "EnrichedBladeStressResult": (".enriched", "EnrichedBladeStressResult"),
    "SolidBladeStressResult": (".solid", "SolidBladeStressResult"),
    "solve_solid_stress": (".solid", "solve_solid_stress"),
    "Environment": (".environment", "Environment"),
    "SphericalMultipole": (".aeroacoustics.spherical_multipole", "SphericalMultipole"),
    "F1A": (".aeroacoustics.f1a", "F1A"),
    "F1APanel": (".aeroacoustics.f1a_panel", "F1APanel"),
    "Amiet": (".aeroacoustics.amiet", "Amiet"),
    "Kinematics": (".kinematics", "Kinematics"),
    "NeuralFoilConfig": (".section", "NeuralFoilConfig"),
    "SectionCorrectionConfig": (".section", "SectionCorrectionConfig"),
    "Plotter": (".plotting", "Plotter"),
    "Simulation": (".simulation", "Simulation"),
    "axisymmetric_downward_hemisphere": (
        ".observers",
        "axisymmetric_downward_hemisphere",
    ),
    "fibonacci_downward_hemisphere": (
        ".observers",
        "fibonacci_downward_hemisphere",
    ),
    "get_downward_hemisphere_acoustic_intensity": (
        ".acoustic_metrics",
        "get_downward_hemisphere_acoustic_intensity",
    ),
    "get_oaspl_contour_area": (".acoustic_metrics", "get_oaspl_contour_area"),
    "get_weighted_mean_oaspl": (
        ".acoustic_metrics",
        "get_weighted_mean_oaspl",
    ),
    "semicircular_observer_array": (".observers", "semicircular_observer_array"),
    "uniform_observer_grid": (".observers", "uniform_observer_grid"),
    "spl_spectrum_to_overall_level": (
        ".acoustic_metrics",
        "spl_spectrum_to_overall_level",
    ),
    "time_domain_to_spl_spectrum": (
        ".acoustic_metrics",
        "time_domain_to_spl_spectrum",
    ),
}

__all__ = sorted(_EXPORTS)

__getattr__, __dir__ = lazy_exports(globals(), _EXPORTS)
