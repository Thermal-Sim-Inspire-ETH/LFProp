"""Standalone, notebook-friendly propeller generation and analysis.

Lengths are metres, angles are degrees, stresses are Pa, and speed is rpm.
No configuration files, GAN checkpoints, or repository data are required.
"""

from __future__ import annotations

import copy
import pickle
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ._core.Analyze.aeroacoustics.bpm import BPM
from ._core.Analyze.aeroacoustics.f1a import F1A
from ._core.Analyze.aerodynamics import BEMT
from ._core.Analyze.environment import Environment
from ._core.Analyze.simulation import Simulation
from ._core.Analyze.stress import BladeStressCalculator
from ._core.propeller import Propeller

__all__ = [
    "Analysis",
    "AnalysisSet",
    "Material",
    "analyze",
    "analyze_many",
    "generate",
    "load_blades",
    "save_blades",
]


@dataclass(frozen=True)
class Material:
    """Homogeneous solid material; density in kg/m³, allowable stress in Pa.

    Defaults are illustrative inputs, not certified material properties.
    Set allowable_stress to a value that already includes your safety factor.
    """

    density: float = 1200.0
    allowable_stress: float = 40e6

    def __post_init__(self):
        for name in ("density", "allowable_stress"):
            _positive(getattr(self, name), name)


def _positive(value, name):
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive.")


def _geometry(blade: Mapping[str, Any]) -> dict:
    """Validate input before handing it to the lower-level physics models."""
    blade = copy.deepcopy(dict(blade))
    r = np.asarray(blade["r"], dtype=float)
    if r.ndim != 1 or len(r) < 3 or not np.all(np.isfinite(r)):
        raise ValueError("r must contain at least three finite radial stations.")
    if np.any(np.diff(r) <= 0):
        raise ValueError("r must be strictly increasing.")
    for name in ("chord", "twist", "sweep", "rake"):
        values = np.asarray(blade.get(name, np.zeros_like(r)), dtype=float)
        if name in ("chord", "twist") and name not in blade:
            raise ValueError(f"Missing geometry field: {name}")
        if values.shape != r.shape or not np.all(np.isfinite(values)):
            raise ValueError(f"{name} must contain one finite value per station.")
        blade[name] = values.copy()
    if np.any(blade["chord"] <= 0):
        raise ValueError("Section chords must be positive.")
    hub, tip = float(blade["hub_radius"]), float(blade["tip_radius"])
    if not (np.isfinite(hub) and np.isfinite(tip) and 0 <= hub < tip):
        raise ValueError("Require 0 <= hub_radius < tip_radius.")
    if r[0] < hub or r[-1] > tip:
        raise ValueError("Radial stations must lie between hub and tip.")
    count = blade["n_blades"]
    if not np.isfinite(count) or int(count) != count or count < 1:
        raise ValueError("n_blades must be a positive integer.")
    profiles = [np.asarray(profile, dtype=float) for profile in blade["airfoils"]]
    if len(profiles) != len(r):
        raise ValueError("Provide one normalized airfoil contour per station.")
    for profile in profiles:
        if (
            profile.ndim != 2
            or profile.shape[1] != 2
            or len(profile) < 10
            or not np.all(np.isfinite(profile))
        ):
            raise ValueError("Airfoils must be finite (points, 2) contours.")
        x, y = profile.T
        area = abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2
        if area <= 1e-10 or np.count_nonzero(x > 0.95) < 4:
            raise ValueError("Airfoils need nonzero area and resolved trailing edges.")
    blade.update(r=r.copy(), airfoils=profiles)
    return blade


def load_blades(path: str | Path) -> list[dict]:
    """Read a trusted pickle containing one blade or a list (including SDSC).

    Pickle can execute code. Only open files from trusted sources. The SDSC
    pickle is about 900 MB and is loaded fully before individual blades are used.
    """
    with Path(path).expanduser().open("rb") as handle:
        blades = pickle.load(handle)
    if isinstance(blades, Mapping):
        blades = [blades]
    if not isinstance(blades, list) or not all(isinstance(b, Mapping) for b in blades):
        raise ValueError("Expected one blade dictionary or a list of dictionaries.")
    return blades


def save_blades(blades: Mapping | Iterable[Mapping], path: str | Path) -> None:
    """Save compatible geometry dictionaries, preserving metadata."""
    items = [blades] if isinstance(blades, Mapping) else list(blades)
    with Path(path).expanduser().open("wb") as handle:
        pickle.dump([_geometry(b) for b in items], handle, protocol=pickle.HIGHEST_PROTOCOL)


def generate(
    *,
    tip_radius: float = 0.127,
    hub_radius: float = 0.0127,
    n_sections: int = 20,
    n_blades: int = 2,
    root_chord: float = 0.025,
    tip_chord: float = 0.008,
    root_twist: float = 35.0,
    tip_twist: float = 10.0,
    airfoil: str = "naca4412",
) -> dict:
    """Generate a simple blade with linear chord/twist and one named airfoil.

    Contours are normalized x/c, y/c, ordered trailing edge → upper surface
    → leading edge → lower surface → trailing edge. Sweep/rake are zero.
    """
    import aerosandbox as asb

    if not isinstance(n_sections, int) or n_sections < 3:
        raise ValueError("n_sections must be an integer >= 3.")
    if not (0 <= hub_radius < tip_radius):
        raise ValueError("Require 0 <= hub_radius < tip_radius.")
    fraction = np.linspace(0.01, 0.99, n_sections)
    profile = asb.Airfoil(airfoil).repanel(n_points_per_side=100).coordinates
    return _geometry(
        {
            "r": hub_radius + fraction * (tip_radius - hub_radius),
            "chord": root_chord + fraction * (tip_chord - root_chord),
            "twist": root_twist + fraction * (tip_twist - root_twist),
            "airfoils": [profile.copy() for _ in fraction],
            "hub_radius": hub_radius,
            "tip_radius": tip_radius,
            "n_blades": n_blades,
        }
    )


@dataclass
class Analysis:
    """Summary plus full section, stress, and acoustic results for inspection."""

    summary: dict[str, float]
    sections: pd.DataFrame
    stress: Any
    noise: pd.DataFrame
    propeller: Propeller = field(repr=False)
    bemt: BEMT = field(repr=False)
    name: str = "Blade"

    @cached_property
    def pressure(self):
        """Estimated surface pressure, computed only when requested."""
        from .pressure import surface_pressure

        return surface_pressure(self)

    def plot_sections(self):
        """Plot sectional angles, coefficients, forces, flow, and confidence."""
        from .plotting import plot_sections

        return plot_sections(self)

    def plot_pressure(self, **kwargs):
        """Render estimated gauge pressure on the physical blade surface."""
        from .plotting import plot_pressure

        return plot_pressure(self, **kwargs)

    def plot_stress(self, **kwargs):
        """Render von Mises stress on the physical blade surface."""
        from .plotting import plot_stress

        return plot_stress(self, **kwargs)


@dataclass
class AnalysisSet:
    """Ordered results for a collection, with the same plotting interface.

    Index by integer or name to inspect an individual Analysis. Summary,
    sections and noise tables retain the blade labels for comparison/export.
    """

    results: list[Analysis]
    names: list[str]

    def __len__(self):
        return len(self.results)

    def __iter__(self):
        return iter(self.results)

    def __getitem__(self, key):
        return self.results[self.names.index(key) if isinstance(key, str) else key]

    @property
    def summary(self):
        return pd.DataFrame([r.summary for r in self.results], index=self.names).rename_axis(
            "blade"
        )

    @property
    def sections(self):
        return pd.concat([r.sections for r in self.results], keys=self.names, names=["blade"])

    @property
    def noise(self):
        return pd.concat([r.noise for r in self.results], keys=self.names, names=["blade"])

    @property
    def pressure(self):
        return [r.pressure for r in self.results]

    @property
    def stress(self):
        return [r.stress for r in self.results]

    plot_sections = Analysis.plot_sections
    plot_pressure = Analysis.plot_pressure
    plot_stress = Analysis.plot_stress


def analyze(
    blade: Mapping | Iterable[Mapping],
    **options,
) -> Analysis | AnalysisSet:
    """Analyze one blade, a sequence, or a named mapping of blades.

    Examples: analyze(blade), analyze([blade1, blade2]),
    analyze({"baseline": blade1, "candidate": blade2}). All support
    .summary, .plot_sections(), .plot_pressure(), and .plot_stress().
    Collections retain full results; use analyze_many for summary-only batches.
    """
    if isinstance(blade, Mapping) and "r" in blade:
        return _analyze_one(blade, **options)
    if isinstance(blade, Mapping):
        pairs = list(blade.items())
    else:
        pairs = [(f"Blade {i + 1}", item) for i, item in enumerate(blade)]
    if not pairs:
        raise ValueError("Provide at least one blade.")
    results = []
    for name, geometry in pairs:
        try:
            result = _analyze_one(geometry, **options)
        except Exception as exc:
            raise RuntimeError(f"Analysis failed for {name}: {exc}") from exc
        result.name = str(name)
        results.append(result)
    return AnalysisSet(results, [str(name) for name, _ in pairs])


def _analyze_one(
    blade: Mapping,
    *,
    rpm: float = 7000,
    v_inf: float = 0.0,
    material: Material | None = None,
    observers=None,
    acoustics: bool = True,
    samples_per_revolution: int = 128,
    revolutions: int = 2,
    environment: Environment | None = None,
) -> Analysis:
    """Run BEMT, beam stress, and optionally tonal F1A + broadband BPM noise.

    Observers are Cartesian (x, y, z) positions in metres in the acoustic
    frame (rotation axis x), shape (n, 3). Default: (1, 0, -1) m. Overall
    noise is the incoherent energy sum of the two models, per observer.
    Increase time resolution and duration to check acoustic convergence.
    """
    _positive(rpm, "rpm")
    if not np.isfinite(v_inf) or v_inf < 0:
        raise ValueError("v_inf must be finite and nonnegative (m/s).")
    for value, name, minimum in (
        (samples_per_revolution, "samples_per_revolution", 16),
        (revolutions, "revolutions", 1),
    ):
        if not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}.")
    material = material or Material()
    points = np.asarray([[1.0, 0.0, -1.0]] if observers is None else observers, dtype=float)
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or len(points) == 0
        or not np.all(np.isfinite(points))
        or np.any(np.linalg.norm(points, axis=1) == 0)
    ):
        raise ValueError("observers must be finite nonzero positions of shape (n, 3).")
    propeller = Propeller(
        _geometry(blade),
        environment,
        Simulation(
            revolutions,
            samples_per_revolution,
            "cpu",
        ),
    )
    bemt = BEMT(propeller, rpm=rpm, v_inf=v_inf)
    performance = bemt.performance_for()
    calculator = BladeStressCalculator(propeller)
    stress = calculator.compute_full_stress(material.density, bemt)
    peak = float(np.max(stress.von_mises_stress))
    power = performance.torque * rpm * 2 * np.pi / 60
    summary = {
        "rpm": float(rpm),
        "v_inf_m_s": float(v_inf),
        "thrust_N": performance.thrust,
        "torque_Nm": performance.torque,
        "power_W": power,
        "efficiency": performance.thrust * v_inf / power if power > 0 else np.nan,
        "figure_of_merit": performance.figure_of_merit,
        "mass_kg": calculator.compute_propeller_mass(material.density),
        "max_stress_Pa": peak,
        "stress_margin": material.allowable_stress / peak if peak > 0 else np.inf,
    }
    noise = pd.DataFrame(points, columns=["x_m", "y_m", "z_m"])
    if acoustics:
        tonal = F1A(propeller, bemt)
        broadband = BPM(propeller, bemt, kinematics=tonal.kinematics)
        tonal.run(points, propeller.simulation.duration)
        broadband.run(points, propeller.simulation.duration)
        for name, model in (("tonal", tonal), ("broadband", broadband)):
            noise[f"{name}_dBA"] = model.oaspl.detach().cpu().numpy()
        noise["total_dBA"] = (
            10
            * np.logaddexp(
                noise.tonal_dBA * np.log(10) / 10,
                noise.broadband_dBA * np.log(10) / 10,
            )
            / np.log(10)
        )
        summary["max_noise_dBA"] = float(noise.total_dBA.max())
    sections = bemt.solution_for().copy()
    dynamic_load = 0.5 * propeller.environment.rho * sections.relative_velocity**2 * sections.chord
    sections["lift_per_span_N_m"] = dynamic_load * sections.lift_coefficient
    sections["drag_per_span_N_m"] = dynamic_load * sections.drag_coefficient
    sections["section_lift_N"] = sections.lift_per_span_N_m * sections.dr
    sections["section_drag_N"] = sections.drag_per_span_N_m * sections.dr
    name = str(blade.get("metadata", {}).get("name", "Blade"))
    return Analysis(summary, sections, stress, noise, propeller, bemt, name)


def analyze_many(blades: Iterable[Mapping], **kwargs) -> pd.DataFrame:
    """Analyze sequentially, retaining only summaries to bound result memory.

    Rows follow input order. Errors propagate with the failing blade index;
    no failed geometry is silently omitted. Slice a large dataset first.
    """
    rows = []
    for index, blade in enumerate(blades):
        try:
            rows.append(analyze(blade, **kwargs).summary)
        except Exception as exc:
            raise RuntimeError(f"Analysis failed for blade {index}: {exc}") from exc
    return pd.DataFrame(rows).rename_axis("blade_index")
