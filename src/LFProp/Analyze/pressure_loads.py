"""Thrust, torque, stress and noise computed from a blade surface pressure.

The surface pressure is integrated over every section contour to strip loads.
Those loads feed the same stress and F1A models that normally consume BEMT
loads, so no aerodynamic solve happens here.

Optional signed shear acts along each surface downstream tangent.
Pressure and shear forces and their pitching moments are integrated together. Broadband (BPM) noise needs
boundary-layer state, not pressure, so ``noise`` returns tonal F1A noise only.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..propeller import Propeller
from .aeroacoustics.f1a import F1A
from .environment import Environment
from .simulation import Simulation
from .stress import BladeStressCalculator, BladeStressResult


@dataclass(frozen=True)
class Material:
    density: float = 1200.0
    allowable_stress: float = 40e6


def _positive(value, name):
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive.")


def _blade_mass(geometry, density):
    widths = np.diff(geometry["r"])
    areas = geometry["cross_section"]
    return float(
        np.sum(0.5 * (areas[:-1] + areas[1:]) * widths) * density * geometry["n_blades"]
    )


__all__ = ["PressureLoads"]


class _FrozenLoads:
    """Minimal BEMT stand-in exposing frozen strip loads to stress and F1A."""

    def __init__(self, propeller, rpm, v_inf, strips):
        self.propeller = propeller
        self.operating_points = [(rpm, v_inf)]
        self.has_single_operating_point = True
        self._strips = strips

    def resolve_operating_point(self, rpm=None, v_inf=None):
        if rpm is None and v_inf is None:
            return self.operating_points[0]
        if (float(rpm), float(v_inf)) != self.operating_points[0]:
            raise ValueError(
                "Loads exist only for the operating point they were built at."
            )
        return float(rpm), float(v_inf)

    def solution_for(self, rpm=None, v_inf=None):
        self.resolve_operating_point(rpm, v_inf)
        return self._strips


def _contour_forces(profile: np.ndarray, pressure: np.ndarray) -> np.ndarray:
    """Return the pressure force ``(Fx, Fz)`` on each contour segment, per unit span.

    ``profile`` is the physical (x, z) contour; the surface is closed with a
    straight trailing-edge segment. Pressure acts inward: dF = -p n ds.
    """
    x, z = profile[:, 0], profile[:, 1]
    xn, zn = np.roll(x, -1), np.roll(z, -1)
    p = 0.5 * (pressure + np.roll(pressure, -1))
    # For a counter-clockwise contour the outward normal times ds is (dz, -dx).
    orientation = 1.0 if 0.5 * np.sum(x * zn - xn * z) > 0 else -1.0
    normal_ds = orientation * np.column_stack((zn - z, -(xn - x)))
    return -p[:, None] * normal_ds


class PressureLoads:
    """Blade loads, stress and noise from a surface pressure and operating point.

    Args:
        blade: Blade geometry dictionary, as returned by ``load_apc``.
        pressure: A ``SurfacePressure`` (or a sequence of per-station gauge
            pressure arrays in Pa). Each array has one value per contour point
            of that station's airfoil. NaN or missing stations carry no load.
        shear: Optional per-contour signed wall shear in Pa (or SurfaceShear).
            Positive is LE to TE on each face; negative values are retained.
            Missing shear segments are omitted; strips.shear_coverage reports
            the integrated fraction of surface length. The TE cap has no shear.
        rpm: Rotational speed.
        v_inf: Axial freestream speed in m/s.
        environment: Optional ``Environment``; defaults to sea-level air.
        samples_per_revolution, revolutions: Acoustic time resolution.

    Loads are totals over all blades. ``thrust`` and ``torque`` are positive for
    a propeller producing thrust and absorbing power.
    """

    def __init__(
        self,
        blade: Mapping,
        pressure,
        *,
        rpm: float,
        shear=None,
        v_inf: float = 0.0,
        environment: Environment | None = None,
        samples_per_revolution: int = 128,
        revolutions: int = 2,
    ):
        _positive(rpm, "rpm")
        if not np.isfinite(v_inf) or v_inf < 0:
            raise ValueError("v_inf must be finite and nonnegative (m/s).")
        self.rpm, self.v_inf = float(rpm), float(v_inf)
        self.propeller = (
            blade
            if isinstance(blade, Propeller)
            else Propeller(
                dict(blade),
                environment,
                Simulation(revolutions, samples_per_revolution, "cpu"),
            )
        )
        arrays = getattr(pressure, "pressure_Pa", pressure)
        geometry = self.propeller.geometry
        if not isinstance(arrays, Sequence) or len(arrays) != len(geometry["r"]):
            raise ValueError("Provide one pressure array per radial station.")
        self.pressure_Pa = tuple(np.asarray(values, dtype=float) for values in arrays)

        shear_arrays = getattr(shear, "shear_Pa", shear)
        if shear_arrays is None:
            shear_arrays = [np.zeros_like(a) for a in self.pressure_Pa]
        if len(shear_arrays) != len(geometry["r"]):
            raise ValueError("Provide one shear array per radial station.")
        self.shear_Pa = tuple(np.asarray(a, dtype=float) for a in shear_arrays)
        for i, (pressure_values, shear_values, profile) in enumerate(
            zip(self.pressure_Pa, self.shear_Pa, geometry["airfoils"], strict=True)
        ):
            if pressure_values.shape != (len(profile),) or shear_values.shape != (
                len(profile),
            ):
                raise ValueError(
                    f"Station {i}: pressure and shear must match contour points."
                )
            if np.isinf(pressure_values).any() or np.isinf(shear_values).any():
                raise ValueError("Surface fields must not contain infinity.")
        self._calculator = BladeStressCalculator(self.propeller)
        self.strips = self._integrate()
        self._source = _FrozenLoads(self.propeller, self.rpm, self.v_inf, self.strips)

    def _integrate(self) -> pd.DataFrame:
        geometry = self.propeller.geometry
        n = len(geometry["r"])
        active = np.asarray(self.propeller.aerodynamic_section_mask, dtype=bool)
        axial, tangential, moment = np.zeros(n), np.zeros(n), np.zeros(n)
        coverage = np.zeros(n)
        for i in range(n):
            values = self.pressure_Pa[i]
            if not active[i] or not np.all(np.isfinite(values)):
                continue
            profile = self._calculator._physical_profile(i)[:, [0, 2]]
            if values.shape != (len(profile),):
                raise ValueError(
                    f"Station {i}: pressure has {values.shape} values for "
                    f"{len(profile)} contour points."
                )
            segments = _contour_forces(profile, values)
            # Stored contours run TE -> upper -> LE -> lower -> TE. Tangent
            # direction is downstream on both faces, independent of contour order.
            delta = np.roll(profile, -1, axis=0) - profile
            local = np.asarray(geometry["airfoils"][i])
            leading = int(np.argmin(local[:, 0]))
            orientation = np.where(np.arange(len(profile)) < leading, -1.0, 1.0)
            tau = 0.5 * (self.shear_Pa[i] + np.roll(self.shear_Pa[i], -1))
            valid = np.isfinite(tau)
            valid[-1] = False  # closing trailing-edge cap has no shear prediction
            lengths = np.linalg.norm(delta, axis=1)
            coverage[i] = lengths[valid].sum() / max(lengths[:-1].sum(), 1e-30)
            segments += np.where(valid, tau, 0)[:, None] * orientation[:, None] * delta
            midpoints = 0.5 * (profile + np.roll(profile, -1, axis=0))
            quarter = self._calculator._quarter_chord(i)[[0, 2]]
            arm = midpoints - quarter
            width = geometry["dr"][i] * geometry["n_blades"]
            tangential[i] = segments[:, 0].sum() * width
            axial[i] = segments[:, 1].sum() * width
            moment[i] = (
                np.sum(arm[:, 1] * segments[:, 0] - arm[:, 0] * segments[:, 1]) * width
            )
        return pd.DataFrame(
            {
                "shear_coverage": coverage,
                "section_thrust": axial,
                "section_torque": tangential * np.asarray(geometry["r"]),
                "section_pitching_moment": moment,
            }
        )

    @classmethod
    def from_bemt(cls, bemt, rpm=None, v_inf=None, *, include_shear=True):
        """Integrate frozen surface fields; do not add them to CL/CD loads.

        Missing shear segments are omitted and reported by shear_coverage.
        The inflow is the original BEMT solution, without aerodynamic feedback.
        """
        if getattr(bemt, "collective_deg", 0):
            raise ValueError(
                "Surface load integration currently requires zero collective pitch."
            )
        rpm, v_inf = bemt.resolve_operating_point(rpm, v_inf)
        pressure, shear = bemt.surface_fields_for(rpm, v_inf)
        if not include_shear:
            shear = None
        return cls(bemt.propeller, pressure, shear=shear, rpm=rpm, v_inf=v_inf)

    @property
    def thrust(self) -> float:
        """Total thrust in N."""
        return float(self.strips.section_thrust.sum())

    @property
    def torque(self) -> float:
        """Total torque in N·m."""
        return float(self.strips.section_torque.sum())

    @property
    def power(self) -> float:
        """Shaft power in W."""
        return self.torque * self.rpm * 2 * np.pi / 60

    @property
    def efficiency(self) -> float:
        """Propulsive efficiency T·V / P (zero at static conditions)."""
        return self.thrust * self.v_inf / self.power if self.power > 0 else float("nan")

    def stress(self, material: Material | None = None) -> BladeStressResult:
        """Beam stress from pressure and shear loads plus centrifugal loading."""
        material = material or Material()
        return self._calculator.compute_full_stress(material.density, self._source)

    def mass(self, material: Material | None = None) -> float:
        """Propeller mass in kg."""
        material = material or Material()
        return _blade_mass(self.propeller.geometry, material.density)

    def noise(self, observers=None) -> pd.DataFrame:
        """Tonal (loading + thickness) F1A noise at Cartesian observers in m.

        Observers are (n, 3) positions in the acoustic frame (rotation axis x);
        the default is (1, 0, -1) m.
        """
        points = np.asarray(
            [[1.0, 0.0, -1.0]] if observers is None else observers, dtype=float
        )
        if points.ndim != 2 or points.shape[1] != 3 or not np.all(np.isfinite(points)):
            raise ValueError("observers must be finite positions of shape (n, 3).")
        model = F1A(self.propeller, self._source)
        model.run(points, self.propeller.simulation.duration)
        table = pd.DataFrame(points, columns=["x_m", "y_m", "z_m"])
        table["tonal_dBA"] = model.oaspl.detach().cpu().numpy()
        return table

    def summary(self, material: Material | None = None) -> dict:
        """Thrust, torque, power, efficiency and peak stress in one dict."""
        material = material or Material()
        peak = float(np.max(self.stress(material).von_mises_stress))
        return {
            "rpm": self.rpm,
            "v_inf_m_s": self.v_inf,
            "thrust_N": self.thrust,
            "torque_Nm": self.torque,
            "power_W": self.power,
            "efficiency": self.efficiency,
            "mass_kg": self.mass(material),
            "max_stress_Pa": peak,
            "stress_margin": material.allowable_stress / peak if peak > 0 else np.inf,
        }
