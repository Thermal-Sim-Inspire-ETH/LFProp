"""Tensor-product Bernstein FFD of a blade in its stationary blade frame.

The box axes are chordwise, radial, and axial (metres). Optional radial
displacements move individual control points. The deformed surface is sliced
at constant radii to recover planar BEMT and stress sections. The root control
plane is fixed; blade length follows the deformed surface.
"""

from collections.abc import Mapping, Sequence
from copy import deepcopy
from math import comb
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]
BladeGeometry = dict[str, Any]
MOVING_AXES = (0, 2)


class FFDBox:
    """Cache a reference blade and its Bernstein control-point influence weights."""

    def __init__(
        self,
        geometry: Mapping[str, Any],
        control_points: Sequence[int] = (2, 5, 2),
        max_displacement: float = 0.003,
        displacement_mode: str = "total",
        displacement_steps: int = 1,
        allow_radial_movement: bool = False,
    ) -> None:
        self.geometry = deepcopy(geometry)
        raw = np.asarray(control_points)
        if raw.shape != (3,) or np.any(raw != raw.astype(int)) or np.any(raw < 2):
            raise ValueError("control_points must contain three integers >= 2.")
        self.control_points = tuple(int(v) for v in raw)
        self.max_displacement = float(max_displacement)
        if not np.isfinite(self.max_displacement) or self.max_displacement <= 0:
            raise ValueError("max_displacement must be positive and finite (metres).")
        if displacement_mode not in {"total", "parent"}:
            raise ValueError("displacement_mode must be 'total' or 'parent'.")
        if int(displacement_steps) != displacement_steps or displacement_steps < 1:
            raise ValueError("displacement_steps must be a positive integer.")
        self.displacement_mode = displacement_mode
        self.displacement_steps = int(displacement_steps)
        if not isinstance(allow_radial_movement, bool):
            raise ValueError("allow_radial_movement must be a boolean.")
        self.allow_radial_movement = allow_radial_movement
        self.moving_axes = (0, 1, 2) if allow_radial_movement else MOVING_AXES
        self.points = self._build_section_points(geometry)
        cloud = np.concatenate(self.points)
        self.origin = cloud.min(axis=0)
        self.length = np.ptp(cloud, axis=0)
        if np.any(self.length <= 0):
            raise ValueError("FFD reference must span a nondegenerate 3D box.")
        self.active = [
            (i, j, k, a)
            for i in range(self.control_points[0])
            for j in range(1, self.control_points[1])
            for k in range(self.control_points[2])
            for a in self.moving_axes
        ]
        self._axis_masks = {
            axis: np.array([coordinate == axis for *_, coordinate in self.active])
            for axis in self.moving_axes
        }
        self.dim = len(self.active)
        extent = self.max_displacement * (
            self.displacement_steps if self.displacement_mode == "parent" else 1
        )
        self.bounds = np.tile([-extent, extent], (self.dim, 1))
        self.weights = [self._influence_weights(points) for points in self.points]

    @staticmethod
    def _build_section_points(geometry: Mapping[str, Any]) -> list[FloatArray]:
        """Transform normalized profiles using LFProp's leading-edge datum."""
        sections = zip(
            *(
                geometry[key]
                for key in ("r", "chord", "twist", "sweep", "rake", "airfoils")
            ),
            strict=True,
        )
        points = []
        for radius, chord, twist, sweep, rake, airfoil in sections:
            profile = np.asarray(airfoil, dtype=float) * chord
            x, z = profile.T
            angle = np.deg2rad(twist)
            cosine, sine = np.cos(angle), np.sin(angle)
            points.append(
                np.column_stack(
                    (
                        x * cosine + z * sine - sweep,
                        np.full(len(profile), radius),
                        -x * sine + z * cosine + rake,
                    )
                )
            )
        return points

    def _influence_weights(self, points: FloatArray) -> FloatArray:
        """Evaluate the tensor-product Bernstein basis at each reference point."""
        coordinates = (points - self.origin) / self.length
        bases = []
        for coordinate, count in zip(coordinates.T, self.control_points, strict=True):
            degree = count - 1
            bases.append(
                np.stack(
                    [
                        comb(degree, index)
                        * coordinate**index
                        * (1 - coordinate) ** (degree - index)
                        for index in range(count)
                    ],
                    axis=1,
                )
            )
        return np.stack(
            [
                bases[0][:, i] * bases[1][:, j] * bases[2][:, k]
                for i, j, k, _ in self.active
            ],
            axis=1,
        )

    def deform(
        self,
        parameters: ArrayLike,
        *,
        tip_radius: float | None = None,
        n_blades: int | None = None,
    ) -> BladeGeometry:
        """Apply control displacements and return an independent analysis geometry."""
        values = np.asarray(parameters, dtype=float)
        if values.shape != (self.dim,) or not np.all(np.isfinite(values)):
            raise ValueError(f"FFD requires {self.dim} finite control displacements.")
        if self.allow_radial_movement and tip_radius is not None:
            raise ValueError("Radial FFD determines blade length; omit tip_radius.")
        result = deepcopy(self.geometry)
        # Preserve the original geometry exactly at the undeformed design.
        if np.any(values):
            self._deform_sections(result, values)
        if tip_radius is not None:
            self._scale_span(result, tip_radius)
        if n_blades is not None:
            result["n_blades"] = int(n_blades)
        result["metadata"] = {
            "parametrization": "ffd",
            "control_points": self.control_points,
            "max_displacement": self.max_displacement,
            "displacement_mode": self.displacement_mode,
            "displacement_steps": self.displacement_steps,
            "allow_radial_movement": self.allow_radial_movement,
            "control_displacements": values.tolist(),
        }
        return result

    def _deform_sections(self, result: BladeGeometry, values: FloatArray) -> None:
        sections = []
        for points, weights in zip(self.points, self.weights, strict=True):
            moved = points.copy()
            for axis, mask in self._axis_masks.items():
                moved[:, axis] += weights[:, mask] @ values[mask]
            sections.append(moved)
        radial_mask = self._axis_masks.get(1)
        if radial_mask is not None and np.any(values[radial_mask]):
            sections = self._reslice_surface(result, sections)
        for index, moved in enumerate(sections):
            profile = np.asarray(self.geometry["airfoils"][index])
            leading_index = np.argmin(profile[:, 0])
            trailing_index = np.argmax(profile[:, 0])
            leading_edge = moved[leading_index, [0, 2]]
            direction = moved[trailing_index, [0, 2]] - leading_edge
            chord = np.linalg.norm(direction)
            if chord <= 1e-8:
                raise ValueError("FFD collapsed a blade section.")
            tangent = direction / chord
            normal = np.array([-tangent[1], tangent[0]])
            local = moved[:, [0, 2]] - leading_edge
            result["airfoils"][index] = (
                np.column_stack((local @ tangent, local @ normal)) / chord
            )
            result["chord"][index] = chord
            result["twist"][index] = -np.rad2deg(np.arctan2(tangent[1], tangent[0]))
            result["sweep"][index], result["rake"][index] = (
                -leading_edge[0],
                leading_edge[1],
            )

    def _reslice_surface(
        self, result: BladeGeometry, sections: list[FloatArray]
    ) -> list[FloatArray]:
        """Intersect corresponding spanwise surface tracks with radial planes.

        Tracks are piecewise linear between reference profile vertices. Use the
        shortest tip track so every new section has a complete closed profile,
        without extrapolating across a warped tip. Folded tracks are invalid.
        """
        if len({len(section) for section in sections}) != 1:
            raise ValueError("Radial FFD requires corresponding profile vertices.")
        surface = np.stack(sections)
        radial_tracks = surface[:, :, 1]
        if not np.all(np.isfinite(surface)) or np.any(
            np.diff(radial_tracks, axis=0) <= 0
        ):
            raise ValueError("Radial FFD folded or collapsed the blade surface.")
        tip = float(np.min(radial_tracks[-1]))
        hub = float(result["hub_radius"])
        reference_tip = float(self.geometry["tip_radius"])
        if not np.isfinite(tip) or tip <= hub:
            raise ValueError("Radial FFD shortened the blade inside its hub.")
        reference_radii = np.asarray(self.geometry["r"], dtype=float)
        radii = np.where(
            reference_radii <= hub,
            reference_radii,
            hub + (reference_radii - hub) * (tip - hub) / (reference_tip - hub),
        )
        radii[reference_radii == reference_tip] = tip
        if radii[0] < np.max(radial_tracks[0]) or radii[-1] > tip:
            raise ValueError("Radial FFD cannot construct complete planar sections.")
        planar = np.empty_like(surface)
        planar[:, :, 1] = radii[:, None]
        for vertex in range(surface.shape[1]):
            for axis in (0, 2):
                planar[:, vertex, axis] = np.interp(
                    radii, radial_tracks[:, vertex], surface[:, vertex, axis]
                )
        result["r"] = radii
        result["tip_radius"] = tip
        if "dr" in result:
            from ...geometry import _radial_widths

            result["dr"] = _radial_widths(radii)
        return list(planar)

    @staticmethod
    def _scale_span(result: BladeGeometry, tip_radius: float) -> None:
        # Span scaling leaves the physical hub fixed.
        hub = float(result["hub_radius"])
        scale = (tip_radius - hub) / (result["tip_radius"] - hub)
        radii = np.asarray(result["r"])
        result["r"] = np.where(radii <= hub, radii, hub + (radii - hub) * scale)
        if "dr" in result:
            from ...geometry import _radial_widths

            result["dr"] = _radial_widths(result["r"])
        result["tip_radius"] = float(tip_radius)
