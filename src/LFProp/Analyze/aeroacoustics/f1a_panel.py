"""Chord-resolved solid-surface Farassat 1A using frozen NeuralFoil pressure."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch

from .._structural_pressure import surface_pressure
from ..kinematics import Kinematics
from .f1a import F1A


class F1APanel(F1A):
    """Panel surface variant of :class:`F1A`, with the same run/results API.

    Each active BEMT station is an extruded airfoil strip of width ``dr``.
    ``panels_per_side`` cosine-spaced panels cover each surface; a trailing-edge
    panel closes finite-thickness profiles. Radial end caps, spanwise surface
    slopes and viscous traction are neglected (strip approximation).

    Pressure is obtained through the shared structural-pressure provider:
    ``p - p_inf = q * (1 - (ue/vinf)**2)``. Optional frozen ``pressure`` has
    shape (all stations, 2, x), upper then lower, in Pa; provide ``pressure_x``
    in x/c alongside it. Endpoint pressure is held at the nearest supplied
    value. Loads follow the existing BEMT F1A force-on-blade convention
    (negative pressure times outward normal), without renormalization to the
    BEMT integrated lift/drag.

    Thickness uses the solid-surface integral (Farassat, NASA/TM-2007-214853,
    eq. 67). Loading, retarded times, observer batching and spectra reuse F1A.
    Motion is rigid rotation in a stationary acoustic medium, as in F1A.
    Steady pressure does not represent turbulent or unsteady aerodynamic noise.
    """

    def __init__(
        self,
        propeller,
        bemt,
        *,
        panels_per_side=32,
        rpm=None,
        v_inf=None,
        pressure=None,
        pressure_x=None,
    ):
        if (
            isinstance(panels_per_side, bool)
            or int(panels_per_side) != panels_per_side
            or panels_per_side < 2
        ):
            raise ValueError("panels_per_side must be an integer >= 2.")
        if bool(getattr(bemt, "collective_deg", 0.0)):
            raise ValueError("F1APanel currently requires zero collective pitch.")
        super().__init__(propeller, bemt, rpm=rpm, v_inf=v_inf)
        self.panels_per_side = int(panels_per_side)
        self.pressure, self.pressure_x, self.pressure_confidence = surface_pressure(
            SimpleNamespace(geometry=propeller.geometry, propeller=propeller),
            bemt,
            self.rpm,
            self.v_inf,
            pressure,
            pressure_x,
        )
        base = self.kinematics
        station_ids, centers, area_vectors, panel_pressure = [], [], [], []
        edges = 0.5 * (1 - np.cos(np.linspace(0, np.pi, self.panels_per_side + 1)))
        import aerosandbox as asb

        for station in np.flatnonzero(self.section_mask):
            foil = asb.Airfoil(coordinates=propeller.geometry["airfoils"][station])
            upper = foil.upper_coordinates()[::-1]
            lower = foil.lower_coordinates()
            surfaces = []
            for side, coordinates in enumerate((upper, lower)):
                order = np.argsort(coordinates[:, 0], kind="stable")
                coords = coordinates[order]
                z = np.interp(edges, coords[:, 0], coords[:, 1])
                points = np.column_stack((edges, np.zeros_like(edges), z))
                surfaces.append(points)
                start, end = points[:-1], points[1:]
                delta = end - start
                # Upper outward normal points towards positive airfoil z.
                vectors = np.column_stack(
                    (-delta[:, 2], np.zeros(len(delta)), delta[:, 0])
                )
                if side == 1:
                    vectors *= -1
                centers.extend((start + end) / 2)
                area_vectors.extend(vectors)
                station_ids.extend([station] * len(delta))
                panel_pressure.extend(
                    np.interp(
                        (edges[:-1] + edges[1:]) / 2,
                        self.pressure_x,
                        self.pressure[station, side],
                    )
                )
            # Close a blunt trailing edge. Leading edges coincide on valid foils.
            delta = surfaces[0][-1] - surfaces[1][-1]
            if np.linalg.norm(delta) > 1e-12:
                centers.append((surfaces[0][-1] + surfaces[1][-1]) / 2)
                area_vectors.append([delta[2], 0, -delta[0]])
                station_ids.append(station)
                panel_pressure.append(self.pressure[station, :, -1].mean())
        self.panel_station_indices = np.asarray(station_ids, dtype=int)
        ids = self.panel_station_indices

        def tensor(value):
            return torch.as_tensor(value, dtype=self.dtype, device=self.device)

        rotation = base.airfoil_to_blade_rotation_matrix[ids]
        local = tensor(np.asarray(centers)) * propeller.section_chord[ids, None]
        position = torch.einsum("sij,sj->si", rotation, local)
        position += base.airfoil_origin_blade_frame[ids]
        vectors = tensor(np.asarray(area_vectors))
        vectors *= (propeller.section_chord[ids] * propeller.section_width[ids])[
            :, None
        ]
        self.panel_area_vectors = torch.einsum("sij,sj->si", rotation, vectors)
        self.panel_areas = torch.linalg.vector_norm(self.panel_area_vectors, dim=-1)
        self.panel_normals = self.panel_area_vectors / self.panel_areas[:, None]
        self.panel_pressure = tensor(panel_pressure)
        self.loads = -self.panel_pressure[:, None] * self.panel_area_vectors
        # Encode actual surface centroids in the existing rigid-body machinery.
        self.kinematics = Kinematics(
            propeller,
            self.rpm,
            section_geometry={
                "r": position[:, 1],
                "rake": position[:, 0],
                "sweep": position[:, 2],
                "chord": torch.zeros_like(position[:, 0]),
                "twist": propeller.section_twist_rad[ids] * (180 / np.pi),
            },
        )
        self.n_spanwise_sections = self.n_sections
        for name in ("radius", "width", "area", "chord", "twist_rad", "sweep", "rake"):
            setattr(self, f"section_{name}", getattr(propeller, f"section_{name}")[ids])
        self.n_sections = len(ids)  # F1A's source axis now enumerates panels.
        self._selected_sections = torch.ones(
            self.n_sections, dtype=torch.bool, device=self.device
        )
        self.dipole_strength = (
            torch.full_like(self.panel_areas, 1 / (4 * np.pi)) / self.a_inf
        )
        self.thickness_strength = torch.zeros_like(self.panel_areas)
        self._initialize_loading()
        self.global_normals = torch.einsum(
            "tbij,sj->tbsi",
            self.kinematics.blade_to_global_rotation_matrix,
            self.panel_normals,
        )
        # v.n is invariant under rigid rotation, so its material derivative is 0.
        self.normal_velocity = torch.sum(
            self.kinematics.section_velocity_global_frame * self.global_normals,
            dim=-1,
        )
        mach = self.kinematics.section_velocity_global_frame / self.a_inf
        if bool((torch.linalg.vector_norm(mach, dim=-1) >= 1).any()):
            raise ValueError("F1APanel requires subsonic surface motion.")

    def _thickness_source_pressure(
        self, compact_kernel, r, rhat, velocity, acceleration, doppler
    ):
        mach = velocity / self.a_inf
        mr = torch.sum(mach * rhat, dim=-1)
        m2 = torch.sum(mach.square(), dim=-1)
        acceleration_r = torch.sum(acceleration * rhat, dim=-1) / self.a_inf
        return (
            self.rho
            / (4 * np.pi)
            * self.panel_areas[None, None, None, :]
            * self.normal_velocity.unsqueeze(0)
            * (r * acceleration_r + self.a_inf * (mr - m2))
            / r.square()
            * doppler**3
        )
