"""Three-dimensional beam-resultant stress analysis for propeller blades."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ..propeller import Propeller

if TYPE_CHECKING:
    from .aerodynamics import BEMT
    from .enriched import EnrichedBladeModel, EnrichedBladeStressResult
    from .solid import SolidBladeStressResult


@dataclass(frozen=True, slots=True)
class BladeStressResult:
    """Section stresses and internal resultants for one operating point.

    Arrays use the stored radial-station order. Normal and shear stresses have
    one value per airfoil boundary point. Vectors use structural coordinates:
    tangential ``x``, radial ``y``, and propeller-axis ``z``.
    """

    centrifugal_stress: np.ndarray
    axial_stress: np.ndarray
    bending_stress: np.ndarray
    normal_stress: np.ndarray
    torsional_shear_stress: np.ndarray
    von_mises_stress: np.ndarray
    internal_force: np.ndarray
    internal_moment: np.ndarray
    section_centroids: np.ndarray
    quarter_chords: np.ndarray


@dataclass(frozen=True, slots=True)
class BladeDeformationResult:
    """Small static deformation of the blade reference line.

    ``displacement`` and ``rotation`` contain one global vector per stored
    radial station. The displacement components are tangential, radial, and
    axial. Rotations are small rotation vectors about those same axes.
    """

    displacement: np.ndarray
    rotation: np.ndarray
    deformed_centroids: np.ndarray


@dataclass(frozen=True, slots=True)
class _SectionGeometry:
    profiles: tuple[np.ndarray, ...]
    centroids: np.ndarray
    quarter_chords: np.ndarray
    areas: np.ndarray
    i_xx: np.ndarray
    i_zz: np.ndarray
    i_xz: np.ndarray


class BladeStressCalculator:
    """Evaluate normal and torsional stress in a solid propeller blade.

    The blade is treated as a small-deflection beam cut by the stored radial
    section planes. Centrifugal loads use exact polynomial volume quadrature, including
    intrinsic segment couples;
    aerodynamic thrust and tangential force act at section quarter chord.
    Sweep and rake enter through the full three-dimensional moment arm.

    Saint-Venant torsion is approximated with the equivalent ellipse that has
    the section's area and principal second moments. This is exact for an
    ellipse and provides a documented engineering approximation for a solid
    airfoil. It is not a thin-wall or composite-laminate torsion model.
    """

    def __init__(self, propeller: Propeller) -> None:
        self.propeller = propeller
        self.geometry = propeller.geometry

    def compute_centrifugal_stress(
        self,
        material_density: float,
        angular_velocity: float,
    ) -> np.ndarray:
        """Return corrected centrifugal axial stress at each section in Pa.

        The full outboard centrifugal force is divided by the area of the
        section carrying that force. Sweep/rake bending is included by
        :meth:`compute_full_stress`.
        """
        sections = self._section_geometry()
        _, forces = self._centrifugal_segment_loads(
            sections,
            material_density,
            angular_velocity,
        )
        stress = np.zeros(len(sections.profiles), dtype=float)
        for index in range(len(stress) - 1):
            stress[index] = np.sum(forces[index:, 1]) / sections.areas[index]
        return stress

    def compute_bending_stress(
        self,
        section_thrust: Iterable[float],
        section_torque: Iterable[float],
        section_pitching_moment: Iterable[float] | None = None,
    ) -> np.ndarray:
        """Return aerodynamic bending stress over each airfoil polygon.

        Inputs are per-blade strip loads. Thrust acts axially, torque is
        converted to tangential force, and pitching moment acts about the
        radial axis at quarter chord.
        """
        sections = self._section_geometry()
        aerodynamic_forces, pitching_moments = self._aerodynamic_loads(
            section_thrust,
            section_torque,
            section_pitching_moment,
        )
        _, moments = self._accumulate_resultants(
            sections,
            np.empty((0, 3)),
            np.empty((0, 3)),
            aerodynamic_forces,
            pitching_moments,
        )
        return self._bending_normal_stress(sections, moments)

    def compute_full_stress(
        self,
        material_density: float,
        bemt: BEMT,
        rpm: float | None = None,
        v_inf: float | None = None,
    ) -> BladeStressResult:
        """Return sweep/rake-aware stress at one operating point."""
        point = bemt.resolve_operating_point(rpm, v_inf)
        return self.compute_full_stress_batch(
            material_density, bemt, operating_points=[point]
        )[0]

    def compute_full_stress_batch(
        self,
        material_density: float,
        bemt,
        *,
        operating_points=None,
    ) -> list[BladeStressResult]:
        """Evaluate all advance ratios using one geometry/load preparation.

        Accept a multi-operating-point BEMT or a sequence of scalar BEMTs for
        this propeller. Optional (rpm,v_inf) pairs select/order the cases.
        Forces, moments and stresses retain an independent leading case axis
        internally; returned results follow the requested order. Centrifugal
        volume integrals and section stress operators are computed only once.
        """
        from ._structural_pressure import operating_cases

        cases = operating_cases(self, bemt, operating_points)
        sections = self._section_geometry()
        positions, forces, couples = self._centrifugal_segment_resultants(
            sections, material_density, 1.0
        )
        cf_force = np.vstack((np.cumsum(forces[::-1], axis=0)[::-1], np.zeros(3)))
        cm = np.cross(positions, forces) + couples
        cf_moment = np.vstack((np.cumsum(cm[::-1], axis=0)[::-1], np.zeros(3)))
        cf_moment -= np.cross(sections.centroids, cf_force)
        mask = self.propeller.aerodynamic_section_mask
        blade_count = self.propeller.n_blades
        aerodynamic = {}
        all_force = []
        all_moment = []
        for source, rpm, speed in cases:
            key = (id(source), rpm, speed)
            if key not in aerodynamic:
                solution = source.solution_for(rpm, speed)

                def strip(name):
                    if name not in solution:
                        if name != "section_pitching_moment":
                            raise KeyError(name)
                        return np.zeros(len(sections.profiles))
                    return (
                        np.nan_to_num(
                            np.where(mask, solution[name].to_numpy(), 0.0), nan=0.0
                        )
                        / blade_count
                    )

                af, pm = self._aerodynamic_loads(
                    strip("section_thrust"),
                    strip("section_torque"),
                    strip("section_pitching_moment"),
                )
                aerodynamic[key] = (af, pm)
            force, moment = aerodynamic[key]
            all_force.append(force)
            all_moment.append(moment)
        all_force, all_moment = self._aerodynamic_resultants_batch(
            sections, np.asarray(all_force), np.asarray(all_moment)
        )
        omega2 = np.array([(rpm * 2 * np.pi / 60) ** 2 for _, rpm, _ in cases])
        all_force += omega2[:, None, None] * cf_force
        all_moment += omega2[:, None, None] * cf_moment
        profiles = np.asarray(sections.profiles)
        x = profiles[:, :, 0] - sections.centroids[:, None, 0]
        z = profiles[:, :, 2] - sections.centroids[:, None, 2]
        det = sections.i_xx * sections.i_zz - sections.i_xz**2
        inverse = np.divide(
            1.0, det, out=np.zeros_like(det), where=det > np.finfo(float).tiny
        )
        influence_x = (
            sections.i_xz[:, None] * x - sections.i_zz[:, None] * z
        ) * inverse[:, None]
        influence_z = (
            sections.i_xx[:, None] * x - sections.i_xz[:, None] * z
        ) * inverse[:, None]
        bending = (
            all_moment[:, :, 0, None] * influence_x
            + all_moment[:, :, 2, None] * influence_z
        )
        axial = all_force[:, :, 1] / sections.areas
        normal = axial[:, :, None] + bending
        unit_torsion = self._torsional_shear_stress(
            sections, np.ones(len(sections.profiles))
        )
        torsion = abs(all_moment[:, :, 1, None]) * unit_torsion
        vm = np.sqrt(normal**2 + 3 * torsion**2)
        omega2 = np.array([(rpm * 2 * np.pi / 60) ** 2 for _, rpm, _ in cases])
        centrifugal = omega2[:, None] * cf_force[None, :, 1] / sections.areas
        return [
            BladeStressResult(
                centrifugal_stress=centrifugal[i],
                axial_stress=axial[i],
                bending_stress=bending[i],
                normal_stress=normal[i],
                torsional_shear_stress=torsion[i],
                von_mises_stress=vm[i],
                internal_force=all_force[i],
                internal_moment=all_moment[i],
                section_centroids=sections.centroids,
                quarter_chords=sections.quarter_chords,
            )
            for i in range(len(cases))
        ]

    def compute_stress(
        self,
        material_density: float,
        bemt: BEMT,
        rpm: float | None = None,
        v_inf: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return corrected centrifugal and full 3D bending stress.

        This compatibility wrapper preserves the original two-array API.
        Use :meth:`compute_full_stress` for torsional shear, von Mises stress,
        and internal resultants.
        """
        result = self.compute_full_stress(material_density, bemt, rpm, v_inf)
        return result.centrifugal_stress, result.bending_stress

    def prepare_enriched_stress(
        self,
        youngs_modulus: float,
        poisson_ratio: float,
        **options: Any,
    ) -> EnrichedBladeModel:
        """Prepare cached span-coupled section modes for repeated load cases.

        See ``LFProp.Analyze.enriched.prepare_enriched_model`` for resolution
        settings. No aerodynamic solve or Docker dependency is required.
        """
        from .enriched import prepare_enriched_model

        return prepare_enriched_model(self, youngs_modulus, poisson_ratio, **options)

    def compute_enriched_stress(
        self,
        material_density: float,
        bemt: BEMT,
        youngs_modulus: float,
        poisson_ratio: float,
        **options: Any,
    ) -> EnrichedBladeStressResult:
        """Coupled actual-profile warping with full 3D stress recovery.

        Preparation is cached by geometry, material and resolution. Subsequent
        load cases reuse the sparse factorization. This is the default optimization formulation; the legacy beam
        remains available through compute_full_stress.
        """
        from .enriched import solve_enriched_stress

        return solve_enriched_stress(
            self, material_density, bemt, youngs_modulus, poisson_ratio, **options
        )

    def compute_enriched_stress_batch(
        self,
        material_density: float,
        bemt,
        youngs_modulus: float,
        poisson_ratio: float,
        **options: Any,
    ) -> list[EnrichedBladeStressResult]:
        """Evaluate all advance ratios with one geometry/factorization setup."""
        from .enriched import solve_enriched_stress_batch

        return solve_enriched_stress_batch(
            self,
            material_density,
            bemt,
            youngs_modulus,
            poisson_ratio,
            **options,
        )

    def compute_solid_stress(
        self,
        material_density: float,
        bemt: BEMT,
        youngs_modulus: float,
        poisson_ratio: float,
        output_directory: str | Path,
        **options: Any,
    ) -> SolidBladeStressResult:
        """Optional full 3D stress; see :func:`solid.solve_solid_stress`.

        Uses quadratic solid elements rather than the affine cross-section
        stress assumption. Requires a local DOLFINx Docker image. Solver and
        mesh settings, frozen pressure input and returned tensor fields are
        documented in ``LFProp.Analyze.solid``.
        """
        from .solid import solve_solid_stress

        return solve_solid_stress(
            self,
            material_density,
            bemt,
            youngs_modulus,
            poisson_ratio,
            output_directory,
            **options,
        )

    def compute_static_deformation(
        self,
        material_density: float,
        bemt: BEMT,
        youngs_modulus: float,
        shear_modulus: float,
        rpm: float | None = None,
        v_inf: float | None = None,
        stress_result: BladeStressResult | None = None,
    ) -> BladeDeformationResult:
        """Return clamped-root Euler-Bernoulli deflection and twist.

        The full sweep/rake-aware resultants from :meth:`compute_full_stress`
        are integrated from the hub radius. Coupled bending uses the complete
        centroidal inertia tensor, axial extension uses ``EA``, and twist uses
        the Saint-Venant torsion constant of the section's equivalent ellipse.
        Shear deformation and geometric/load redistribution are neglected.
        """
        if youngs_modulus <= 0.0 or shear_modulus <= 0.0:
            raise ValueError("Elastic moduli must be positive.")

        result = stress_result or self.compute_full_stress(
            material_density,
            bemt,
            rpm,
            v_inf,
        )
        sections = self._section_geometry()
        radius = np.asarray(self.geometry["r"], dtype=float)
        section_count = len(radius)
        if result.internal_force.shape != (section_count, 3):
            raise ValueError("Stress result does not match the propeller geometry.")

        determinant = sections.i_xx * sections.i_zz - sections.i_xz**2
        valid_bending = determinant > np.finfo(float).tiny
        curvature_x = np.zeros(section_count, dtype=float)
        curvature_z = np.zeros(section_count, dtype=float)
        moment_x = result.internal_moment[:, 0]
        moment_z = result.internal_moment[:, 2]
        curvature_x[valid_bending] = (
            sections.i_zz[valid_bending] * moment_x[valid_bending]
            + sections.i_xz[valid_bending] * moment_z[valid_bending]
        ) / (youngs_modulus * determinant[valid_bending])
        curvature_z[valid_bending] = (
            sections.i_xz[valid_bending] * moment_x[valid_bending]
            + sections.i_xx[valid_bending] * moment_z[valid_bending]
        ) / (youngs_modulus * determinant[valid_bending])

        axial_strain = np.divide(
            result.internal_force[:, 1],
            youngs_modulus * sections.areas,
            out=np.zeros(section_count, dtype=float),
            where=sections.areas > np.finfo(float).tiny,
        )
        torsion_constant = self._equivalent_ellipse_torsion_constant(sections)
        twist_rate = np.divide(
            result.internal_moment[:, 1],
            shear_modulus * torsion_constant,
            out=np.zeros(section_count, dtype=float),
            where=torsion_constant > np.finfo(float).tiny,
        )

        hub_radius = float(self.geometry.get("hub_radius", radius[0]))
        clamp_index = min(
            int(np.searchsorted(radius, hub_radius, side="left")), section_count - 1
        )
        displacement = np.zeros((section_count, 3), dtype=float)
        slope_x = np.zeros(section_count, dtype=float)
        slope_z = np.zeros(section_count, dtype=float)
        twist = np.zeros(section_count, dtype=float)

        for index in range(clamp_index, section_count - 1):
            width = radius[index + 1] - radius[index]
            slope_x[index + 1] = slope_x[index] - 0.5 * width * (
                curvature_z[index] + curvature_z[index + 1]
            )
            slope_z[index + 1] = slope_z[index] + 0.5 * width * (
                curvature_x[index] + curvature_x[index + 1]
            )
            twist[index + 1] = twist[index] + 0.5 * width * (
                twist_rate[index] + twist_rate[index + 1]
            )
            displacement[index + 1, 0] = displacement[index, 0] + 0.5 * width * (
                slope_x[index] + slope_x[index + 1]
            )
            displacement[index + 1, 1] = displacement[index, 1] + 0.5 * width * (
                axial_strain[index] + axial_strain[index + 1]
            )
            displacement[index + 1, 2] = displacement[index, 2] + 0.5 * width * (
                slope_z[index] + slope_z[index + 1]
            )

        rotation = np.column_stack((slope_z, twist, -slope_x))
        return BladeDeformationResult(
            displacement=displacement,
            rotation=rotation,
            deformed_centroids=sections.centroids + displacement,
        )

    def _section_geometry(self) -> _SectionGeometry:
        profiles = []
        centroids = []
        quarter_chords = []
        areas = []
        i_xx = []
        i_zz = []
        i_xz = []

        for index in range(len(self.geometry["r"])):
            profile = self._physical_profile(index)
            area, centroid_x, centroid_z, inertia_xx, inertia_zz, inertia_xz = (
                self._polygon_properties(profile[:, 0], profile[:, 2])
            )
            profiles.append(profile)
            centroids.append((centroid_x, self.geometry["r"][index], centroid_z))
            quarter_chords.append(self._quarter_chord(index))
            areas.append(area)
            i_xx.append(inertia_xx)
            i_zz.append(inertia_zz)
            i_xz.append(inertia_xz)

        return _SectionGeometry(
            profiles=tuple(profiles),
            centroids=np.asarray(centroids),
            quarter_chords=np.asarray(quarter_chords),
            areas=np.asarray(areas),
            i_xx=np.asarray(i_xx),
            i_zz=np.asarray(i_zz),
            i_xz=np.asarray(i_xz),
        )

    def _physical_profile(self, index: int) -> np.ndarray:
        airfoil = np.asarray(self.geometry["airfoils"][index], dtype=float)
        chord = float(self.geometry["chord"][index])
        theta = np.radians(float(self.geometry["twist"][index]))
        x_local = airfoil[:, 0] * chord
        z_local = airfoil[:, 1] * chord
        x = (
            -self.geometry["sweep"][index]
            + np.cos(theta) * x_local
            + np.sin(theta) * z_local
        )
        z = (
            self.geometry["rake"][index]
            - np.sin(theta) * x_local
            + np.cos(theta) * z_local
        )
        return np.column_stack((x, np.full_like(x, self.geometry["r"][index]), z))

    def _quarter_chord(self, index: int) -> np.ndarray:
        chord = float(self.geometry["chord"][index])
        theta = np.radians(float(self.geometry["twist"][index]))
        x_local = 0.25 * chord
        return np.asarray(
            (
                -self.geometry["sweep"][index] + np.cos(theta) * x_local,
                self.geometry["r"][index],
                self.geometry["rake"][index] - np.sin(theta) * x_local,
            )
        )

    def _centrifugal_segment_loads(
        self,
        sections: _SectionGeometry,
        material_density: float,
        angular_velocity: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        positions, forces, _ = self._centrifugal_segment_resultants(
            sections, material_density, angular_velocity
        )
        return positions, forces

    def _centrifugal_segment_resultants(
        self,
        sections: _SectionGeometry,
        material_density: float,
        angular_velocity: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact loads of the piecewise-linearly lofted polygonal blade.

        Three Gauss points integrate raw section moments (degree <= 4).
        Segment couples retain both spanwise centroid covariance and the
        intrinsic radial torque rho*omega**2*integral(x*z)dV. Merely applying
        the resultant at its center of mass loses these couples.
        """
        if not np.isfinite(material_density) or material_density <= 0:
            raise ValueError("Material density must be finite and positive.")
        if not np.isfinite(angular_velocity):
            raise ValueError("Angular velocity must be finite.")
        radius = np.asarray(self.geometry["r"], dtype=float)
        h = np.diff(radius)
        if np.any(h <= 0):
            raise ValueError("Radial stations must be strictly increasing.")
        profiles = np.asarray(sections.profiles)
        g, w = np.polynomial.legendre.leggauss(3)
        t = (g + 1.0) / 2.0
        poly = (1 - t)[None, :, None, None] * profiles[:-1, None]
        poly += t[None, :, None, None] * profiles[1:, None]
        x, z = poly[..., 0], poly[..., 2]
        xn, zn = np.roll(x, -1, axis=-1), np.roll(z, -1, axis=-1)
        cr = x * zn - xn * z
        cr *= np.sign(cr.sum(axis=-1))[..., None]
        area = cr.sum(axis=-1) / 2.0
        sx = ((x + xn) * cr).sum(axis=-1) / 6.0
        sz = ((z + zn) * cr).sum(axis=-1) / 6.0
        sxz = ((2 * x * z + x * zn + xn * z + 2 * xn * zn) * cr).sum(axis=-1) / 24.0
        yy = radius[:-1, None] + h[:, None] * t
        weights = h[:, None] * w / 2.0
        volume = (weights * area).sum(axis=1)
        first = np.stack(
            (
                (weights * sx).sum(axis=1),
                (weights * yy * area).sum(axis=1),
                (weights * sz).sum(axis=1),
            ),
            axis=1,
        )
        positions = first / volume[:, None]
        factor = material_density * angular_velocity**2
        forces = factor * first
        forces[:, 2] = 0.0
        origin_moments = np.zeros_like(forces)
        origin_moments[:, 0] = -factor * (weights * yy * sz).sum(axis=1)
        origin_moments[:, 1] = factor * (weights * sxz).sum(axis=1)
        couples = origin_moments - np.cross(positions, forces)
        return positions, forces, couples

    def _aerodynamic_loads(
        self,
        section_thrust: Iterable[float],
        section_torque: Iterable[float],
        section_pitching_moment: Iterable[float] | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        radius = np.asarray(self.geometry["r"])
        thrust = np.asarray(section_thrust, dtype=float)
        torque = np.asarray(section_torque, dtype=float)
        expected_shape = radius.shape
        if thrust.shape != expected_shape or torque.shape != expected_shape:
            raise ValueError("Section loads must match the radial geometry shape.")
        pitching = (
            np.zeros_like(radius)
            if section_pitching_moment is None
            else np.asarray(section_pitching_moment, dtype=float)
        )
        if pitching.shape != expected_shape:
            raise ValueError("Section pitching moments must match the geometry.")

        drag = np.divide(
            torque,
            radius,
            out=np.zeros_like(torque),
            where=radius != 0.0,
        )
        forces = np.column_stack((drag, np.zeros_like(radius), thrust))
        moments = np.column_stack(
            (np.zeros_like(radius), pitching, np.zeros_like(radius))
        )
        return forces, moments

    @staticmethod
    def _accumulate_resultants(
        sections: _SectionGeometry,
        centrifugal_positions: np.ndarray,
        centrifugal_forces: np.ndarray,
        aerodynamic_forces: np.ndarray,
        pitching_moments: np.ndarray,
        *,
        centrifugal_moments: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        section_count = len(sections.profiles)
        force = np.zeros((section_count, 3))
        origin_moment = np.zeros_like(force)
        if len(centrifugal_forces):
            cm = np.cross(centrifugal_positions, centrifugal_forces)
            if centrifugal_moments is not None:
                cm = cm + centrifugal_moments
            force[:-1] = np.cumsum(centrifugal_forces[::-1], axis=0)[::-1]
            origin_moment[:-1] = np.cumsum(cm[::-1], axis=0)[::-1]

        aerodynamic_force, aerodynamic_moment = (
            BladeStressCalculator._aerodynamic_resultants_batch(
                sections, aerodynamic_forces[None], pitching_moments[None]
            )
        )
        return (
            force + aerodynamic_force[0],
            origin_moment - np.cross(sections.centroids, force) + aerodynamic_moment[0],
        )

    @staticmethod
    def _aerodynamic_resultants_batch(sections, aerodynamic_forces, pitching_moments):
        """One control-volume geometry setup for every case's strip loads."""
        count, stations, _ = aerodynamic_forces.shape
        if stations == 1:
            return np.zeros_like(aerodynamic_forces), np.zeros_like(pitching_moments)
        q = sections.quarter_chords
        radius = sections.centroids[:, 1]
        edges = np.r_[radius[0], (radius[:-1] + radius[1:]) / 2, radius[-1]]
        width = np.diff(edges)
        if np.any(width <= 0):
            raise ValueError("Radial stations must be strictly increasing.")
        left = np.vstack((q[0], (q[:-1] + q[1:]) / 2))
        right = np.vstack(((q[:-1] + q[1:]) / 2, q[-1]))
        wl = radius - edges[:-1]
        wr = edges[1:] - radius
        average = (
            wl[:, None] * (left + q) / 2 + wr[:, None] * (q + right) / 2
        ) / width[:, None]
        fraction = wr / width
        full_moment = np.cross(average, aerodynamic_forces) + pitching_moments
        partial_force = fraction[None, :, None] * aerodynamic_forces
        partial_moment = np.cross((q + right) / 2, partial_force)
        partial_moment += fraction[None, :, None] * pitching_moments
        zeros = np.zeros((count, 1, 3))
        force = (
            np.concatenate(
                (np.cumsum(aerodynamic_forces[:, :0:-1], axis=1)[:, ::-1], zeros),
                axis=1,
            )
            + partial_force
        )
        moment = (
            np.concatenate(
                (np.cumsum(full_moment[:, :0:-1], axis=1)[:, ::-1], zeros), axis=1
            )
            + partial_moment
        )
        return force, moment - np.cross(sections.centroids, force)

    @staticmethod
    def _bending_normal_stress(
        sections: _SectionGeometry,
        internal_moment: np.ndarray,
    ) -> np.ndarray:
        stresses = []
        for index, profile in enumerate(sections.profiles):
            x = profile[:, 0] - sections.centroids[index, 0]
            z = profile[:, 2] - sections.centroids[index, 2]
            i_xx = sections.i_xx[index]
            i_zz = sections.i_zz[index]
            i_xz = sections.i_xz[index]
            m_x = internal_moment[index, 0]
            m_z = internal_moment[index, 2]
            denominator = i_xx * i_zz - i_xz**2
            if denominator <= np.finfo(float).tiny:
                stresses.append(np.zeros_like(x))
                continue
            stresses.append(
                (m_z * i_xx + m_x * i_xz) / denominator * x
                - (m_x * i_zz + m_z * i_xz) / denominator * z
            )
        return np.asarray(stresses)

    @staticmethod
    def _torsional_shear_stress(
        sections: _SectionGeometry,
        torsional_moment: np.ndarray,
    ) -> np.ndarray:
        stresses = []
        for index, profile in enumerate(sections.profiles):
            centered = np.column_stack(
                (
                    profile[:, 0] - sections.centroids[index, 0],
                    profile[:, 2] - sections.centroids[index, 2],
                )
            )
            semi_axes, eigenvectors = BladeStressCalculator._equivalent_ellipse(
                sections,
                index,
            )
            if semi_axes is None:
                stresses.append(np.zeros(len(profile)))
                continue
            coordinates = centered @ eigenvectors
            a, b = semi_axes
            u = coordinates[:, 0]
            v = coordinates[:, 1]
            torque = torsional_moment[index]
            tau_u = -2.0 * torque * v / (np.pi * a * b**3)
            tau_v = 2.0 * torque * u / (np.pi * a**3 * b)
            stresses.append(np.hypot(tau_u, tau_v))
        return np.asarray(stresses)

    @staticmethod
    def _equivalent_ellipse(
        sections: _SectionGeometry,
        index: int,
    ) -> tuple[np.ndarray | None, np.ndarray]:
        """Return equivalent-ellipse semi-axes and principal directions."""
        covariance = np.asarray(
            (
                (sections.i_zz[index], sections.i_xz[index]),
                (sections.i_xz[index], sections.i_xx[index]),
            )
        )
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        if sections.areas[index] <= np.finfo(float).tiny or np.any(
            eigenvalues <= np.finfo(float).tiny
        ):
            return None, eigenvectors
        return np.sqrt(4.0 * eigenvalues / sections.areas[index]), eigenvectors

    @staticmethod
    def _equivalent_ellipse_torsion_constant(
        sections: _SectionGeometry,
    ) -> np.ndarray:
        """Return the Saint-Venant torsion constant of each equivalent ellipse."""
        constants = np.zeros(len(sections.profiles), dtype=float)
        for index in range(len(constants)):
            semi_axes, _ = BladeStressCalculator._equivalent_ellipse(sections, index)
            if semi_axes is None:
                continue
            a, b = semi_axes
            constants[index] = np.pi * a**3 * b**3 / (a**2 + b**2)
        return constants

    @staticmethod
    def _polygon_properties(
        x: np.ndarray,
        z: np.ndarray,
    ) -> tuple[float, float, float, float, float, float]:
        """Return area, centroid, and centroidal second moments."""
        x = np.asarray(x, dtype=float)
        z = np.asarray(z, dtype=float)
        x_next = np.roll(x, -1)
        z_next = np.roll(z, -1)
        cross = x * z_next - x_next * z
        signed_area = 0.5 * np.sum(cross)
        if abs(signed_area) <= np.finfo(float).tiny:
            raise ValueError("Airfoil polygon has zero area.")
        orientation = np.sign(signed_area)
        cross *= orientation
        area = abs(signed_area)
        centroid_x = np.sum((x + x_next) * cross) / (6.0 * area)
        centroid_z = np.sum((z + z_next) * cross) / (6.0 * area)

        x_centered = x - centroid_x
        z_centered = z - centroid_z
        x_next = np.roll(x_centered, -1)
        z_next = np.roll(z_centered, -1)
        cross = (x_centered * z_next - x_next * z_centered) * orientation
        i_xx = np.sum((z_centered**2 + z_centered * z_next + z_next**2) * cross) / 12.0
        i_zz = np.sum((x_centered**2 + x_centered * x_next + x_next**2) * cross) / 12.0
        i_xz = (
            np.sum(
                (
                    2.0 * x_centered * z_centered
                    + x_centered * z_next
                    + x_next * z_centered
                    + 2.0 * x_next * z_next
                )
                * cross
            )
            / 24.0
        )
        return area, centroid_x, centroid_z, i_xx, i_zz, i_xz

    def compute_propeller_mass(self, material_density: float) -> float:
        """Return total propeller mass in kg for a material density in kg/m^3."""
        segment_width = np.diff(np.asarray(self.geometry["r"]))
        segment_area = 0.5 * (
            np.asarray(self.geometry["cross_section"][:-1])
            + np.asarray(self.geometry["cross_section"][1:])
        )
        blade_volume = np.sum(segment_area * segment_width)
        return float(blade_volume * material_density * self.geometry["n_blades"])
