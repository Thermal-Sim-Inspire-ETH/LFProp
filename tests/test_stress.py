from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from LFProp.Analyze.stress import BladeStressCalculator, _SectionGeometry


def _square_geometry(chords: np.ndarray) -> dict:
    unit_square = np.asarray(
        ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (0.0, 0.0))
    )
    count = len(chords)
    return {
        "r": np.arange(1.0, count + 1.0),
        "chord": np.asarray(chords, dtype=float),
        "twist": np.zeros(count),
        "sweep": np.zeros(count),
        "rake": np.zeros(count),
        "airfoils": [unit_square.copy() for _ in range(count)],
        "cross_section": np.asarray(chords, dtype=float) ** 2,
        "n_blades": 1,
    }


class StressCalculatorTests(unittest.TestCase):
    def test_centrifugal_force_is_divided_by_the_carrying_section_area(self) -> None:
        geometry = _square_geometry(np.asarray((1.0, np.sqrt(2.0), 2.0)))
        calculator = BladeStressCalculator(SimpleNamespace(geometry=geometry))

        stress = calculator.compute_centrifugal_stress(
            material_density=1.0,
            angular_velocity=1.0,
        )

        # Independently integrate c(y)^2*y using exact polynomial antiderivatives.
        from numpy.polynomial import Polynomial

        r = geometry["r"]
        chords = geometry["chord"]
        segment_force = []
        for i in range(len(r) - 1):
            slope = (chords[i + 1] - chords[i]) / (r[i + 1] - r[i])
            chord = Polynomial([chords[i] - slope * r[i], slope])
            primitive = (chord**2 * Polynomial([0, 1])).integ()
            segment_force.append(primitive(r[i + 1]) - primitive(r[i]))
        expected = np.r_[np.cumsum(segment_force[::-1])[::-1], 0] / chords**2
        np.testing.assert_allclose(stress, expected, rtol=1e-12)

    def test_bending_stress_uses_centroid_relative_coordinates(self) -> None:
        geometry = _square_geometry(np.asarray((1.0,)))
        calculator = BladeStressCalculator(SimpleNamespace(geometry=geometry))
        sections = calculator._section_geometry()

        stress = calculator._bending_normal_stress(
            sections,
            np.asarray(((0.0, 0.0, 1.0),)),
        )[0]

        np.testing.assert_allclose(stress[[0, 1]], (-6.0, 6.0), atol=1.0e-12)
        np.testing.assert_allclose(stress[[2, 3]], (6.0, -6.0), atol=1.0e-12)

    def test_resultants_include_three_dimensional_offsets_and_pitching(self) -> None:
        profiles = (
            np.zeros((2, 3)),
            np.zeros((2, 3)),
        )
        sections = _SectionGeometry(
            profiles=profiles,
            centroids=np.asarray(((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))),
            quarter_chords=np.asarray(((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))),
            areas=np.ones(2),
            i_xx=np.ones(2),
            i_zz=np.ones(2),
            i_xz=np.zeros(2),
        )

        force, moment = BladeStressCalculator._accumulate_resultants(
            sections,
            centrifugal_positions=np.asarray(((1.0, 1.0, 1.0),)),
            centrifugal_forces=np.asarray(((0.0, 1.0, 0.0),)),
            aerodynamic_forces=np.zeros((2, 3)),
            pitching_moments=np.asarray(((0.0, 0.0, 0.0), (0.0, 2.0, 0.0))),
        )

        np.testing.assert_allclose(force[0], (0.0, 1.0, 0.0))
        np.testing.assert_allclose(moment[0], (-1.0, 2.0, 1.0))
        np.testing.assert_allclose(moment[1], (0.0, 0.0, 0.0))

    def test_intrinsic_centrifugal_couple_matches_rotated_rectangle(self):
        # Uniform rotated 4-by-2 rectangle, centered on the radial axis.
        # Ixz = (Iz_local-Ix_local)*sin(theta)*cos(theta).
        angle = np.pi / 6
        rotation = np.array(
            [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        )
        polygon = np.array([[-2, -1], [2, -1], [2, 1], [-2, 1]]) @ rotation.T
        g = _square_geometry(np.ones(3))
        g["r"] = np.array([0.0, 0.3, 1.0])
        g["airfoils"] = [polygon] * 3
        calc = BladeStressCalculator(SimpleNamespace(geometry=g))
        sections = calc._section_geometry()
        pos, force, couple = calc._centrifugal_segment_resultants(sections, 2.0, 3.0)
        F, M = calc._accumulate_resultants(
            sections,
            pos,
            force,
            np.zeros((3, 3)),
            np.zeros((3, 3)),
            centrifugal_moments=couple,
        )
        ixz = (8 * 4 / 3 - 8 / 3) * np.sin(angle) * np.cos(angle)
        np.testing.assert_allclose(M[:, 1], 2 * 9 * ixz * (1 - g["r"]), atol=1e-12)
        np.testing.assert_allclose(
            F[:, 1], 2 * 9 * 8 * (1 - g["r"] ** 2) / 2, atol=1e-12
        )
        np.testing.assert_allclose(M[:, [0, 2]], 0.0, atol=1e-12)

    def test_nonuniform_strips_recover_uniform_load_and_free_tip(self):
        g = _square_geometry(np.ones(4))
        g["r"] = np.array([0.0, 0.2, 0.7, 1.0])
        calc = BladeStressCalculator(SimpleNamespace(geometry=g))
        sections = calc._section_geometry()
        r = g["r"]
        widths = np.diff(np.r_[0, (r[:-1] + r[1:]) / 2, 1])
        force = np.c_[np.zeros(4), np.zeros(4), widths]
        F, M = calc._accumulate_resultants(
            sections,
            np.empty((0, 3)),
            np.empty((0, 3)),
            force,
            np.zeros((4, 3)),
        )
        np.testing.assert_allclose(F[:, 2], 1 - r, atol=1e-14)
        np.testing.assert_allclose(M[:, 0], (1 - r) ** 2 / 2, atol=1e-14)
        np.testing.assert_allclose(F[-1], 0.0, atol=1e-14)
        np.testing.assert_allclose(M[-1], 0.0, atol=1e-14)

    def test_bending_field_reproduces_moments_by_triangle_quadrature(self):
        poly = np.array([[0.0, 0.0], [2.0, 0.15], [1.65, 1.0], [0.2, 0.7]])
        g = _square_geometry(np.ones(2))
        g["airfoils"] = [poly] * 2
        calc = BladeStressCalculator(SimpleNamespace(geometry=g))
        sec = calc._section_geometry()
        moment = np.array([[1.3, 0.0, -0.7]] * 2)
        normal = calc._bending_normal_stress(sec, moment)[0]
        local = poly - sec.centroids[0, [0, 2]]
        coefficient = np.linalg.lstsq(np.c_[np.ones(4), local], normal, rcond=None)[0]
        force = mx = mz = 0.0
        # Signed origin-triangle integration, degree-two exact.
        for a, b in zip(poly, np.roll(poly, -1, axis=0)):
            weight = np.linalg.det(np.stack([a, b])) / 6
            for bary in [
                (2 / 3, 1 / 6, 1 / 6),
                (1 / 6, 2 / 3, 1 / 6),
                (1 / 6, 1 / 6, 2 / 3),
            ]:
                q = bary[1] * a + bary[2] * b - sec.centroids[0, [0, 2]]
                sig = coefficient[0] + q @ coefficient[1:]
                force += weight * sig
                mx -= weight * q[1] * sig
                mz += weight * q[0] * sig
        np.testing.assert_allclose([force, mx, mz], [0, 1.3, -0.7], atol=1e-12)

    def test_static_deformation_integrates_bending_axial_and_twist(self) -> None:
        geometry = _square_geometry(np.ones(3))
        geometry["hub_radius"] = 1.0
        calculator = BladeStressCalculator(SimpleNamespace(geometry=geometry))
        sections = calculator._section_geometry()
        stress_result = SimpleNamespace(
            internal_force=np.asarray(((0.0, 1.0, 0.0),) * 3),
            internal_moment=np.asarray(((1.0, 1.0, 0.0),) * 3),
        )

        deformation = calculator.compute_static_deformation(
            material_density=1.0,
            bemt=SimpleNamespace(),
            youngs_modulus=1.0,
            shear_modulus=1.0,
            stress_result=stress_result,
        )

        expected_curvature = 1.0 / sections.i_xx[0]
        expected_twist_rate = (
            1.0 / calculator._equivalent_ellipse_torsion_constant(sections)[0]
        )
        np.testing.assert_allclose(deformation.displacement[-1, 1], 2.0)
        np.testing.assert_allclose(
            deformation.displacement[-1, 2],
            0.5 * expected_curvature * 2.0**2,
        )
        np.testing.assert_allclose(
            deformation.rotation[-1, 0], 2.0 * expected_curvature
        )
        np.testing.assert_allclose(
            deformation.rotation[-1, 1], 2.0 * expected_twist_rate
        )


if __name__ == "__main__":
    unittest.main()
