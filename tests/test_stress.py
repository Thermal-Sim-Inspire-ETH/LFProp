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

        np.testing.assert_allclose(stress, (9.75, 3.75, 0.0), rtol=1.0e-12)

    def test_bending_stress_uses_centroid_relative_coordinates(self) -> None:
        geometry = _square_geometry(np.asarray((1.0,)))
        calculator = BladeStressCalculator(SimpleNamespace(geometry=geometry))
        sections = calculator._section_geometry()

        stress = calculator._bending_normal_stress(
            sections,
            np.asarray(((0.0, 0.0, 1.0),)),
        )[0]

        np.testing.assert_allclose(stress[[0, 1]], (6.0, -6.0), atol=1.0e-12)
        np.testing.assert_allclose(stress[[2, 3]], (-6.0, 6.0), atol=1.0e-12)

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
        np.testing.assert_allclose(moment[1], (0.0, 1.0, 0.0))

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
