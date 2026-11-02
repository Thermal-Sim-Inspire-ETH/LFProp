"""Input failures must be caught before launching the optional solid solver."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from LFProp.Analyze import SolidBladeStressResult, solve_solid_stress
from LFProp.Analyze.stress import BladeStressCalculator


class SolidStressInputTests(unittest.TestCase):
    def setUp(self):
        self.calculator = BladeStressCalculator(SimpleNamespace(geometry={}))
        self.bemt = SimpleNamespace(collective_deg=0.0)

    def test_unphysical_material_never_launches_solver(self):
        with patch("LFProp.Analyze.solid.subprocess.run") as run:
            for density, modulus, poisson in [
                (0, 1, 0.3),
                (1, 0, 0.3),
                (1, 1, 0.5),
                (1, 1, -1),
                (1, np.nan, 0.3),
            ]:
                with self.subTest(density=density, modulus=modulus, poisson=poisson):
                    with self.assertRaises(ValueError):
                        solve_solid_stress(
                            self.calculator,
                            density,
                            self.bemt,
                            modulus,
                            poisson,
                            "/unused",
                        )
            run.assert_not_called()

    def test_collective_pitch_is_not_silently_applied_to_unrotated_geometry(self):
        self.bemt.collective_deg = 5.0
        with patch("LFProp.Analyze.solid.subprocess.run") as run:
            with self.assertRaisesRegex(ValueError, "collective"):
                self.calculator.compute_solid_stress(
                    1700, self.bemt, 21e9, 0.35, "/unused"
                )
            run.assert_not_called()

    def test_public_result_import_has_no_solver_dependency(self):
        self.assertEqual(SolidBladeStressResult.__name__, "SolidBladeStressResult")


if __name__ == "__main__":
    unittest.main()
