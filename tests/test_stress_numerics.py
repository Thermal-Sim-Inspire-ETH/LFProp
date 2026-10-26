"""Check the banded elastic solve against independent pivoted sparse LU."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy import sparse
from scipy.linalg import LinAlgError
from scipy.sparse.linalg import splu

from LFProp.Analyze.enriched import EnrichedBladeModel, _BandedFactor
from LFProp.Analyze.stress import BladeStressCalculator


class StressNumericsTests(unittest.TestCase):
    def model(self):
        angle = np.linspace(0, 2 * np.pi, 60, endpoint=False)
        profiles = []
        for r, twist in [(0.02, 0.4), (0.07, 0.2), (0.12, 0.1)]:
            section = np.array([0.02 * np.cos(angle), 0.003 * np.sin(angle)])
            rotation = np.array(
                [[np.cos(twist), -np.sin(twist)], [np.sin(twist), np.cos(twist)]]
            )
            xz = (1 - 2 * r) * (rotation @ section)
            profiles.append(np.c_[xz[0] + 0.01 * r, np.full(len(angle), r), xz[1]])
        return EnrichedBladeModel(
            profiles,
            np.rad2deg([0.4, 0.2, 0.1]),
            [0, 0.5, 1],
            21.37e9,
            0.35,
            order=4,
            span_subdivisions=2,
        )

    def test_banded_solution_matches_sparse_lu_for_mixed_loads(self):
        model = self.model()
        self.assertIsInstance(model.factor, _BandedFactor)
        pressure = np.random.default_rng(42).normal(0, 1000, (4, 3, 2, 3))
        pressure[0] = 0
        rpms = [7000, 0, 3500, 9000]
        banded = model.solve_batch(
            [1700, 1700, 1200, 2000], rpms, pressure, batch_size=3
        )
        diagonal = sparse.diags(model.scaling)
        model.factor = splu((diagonal @ model.k @ diagonal).tocsc())
        pivoted = model.solve_batch(
            [1700, 1700, 1200, 2000], rpms, pressure, batch_size=3
        )
        for a, b in zip(banded, pivoted, strict=True):
            for field in (
                "stress_tensor",
                "von_mises_stress",
                "displacement",
                "section_force",
                "section_moment",
                "generalized_displacement",
            ):
                expected = getattr(b, field)
                np.testing.assert_allclose(
                    getattr(a, field),
                    expected,
                    rtol=0,
                    atol=np.max(np.abs(expected)) * 1e-8,
                )
            self.assertLess(a.metrics["relative_residual"], 1e-5)

    def test_lu_fallback_if_cholesky_cannot_factor(self):
        with patch(
            "LFProp.Analyze.enriched._BandedFactor",
            side_effect=LinAlgError("not positive definite"),
        ):
            model = self.model()
        self.assertTrue(hasattr(model.factor, "perm_r"))
        result = model.solve(1700, 7000, np.zeros((3, 2, 3)))
        self.assertTrue(np.isfinite(result.stress_tensor).all())
        self.assertLess(result.metrics["relative_residual"], 1e-5)

    def test_public_batch_reuses_preparation_and_matches_scalar(self):
        theta = np.linspace(0, 2 * np.pi, 60, endpoint=False)
        airfoil = np.c_[np.cos(theta), 0.15 * np.sin(theta)]
        geometry = dict(
            r=np.array([0.02, 0.07, 0.12]),
            chord=np.full(3, 0.02),
            twist=np.array([25.0, 15.0, 5.0]),
            sweep=np.zeros(3),
            rake=np.zeros(3),
            airfoils=[airfoil] * 3,
        )
        calc = BladeStressCalculator(SimpleNamespace(geometry=geometry))
        source = SimpleNamespace(
            collective_deg=0.0,
            operating_points=[(3500.0, 0.0), (7000.0, 5.0)],
            resolve_operating_point=lambda rpm, v: (rpm, v),
        )
        options = dict(pressure_x=[0, 0.5, 1], order=2, span_subdivisions=1)
        pressure = np.random.default_rng(7).normal(0, 1000, (2, 3, 2, 3))
        batch = calc.compute_enriched_stress_batch(
            1700,
            source,
            21.37e9,
            0.35,
            pressure=pressure,
            **options,
        )
        for i, (rpm, speed) in enumerate(source.operating_points):
            scalar = calc.compute_enriched_stress(
                1700,
                source,
                21.37e9,
                0.35,
                rpm=rpm,
                v_inf=speed,
                pressure=pressure[i],
                **options,
            )
            self.assertTrue(scalar.metrics["preparation_reused"])
            np.testing.assert_allclose(
                scalar.stress_tensor,
                batch[i].stress_tensor,
                rtol=1e-8,
                atol=1e-3,
            )


if __name__ == "__main__":
    unittest.main()
