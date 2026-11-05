"""Independent mechanics checks for the coupled polynomial-section model."""

import unittest
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_info

from LFProp.Analyze import BladeStressCalculator, EnrichedBladeModel
from LFProp.Analyze.enriched import _coordinate_powers, _moments


def ellipse_profiles(a=1.0, b=0.4, angle=0.0, stations=3):
    t = np.linspace(0, 2 * np.pi, 161)[:-1]
    local = np.c_[a * np.cos(t), b * np.sin(t)]
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )
    xz = local @ rotation.T
    return np.stack(
        [
            np.c_[xz[:, 0], np.full(len(t), y), xz[:, 1]]
            for y in np.linspace(0, 2, stations)
        ]
    )


class EnrichedStressTests(unittest.TestCase):
    def test_shared_powers_match_integer_exponentiation(self):
        values = np.array([-1.2, -1.0, -0.1, 0.0, 0.1, 1.0, 1.2])
        np.testing.assert_allclose(
            _coordinate_powers(values, 18),
            values[:, None] ** np.arange(19),
            rtol=2e-15,
            atol=0,
        )

    def model(self, **options):
        profiles = ellipse_profiles()
        return EnrichedBladeModel(
            profiles,
            np.zeros(3),
            [0, 1],
            1e9,
            0.3,
            order=2,
            span_subdivisions=1,
            **options,
        )

    def test_polygon_moments_match_rectangle_in_both_orientations(self):
        poly = np.array([[-2.0, -3.0], [2.0, -3.0], [2.0, 3.0], [-2.0, 3.0]])
        for vertices in (poly, poly[::-1]):
            m = _moments(vertices, 8)
            for i in range(9):
                for j in range(9 - i):
                    exact = (
                        0.0
                        if i % 2 or j % 2
                        else 4 * 2 ** (i + 1) * 3 ** (j + 1) / ((i + 1) * (j + 1))
                    )
                    self.assertAlmostEqual(
                        m[i, j], exact, delta=max(abs(exact), 1) * 1e-12
                    )

    def test_actual_profile_torsion_reproduces_rotated_ellipse(self):
        for angle in (0.0, 0.47):
            profiles = ellipse_profiles(angle=angle)
            model = EnrichedBladeModel(
                profiles, np.zeros(3), [0, 1], 1e9, 0.3, order=2, span_subdivisions=1
            )
            exact = np.pi * 1.0**3 * 0.4**3 / (1.0**2 + 0.4**2)
            np.testing.assert_allclose(
                model.section_torsion_constant, exact, rtol=0.001
            )
            self.assertLess(max(model.rigid_energy_errors), 1e-12)

    def test_rigid_modes_reproduce_rotations_at_section_points(self):
        profiles = ellipse_profiles(angle=0.37)
        profiles[:, :, 0] += np.array([0.2, 0.3, 0.5])[:, None]
        profiles[:, :, 2] += np.array([-0.1, 0.1, 0.2])[:, None]
        model = EnrichedBladeModel(
            profiles,
            [10, 20, 30],
            [0, 1],
            1e9,
            0.3,
            order=2,
            span_subdivisions=1,
            recovery_device="cpu",
        )
        ix = np.flatnonzero(np.all(model.powers == [1, 0], axis=1))[0]
        iz = np.flatnonzero(np.all(model.powers == [0, 1], axis=1))[0]
        for seg in range(len(model.r) - 1):
            modes = model._rigid_modes(seg).reshape(3, model.m, 3, 6)
            for node, t in enumerate((0.0, 0.5, 1.0)):
                center = (1 - t) * model.centers[seg] + t * model.centers[seg + 1]
                frame = (1 - t) * model.frames[seg] + t * model.frames[seg + 1]
                radius = (1 - t) * model.r[seg] + t * model.r[seg + 1]
                local = np.array([0.3, -0.4])
                xz = center + frame @ local
                point = np.array([xz[0], radius, xz[1]])
                for axis in range(3):
                    displacement = (
                        modes[node, 0, :, axis + 3]
                        + local[0] * modes[node, ix, :, axis + 3]
                        + local[1] * modes[node, iz, :, axis + 3]
                    )
                    np.testing.assert_allclose(
                        displacement, np.cross(np.eye(3)[axis], point), atol=1e-14
                    )

    def test_body_load_has_correct_rotating_rod_force_and_moment(self):
        model = self.model()
        rho = 2.0
        omega = 3.0
        rpm = omega * 60 / (2 * np.pi)
        result = model.solve(rho, rpm, np.zeros((3, 2, 2)))
        area = 160 * 1.0 * 0.4 * np.sin(2 * np.pi / 160) / 2
        y = result.section_radius
        np.testing.assert_allclose(
            result.applied_section_force[:, 1],
            rho * omega**2 * area * (4 - y * y) / 2,
            rtol=1e-11,
        )
        np.testing.assert_allclose(
            result.applied_section_force[:, [0, 2]], 0, atol=1e-12
        )
        np.testing.assert_allclose(result.applied_section_moment, 0, atol=1e-11)

    def test_manufactured_uniform_strain_recovers_full_tensor(self):
        model = self.model()
        epsilon = 1e-4
        target = np.zeros((model.nrad, model.m, 3))
        target[:, 0, 1] = epsilon * np.linspace(0, 2, model.nrad)
        target = target.ravel()
        # Manufactured generalized forces for u_y=epsilon*y, with fixed root.
        model.body_load[:] = 0
        model.body_load[model.fixed :] = model.k @ target[model.fixed :]
        result = model.solve(1, 60 / (2 * np.pi), np.zeros((3, 2, 2)))
        exact = np.diag(
            [
                model.lam * epsilon,
                (model.lam + 2 * model.mu) * epsilon,
                model.lam * epsilon,
            ]
        )
        np.testing.assert_allclose(
            result.stress_tensor,
            np.broadcast_to(exact, result.stress_tensor.shape),
            rtol=1e-8,
            atol=1e-3,
        )
        np.testing.assert_allclose(
            result.von_mises_stress, 2 * model.mu * epsilon, rtol=1e-8, atol=1e-3
        )

    def test_linearity_and_blas_threads_are_restored(self):
        before = {
            a["filepath"]: a["num_threads"]
            for a in threadpool_info()
            if a["user_api"] == "blas"
        }
        model = self.model()
        pressure = np.zeros((3, 2, 2))
        pressure[:, 0] = 100
        a = model.solve(1700, 700, pressure)
        b = model.solve(1700, 700 * np.sqrt(2), 2 * pressure)
        np.testing.assert_allclose(
            b.stress_tensor, 2 * a.stress_tensor, rtol=1e-8, atol=0.01
        )
        after = {
            a["filepath"]: a["num_threads"]
            for a in threadpool_info()
            if a["user_api"] == "blas"
        }
        self.assertEqual(before, after)

    def test_preparation_cache_invalidates_after_geometry_change(self):
        theta = np.linspace(0, 2 * np.pi, 80, endpoint=False)
        af = np.c_[np.cos(theta), 0.4 * np.sin(theta)]
        g = dict(
            r=np.array([0.0, 1.0]),
            chord=np.ones(2),
            twist=np.zeros(2),
            sweep=np.zeros(2),
            rake=np.zeros(2),
            airfoils=[af, af],
        )
        calc = BladeStressCalculator(SimpleNamespace(geometry=g))
        a = calc.prepare_enriched_stress(
            1e9, 0.3, pressure_x=[0, 1], order=2, span_subdivisions=1
        )
        self.assertIs(
            a,
            calc.prepare_enriched_stress(
                1e9, 0.3, pressure_x=[0, 1], order=2, span_subdivisions=1
            ),
        )
        g["chord"][1] = 1.01
        b = calc.prepare_enriched_stress(
            1e9, 0.3, pressure_x=[0, 1], order=2, span_subdivisions=1
        )
        self.assertIsNot(a, b)


if __name__ == "__main__":
    unittest.main()
