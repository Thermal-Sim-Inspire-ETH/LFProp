"""Batch invariants: one geometry, independent cases, no repeated preparation."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from LFProp.Analyze import BladeStressCalculator, EnrichedBladeModel
from LFProp.Analyze._structural_pressure import operating_cases, surface_pressure_batch
from LFProp.Optimize.common.problem import ProblemOutputs


def calculator():
    profile = np.array([[1.0, 0.0], [0.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    r = np.array([0.0, 0.2, 0.7, 1.0])
    geometry = dict(
        r=r,
        chord=np.ones(4),
        twist=np.zeros(4),
        sweep=np.zeros(4),
        rake=np.zeros(4),
        airfoils=[profile] * 4,
    )
    propeller = SimpleNamespace(
        geometry=geometry,
        n_blades=1,
        aerodynamic_section_mask=np.ones(4, dtype=bool),
        environment=SimpleNamespace(rho=1.225),
    )
    return BladeStressCalculator(propeller)


class StressBatchTests(unittest.TestCase):
    def test_beam_cases_obey_closed_form_loads_and_prepare_geometry_once(self):
        calc = calculator()
        r = calc.geometry["r"]
        width = np.diff(np.r_[0, (r[:-1] + r[1:]) / 2, 1])
        points = [(60 / (2 * np.pi), 0.0), (120 / (2 * np.pi), 1.0)]
        frames = {
            point: pd.DataFrame(
                dict(section_thrust=q * width, section_torque=np.zeros(4))
            )
            for point, q in zip(points, [1.0, 2.0])
        }
        source = SimpleNamespace(
            propeller=calc.propeller,
            operating_points=points,
            resolve_operating_point=lambda rpm, v: (rpm, v),
            solution_for=Mock(side_effect=lambda rpm, v: frames[rpm, v]),
        )
        with (
            patch.object(
                calc, "_section_geometry", wraps=calc._section_geometry
            ) as geom,
            patch.object(
                calc,
                "_centrifugal_segment_resultants",
                wraps=calc._centrifugal_segment_resultants,
            ) as cf,
        ):
            result = calc.compute_full_stress_batch(1.0, source)
        self.assertEqual(geom.call_count, 1)
        self.assertEqual(cf.call_count, 1)
        for a, q, omega in zip(result, [1.0, 2.0], [1.0, 2.0]):
            expected_force = np.c_[
                omega**2 * 0.5 * (1 - r), omega**2 * (1 - r * r) / 2, q * (1 - r)
            ]
            expected_moment = np.c_[
                q * (1 - r) ** 2 / 2, q * 0.25 * (1 - r), -(omega**2) * (1 - r) ** 2 / 4
            ]
            np.testing.assert_allclose(a.internal_force, expected_force, atol=1e-12)
            np.testing.assert_allclose(a.internal_moment, expected_moment, atol=1e-12)
        # Duplicate requests preserve order but do not re-read the same state.
        source.solution_for.reset_mock()
        calc.compute_full_stress_batch(
            1.0, source, operating_points=[points[1], points[0], points[1]]
        )
        self.assertEqual(source.solution_for.call_count, 2)

    def test_enriched_batch_uses_matrix_rhs_and_preserves_case_order(self):
        theta = np.linspace(0, 2 * np.pi, 80, endpoint=False)
        profiles = np.stack(
            [
                np.c_[np.cos(theta), np.full(len(theta), r), 0.4 * np.sin(theta)]
                for r in [0.0, 1.0]
            ]
        )
        model = EnrichedBladeModel(
            profiles, [0, 0], [0, 1], 1e9, 0.3, order=2, span_subdivisions=1
        )
        original = model.factor
        model.factor = SimpleNamespace(solve=Mock(wraps=original.solve))
        pressure = np.zeros((5, 2, 2, 2))
        result = model.solve_batch(
            2.0, np.array([1, 2, 3, 4, 5]) * 60 / (2 * np.pi), pressure, batch_size=2
        )
        self.assertEqual(model.factor.solve.call_count, 3)
        for call, width in zip(model.factor.solve.call_args_list, [2, 2, 1]):
            self.assertEqual(call.args[0].shape, (model.ndof - model.fixed, width))
        for i, a in enumerate(result):
            np.testing.assert_allclose(
                a.stress_tensor,
                result[0].stress_tensor * (i + 1) ** 2,
                rtol=1e-7,
                atol=1e-6,
            )
            self.assertEqual(a.metrics["batch_linear_solves"], 3)

    def test_batch_pressure_queries_each_section_once_and_deduplicates_cases(self):
        calc = calculator()
        calc.propeller.aerodynamic_section_mask[:] = [False, True, True, False]
        points = [(7000.0, 0.0), (7000.0, 5.0), (7000.0, 10.0), (7000.0, 0.0)]
        states = {
            v: pd.DataFrame(
                dict(
                    angle_of_attack_deg=np.full(4, 1 + v),
                    reynolds_number=np.full(4, 1e5),
                    mach_number=np.full(4, 0.1),
                    relative_velocity=np.full(4, 20 + v),
                )
            )
            for _, v in points
        }
        source = SimpleNamespace(
            propeller=calc.propeller,
            operating_points=points,
            collective_deg=0.0,
            resolve_operating_point=lambda rpm, v: (rpm, v),
            solution_for=Mock(side_effect=lambda rpm, v: states[v]),
        )

        def query(**kwargs):
            alpha = np.asarray(kwargs["alpha"]).reshape(-1)
            result = {"analysis_confidence": np.ones(len(alpha))}
            for name in ["upper", "lower"]:
                for j in range(32):
                    result[f"{name}_bl_ue/vinf_{j}"] = 1 + alpha / 100 + j / 1000
            return result

        nf = Mock(side_effect=query)
        with patch(
            "aerosandbox.Airfoil",
            return_value=SimpleNamespace(get_aero_from_neuralfoil=nf),
        ):
            pressure, x, _ = surface_pressure_batch(calc, operating_cases(calc, source))
        self.assertEqual(nf.call_count, 2)
        self.assertEqual(source.solution_for.call_count, 3)
        np.testing.assert_array_equal(pressure[0], pressure[3])
        self.assertFalse(np.allclose(pressure[0], pressure[1]))
        self.assertEqual(pressure.shape, (4, 4, 2, len(x)))
        self.assertTrue(np.all(pressure[:, [0, 3]] == 0))

    def test_public_enriched_batch_prepares_once_for_all_cases_and_reuses(self):
        calc = calculator()
        points = [(7000.0, 0.0), (7000.0, 5.0)]
        source = SimpleNamespace(
            propeller=calc.propeller,
            operating_points=points,
            collective_deg=0.0,
            resolve_operating_point=lambda rpm, speed: (rpm, speed),
        )
        pressures = np.zeros((2, 4, 2, 2))
        pressures[1, :, 0, :] = 10.0
        original = EnrichedBladeModel._assemble
        with patch.object(
            EnrichedBladeModel, "_assemble", autospec=True, side_effect=original
        ) as assemble:
            first = calc.compute_enriched_stress_batch(
                1.0,
                source,
                1e9,
                0.3,
                pressure=pressures,
                pressure_x=[0, 1],
                order=2,
                span_subdivisions=1,
            )
            second = calc.compute_enriched_stress_batch(
                1.0,
                source,
                1e9,
                0.3,
                pressure=pressures,
                pressure_x=[0, 1],
                order=2,
                span_subdivisions=1,
            )
        self.assertEqual(assemble.call_count, 1)
        self.assertFalse(first[0].metrics["preparation_reused"])
        self.assertTrue(second[0].metrics["preparation_reused"])
        self.assertEqual([a.metrics["v_inf"] for a in first], [0.0, 5.0])
        for a, b in zip(first, second):
            np.testing.assert_allclose(a.stress_tensor, b.stress_tensor)

    def test_optimizer_reuses_one_lazy_stress_batch_and_releases_it(self):
        problem = object.__new__(ProblemOutputs)
        problem.material_density = 1700.0
        problem.stress_model = "enriched"
        problem.youngs_modulus = 21.37e9
        problem.poisson_ratio = 0.35
        propeller = object()
        sources = [object(), object(), object()]
        expected = [object(), object(), object()]
        with patch("LFProp.Optimize.common.problem.BladeStressCalculator") as factory:
            factory.return_value.compute_enriched_stress_batch.return_value = expected
            problem._register_stress_conditions(propeller, sources)
            factory.assert_not_called()
            for i in [2, 0, 1, 2]:
                self.assertIs(
                    problem._stress_result_for(propeller, sources[i]), expected[i]
                )
            factory.assert_called_once_with(propeller)
            factory.return_value.compute_enriched_stress_batch.assert_called_once_with(
                1700.0, tuple(sources), 21.37e9, 0.35, recover_displacement=False
            )
            factory.return_value.compute_full_stress.assert_not_called()
            problem._clear_stress_conditions(propeller)
            self.assertEqual(problem._condition_stress_batches, {})


def test_preview_keeps_larger_trace_at_shared_knots():
    propeller = SimpleNamespace(
        geometry={"r": [0.0, 1.0], "airfoils": np.zeros((2, 3, 2))}
    )
    points = np.zeros((4, 3, 3))
    points[:, :, 1] = np.array([0.0, 0.5, 1.0, 1.0])[:, None]
    result = SimpleNamespace(
        points=points.reshape(-1, 3),
        von_mises_stress=np.array(
            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [9.0, 1.0, 8.0], [2.0, 10.0, 7.0]]
        ).ravel(),
    )
    np.testing.assert_array_equal(
        ProblemOutputs._stress_preview(propeller, result),
        [[1.0, 2.0, 3.0], [9.0, 10.0, 8.0]],
    )
    assert result.von_mises_stress.max() == 10.0


def test_thrust_failure_never_prepares_stress_in_serial_or_population():
    import torch

    for count in (1, 2):
        problem = object.__new__(ProblemOutputs)
        problem.bemt_workers = 1
        problem.acoustic_batch_size = 2
        problem.device = "cpu"
        problem.environment = object()
        problem.simulation = SimpleNamespace(
            revolutions=1, timesteps_per_revolution=10, device="cpu"
        )
        problem.objectives_are_relative = False
        problem.advance_ratios = np.array([0.0, 0.6])
        problem.min_thrust = np.array([1.0, 1.0])
        problem.decode_design_variables = Mock(
            return_value=(
                np.zeros((count, 1)),
                np.full(count, 7000.0),
                np.full(count, 0.127),
            )
        )
        problem._hub_radius_for_tip = Mock(return_value=0.01)
        problem._generate_blade_dict = Mock(return_value={"tip_radius": 0.127})
        problem._select_rpm_for_thrust = Mock(
            return_value=(
                15000.0,
                [
                    SimpleNamespace(operating_points=[(15000.0, 0.0)]),
                    SimpleNamespace(operating_points=[(15000.0, 38.1)]),
                ],
                [SimpleNamespace(thrust=2.0), SimpleNamespace(thrust=0.5)],
            )
        )
        problem._register_stress_conditions = Mock()
        problem._evaluate_operating_point = Mock()
        problem._evaluate_acoustic_batch = Mock()
        problem._notify_candidate = Mock()
        with patch("LFProp.Optimize.common.problem.Propeller"):
            output = problem(torch.zeros((count, 1)))
        problem._select_rpm_for_thrust.assert_called()
        problem._register_stress_conditions.assert_not_called()
        problem._evaluate_operating_point.assert_not_called()
        problem._evaluate_acoustic_batch.assert_not_called()
        assert output.shape == (count, 4)
        assert torch.all(output[:, 2] > 0)


if __name__ == "__main__":
    unittest.main()


def test_population_rejection_counter_includes_all_failure_stages(capsys):
    import torch

    problem = object.__new__(ProblemOutputs)
    problem.device = "cpu"
    problem.bemt_workers = 1
    problem.acoustic_batch_size = 10
    problem.environment = object()
    problem.simulation = SimpleNamespace(
        revolutions=1, timesteps_per_revolution=10, device="cpu"
    )
    problem.advance_ratios = np.array([0.0])
    problem.min_thrust = np.array([1.0])
    problem.decode_design_variables = Mock(
        return_value=(np.zeros((6, 1)), np.full(6, 7000.0), np.full(6, 0.127))
    )
    problem._hub_radius_for_tip = Mock(return_value=0.01)
    problem._generate_blade_dict = Mock(
        side_effect=[ValueError("geometry"), *[{"tip_radius": 0.127} for _ in range(5)]]
    )
    success = (
        7000.0,
        [SimpleNamespace(operating_points=[(7000.0, 0.0)])],
        [SimpleNamespace(thrust=1.1)],
    )
    problem._select_rpm_for_thrust = Mock(
        side_effect=[ValueError("BEMT"), success, success, success, success]
    )
    problem._register_stress_conditions = Mock()
    problem._clear_stress_conditions = Mock()
    problem._report_population_candidate = Mock()

    def acoustics(candidates, **kwargs):
        candidates[0].error = "acoustics"

    def finalize(candidate):
        # Stress only, both constraints, and a feasible blade.
        candidate.output = next(outputs)

    outputs = iter(
        [[1.0, -1.0, -0.1, 0.2], [1.0, -1.0, 0.1, 0.2], [1.0, -1.0, -0.1, 0.0]]
    )
    problem._evaluate_acoustic_batch = Mock(side_effect=acoustics)
    problem._finalize_population_candidate = Mock(side_effect=finalize)
    with patch("LFProp.Optimize.common.problem.Propeller"):
        problem._evaluate_population(
            torch.zeros((6, 1)), run_index=1, generation=1, evaluation_start=0
        )
    lines = capsys.readouterr().out.splitlines()
    assert "Evaluation generation 1" in lines[-1]
    assert "6/6 (100.0%) | rejected 5" in lines[-1]
    assert all("rejected" not in line for line in lines if line.startswith("BEMT"))
