from __future__ import annotations

import pickle
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from LFProp import Propeller
from LFProp.Analyze import BladeStressCalculator, Kinematics, Simulation
from LFProp.Analyze.acoustic_metrics import get_downward_hemisphere_acoustic_intensity
from LFProp.Optimize.common.launcher import PymooProblemAdapter, RuntimeCallback
from LFProp.Optimize.common.plotting import (
    LiveOptimizationPlotter,
    _highest_hypervolume_contributor,
)
from LFProp.Optimize.common.problem import CandidateEvaluation, ProblemOutputs


def _test_geometry() -> dict:
    profile = np.asarray(
        ((1.0, 0.0), (0.0, 0.1), (0.0, -0.1), (1.0, 0.0)),
        dtype=float,
    )
    return {
        "r": np.asarray((0.25, 0.50)),
        "chord": np.asarray((0.12, 0.08)),
        "twist": np.asarray((35.0, 20.0)),
        "sweep": np.asarray((0.018, -0.006)),
        "rake": np.asarray((0.009, -0.004)),
        "airfoils": (profile.copy(), profile.copy()),
        "n_blades": 2,
        "hub_radius": 0.20,
        "tip_radius": 0.55,
    }


class CoordinateConventionTests(unittest.TestCase):
    def test_kinematic_quarter_chord_matches_propgen_stress_geometry(self) -> None:
        simulation = Simulation(
            revolutions=1,
            timesteps_per_revolution=8,
            device="cpu",
        )
        propeller = Propeller(_test_geometry(), simulation=simulation)
        kinematics = Kinematics(propeller, rpm=1000.0)
        stress = BladeStressCalculator(propeller)

        kinematic_quarter_chords = (
            kinematics.section_position_blade_frame_at_chord_fraction(0.25)
            .cpu()
            .numpy()
        )
        stress_quarter_chords = np.stack(
            [stress._quarter_chord(index) for index in range(propeller.n_sections)]
        )

        # Stress/PropGen order is (tangential, radial, axial).  Kinematics uses
        # (axial, radial, direction-of-motion), whose last axis is the negative
        # of the PropGen tangential coordinate.
        expected_kinematic = np.column_stack(
            (
                stress_quarter_chords[:, 2],
                stress_quarter_chords[:, 1],
                -stress_quarter_chords[:, 0],
            )
        )
        np.testing.assert_allclose(
            kinematic_quarter_chords,
            expected_kinematic,
            rtol=1.0e-6,
            atol=1.0e-8,
        )


class OptimizationCallbackTests(unittest.TestCase):
    def test_live_plotter_batches_and_renders_hypervolume_contributor(self) -> None:
        def event(fom: float, intensity: float, index: int) -> CandidateEvaluation:
            return CandidateEvaluation(
                geometry={},
                rpm=7000.0,
                tip_radius=0.127,
                figure_of_merit=fom,
                acoustic_intensity=intensity,
                thrust=1.0,
                max_stress=1.0,
                von_mises_stress=None,
                feasible=True,
                violates_thrust=False,
                violates_stress=False,
                error=None,
                run_index=1,
                generation=2,
                evaluation_number=index,
                batch_index=index,
                batch_size=3,
                objectives_are_relative=True,
            )

        low_noise = event(0.5, 0.2, 1)
        candidates = [low_noise, event(0.8, 0.8, 2), event(0.4, 0.9, 3)]
        self.assertIs(
            _highest_hypervolume_contributor(candidates, np.asarray([0.0, 1.0])),
            low_noise,
        )

        # Identical objective pairs represent the same front point; they must
        # not cancel each other's contribution and select a worse alternative.
        duplicate = event(0.5, 0.2, 3)
        self.assertIs(
            _highest_hypervolume_contributor(
                [*candidates, duplicate], np.asarray([0.0, 1.0])
            ),
            low_noise,
        )
        self.assertIsNone(
            _highest_hypervolume_contributor(
                [event(0.5, 1.0, 1), event(-0.1, 0.2, 2)],
                np.asarray([0.0, 1.0]),
            )
        )
        # Check direct exclusive rectangles against independent Pymoo HV
        # differences, including a reference with a nonzero first coordinate.
        from pymoo.indicators.hv import HV

        rng = np.random.default_rng(17)
        for _ in range(20):
            points = [
                event(float(f), float(n), i)
                for i, (f, n) in enumerate(rng.random((20, 2)))
            ]
            reference = np.asarray([0.2, 0.9])
            objectives = np.asarray(
                [[-p.figure_of_merit, p.acoustic_intensity] for p in points]
            )
            nondominated = [
                i
                for i, point in enumerate(objectives)
                if not np.any(
                    np.all(objectives <= point, axis=1)
                    & np.any(objectives < point, axis=1)
                )
            ]
            points = [points[i] for i in nondominated]
            objectives = objectives[nondominated]
            indicator = HV(ref_point=reference)
            total = indicator(objectives)
            contributions = [
                total - indicator(np.delete(objectives, i, axis=0))
                for i in range(len(points))
            ]
            self.assertIs(
                _highest_hypervolume_contributor(points, reference),
                points[int(np.argmax(contributions))],
            )

        with tempfile.TemporaryDirectory() as directory:
            plotter = LiveOptimizationPlotter(
                output_path=Path(directory) / "progress.png",
                ref_point=[0.0, 1.0],
            )
            try:
                plotter.reset(run_index=1)
                with (
                    patch.object(plotter, "_refresh") as refresh,
                    patch.object(plotter, "_draw_objective_space") as draw_objectives,
                    patch.object(plotter, "_draw_propeller") as draw_propeller,
                    patch.object(plotter, "_draw_spanwise_distributions"),
                ):
                    plotter.update(candidates[0])
                    plotter.update(candidates[1])
                    refresh.assert_not_called()
                    draw_objectives.assert_not_called()

                    plotter.update(candidates[2])

                    refresh.assert_called_once_with()
                    draw_objectives.assert_called_once()
                    draw_propeller.assert_called_once_with(low_noise)
                    self.assertEqual(len(plotter.events), 3)

                    # New offspring can all be dominated by earlier designs.
                    draw_propeller.reset_mock()
                    for index in range(1, 4):
                        plotter.update(event(0.3, 0.95, index))
                    draw_propeller.assert_called_once_with(low_noise)
                    self.assertEqual(len(plotter.events), 6)
                    self.assertEqual(len(plotter._pareto_candidates), 2)

                    # A new run must not retain the previous run's geometry.
                    plotter.reset(run_index=2)
                    self.assertEqual(plotter._pareto_candidates, [])
            finally:
                plotter.close()

    def test_live_plotter_greys_out_hub_geometry(self) -> None:
        profile = np.asarray(
            ((1.0, 0.0), (0.0, 0.1), (0.0, -0.1), (1.0, 0.0)),
            dtype=float,
        )
        geometry = {
            "r": np.asarray((0.0, 0.2, 0.4)),
            "chord": np.asarray((0.40, 0.25, 0.10)),
            "twist": np.asarray((0.0, 0.0, 15.0)),
            "sweep": np.zeros(3),
            "rake": np.zeros(3),
            "airfoils": np.repeat(profile[None, :, :], 3, axis=0),
            "hub_radius": 0.2,
            "tip_radius": 0.5,
        }
        event = CandidateEvaluation(
            geometry=geometry,
            rpm=6000.0,
            tip_radius=0.5,
            figure_of_merit=0.5,
            acoustic_intensity=1.0e-6,
            thrust=1.0,
            max_stress=None,
            von_mises_stress=None,
            feasible=True,
            violates_thrust=False,
            violates_stress=False,
            error=None,
            run_index=1,
            generation=1,
            evaluation_number=1,
            batch_index=1,
            batch_size=1,
        )

        with tempfile.TemporaryDirectory() as directory:
            plotter = LiveOptimizationPlotter(
                output_path=Path(directory) / "progress.png",
            )
            try:
                plotter._draw_spanwise_distributions(event)
                self.assertEqual(len(plotter.chord_axis.patches), 1)
                self.assertEqual(plotter.chord_axis.lines[-1].get_color(), "0.68")

                plotter._draw_propeller(event)
                section_colors = [
                    line.get_color() for line in plotter.geometry_axis.lines
                ]
                self.assertEqual(section_colors[:2], ["0.68", "0.68"])
                self.assertNotEqual(section_colors[2], "0.68")

                stressed_event = replace(
                    event,
                    von_mises_stress=np.full((3, 4), 1.0e6),
                )
                plotter._draw_propeller(stressed_event)
                self.assertEqual(
                    [line.get_color() for line in plotter.geometry_axis.lines],
                    ["0.68", "0.68"],
                )
                self.assertEqual(len(plotter.geometry_axis.collections), 1)
            finally:
                plotter.close()

    def test_runtime_callback_writes_generation_checkpoint(self) -> None:
        class FakePopulation:
            def __init__(self) -> None:
                self.values = {
                    "X": np.asarray([[0.25, 0.75]]),
                    "F": np.asarray([[-0.5, 0.2]]),
                    "G": np.asarray([[1.0, 1.0]]),
                    "design_rpm": np.asarray([6125.0]),
                }

            def get(self, name: str) -> np.ndarray:
                return self.values[name]

        class FakeAlgorithm:
            def __init__(self) -> None:
                self.n_gen = 3
                self.pop = FakePopulation()
                self.mating = None

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run_001.pkl"
            callback = RuntimeCallback(
                [0.0, 1.0],
                checkpoint_path=path,
                design_space={"dim": 2},
            )
            callback(FakeAlgorithm())

            with path.open("rb") as handle:
                result = pickle.load(handle)

        self.assertEqual(result["status"], "running")
        self.assertEqual(result["generation"], 3)
        np.testing.assert_allclose(result["design_rpm"], [6125.0])
        self.assertEqual(result["design_space"], {"dim": 2})
        np.testing.assert_allclose(result["X"], [[0.25, 0.75]])
        np.testing.assert_allclose(result["F"], [[-0.5, 0.2]])
        np.testing.assert_allclose(result["G"], [[1.0, 1.0]])
        self.assertEqual(len(result["hv_history"]), 1)
        self.assertEqual(len(result["points_history"]), 1)
        np.testing.assert_allclose(result["points_history"][0]["design_rpm"], [6125.0])

    def test_pymoo_adapter_attaches_evaluated_design_rpms(self) -> None:
        class FakeProblem:
            def __init__(self) -> None:
                self.dim = 2
                self.bounds = torch.tensor(
                    [[0.0, 0.0], [1.0, 1.0]], dtype=torch.float64
                )
                self.last_design_rpms = None
                self.last_condition_rpms = None
                self.min_thrust = np.ones(1)

            def __call__(self, x: torch.Tensor, **_kwargs: object) -> torch.Tensor:
                self.last_design_rpms = np.asarray([5100.0, 6200.0])
                self.last_condition_rpms = self.last_design_rpms[:, None]
                return torch.tensor(
                    [[0.8, -0.2, -0.1, -0.2], [0.7, -0.3, -0.2, -0.1]],
                    dtype=torch.float64,
                )

        adapter = PymooProblemAdapter(FakeProblem())
        output: dict[str, np.ndarray] = {}
        adapter._evaluate(np.asarray([[0.1, 0.2], [0.3, 0.4]]), output)

        np.testing.assert_allclose(output["design_rpm"], [5100.0, 6200.0])
        np.testing.assert_allclose(output["F"], [[-0.8, 0.2], [-0.7, 0.3]])

    def test_runtime_callback_uses_minimization_objective_reference(self) -> None:
        class FakePopulation:
            def get(self, name: str) -> np.ndarray:
                values = {
                    # Reported objectives are (efficiency, -intensity), while
                    # the adapter stores (-efficiency, +intensity) in F.
                    "F": np.asarray([[-0.8, 0.5], [-1.0, 0.75]]),
                    "G": np.asarray([[-0.1, 0.0], [-0.2, -0.3]]),
                    "design_rpm": np.asarray([5500.0, 6250.0]),
                }
                return values[name]

        algorithm = SimpleNamespace(
            n_gen=1,
            pop=FakePopulation(),
            mating=None,
        )
        callback = RuntimeCallback([0.0, 1.0])

        callback(algorithm)

        # Union of rectangles to [0, 1]: 0.8 * 0.5 plus the extra
        # efficiency strip (1.0 - 0.8) * 0.25.
        self.assertAlmostEqual(callback.hv_history[0], 0.45)

    def test_candidate_callback_retries_after_failure(self) -> None:
        problem = object.__new__(ProblemOutputs)
        event = object()
        received: list[object] = []

        def fail_once(candidate: object) -> None:
            received.append(candidate)
            if len(received) == 1:
                raise RuntimeError("temporary plotting failure")

        problem.candidate_callback = fail_once

        with self.assertWarnsRegex(RuntimeWarning, "next candidate will retry"):
            problem._notify_candidate(event)

        self.assertIs(problem.candidate_callback, fail_once)
        problem._notify_candidate(event)
        self.assertEqual(received, [event, event])

    def test_live_plot_refresh_recovers_from_layout_recursion(self) -> None:
        class RecursingFigure:
            def __init__(self) -> None:
                self.savefig_calls = 0
                self.layout_engine = "constrained"

            def savefig(self, *_args: object, **_kwargs: object) -> None:
                self.savefig_calls += 1
                if self.savefig_calls == 1:
                    raise RecursionError("layout recursion")

            def set_layout_engine(self, engine: object) -> None:
                self.layout_engine = engine

        plotter = object.__new__(LiveOptimizationPlotter)
        plotter.figure = RecursingFigure()
        plotter.output_path = "progress.png"

        plotter._refresh()

        self.assertEqual(plotter.figure.savefig_calls, 2)
        self.assertIsNone(plotter.figure.layout_engine)

    def test_live_plotter_does_not_enable_constrained_layout(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            plotter = LiveOptimizationPlotter(
                output_path=Path(directory) / "progress.png",
            )
            try:
                self.assertIsNone(plotter.figure.get_layout_engine())
            finally:
                plotter.close()


class OptimizationReferenceCalibrationTests(unittest.TestCase):
    def test_acoustic_objective_uses_a_weighted_levels(self) -> None:
        problem = object.__new__(ProblemOutputs)
        problem.environment = SimpleNamespace(p_ref=2.0, rho=1.25, a_inf=340.0)
        problem.n_downward_hemisphere_observers = 2
        problem.hemisphere_weights = np.array([0.25, 0.75])
        problem.sphere_radius = 5.0
        problem.calculate_contour_area = False

        # The A-weighted levels are converted back to pressure ratios before
        # combining the incoherent F1A and broadband contributions.
        f1a_oaspl = torch.tensor([10.0, 20.0])
        broadband_oaspl = torch.tensor([20.0, 20.0])
        intensity, area = problem._acoustic_metrics_from_levels(
            f1a_oaspl,
            broadband_oaspl,
        )

        expected_pressure_squared = 2.0**2 * np.array([110.0, 200.0])
        expected_intensity = get_downward_hemisphere_acoustic_intensity(
            expected_pressure_squared,
            radius=5.0,
            density=1.25,
            speed_of_sound=340.0,
            weights=problem.hemisphere_weights,
        )
        self.assertAlmostEqual(intensity, expected_intensity)
        self.assertIsNone(area)

    def test_reference_blade_sets_objectives_and_constraints(self) -> None:
        class FakePerformance:
            def __init__(self, thrust: float) -> None:
                self.thrust = thrust

        class FakeBEMT:
            def __init__(self, *, J: float = 0.0, **_kwargs: object) -> None:
                self.advance_ratio = J

            def performance_for(self) -> FakePerformance:
                return FakePerformance(10.0 - self.advance_ratio)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reference.pkl"
            with path.open("wb") as handle:
                pickle.dump({"geometry": "reference"}, handle)

            problem = object.__new__(ProblemOutputs)
            problem.reference_blade_path = path
            problem.reference_rpm = 7000.0
            problem.advance_ratios = np.asarray([0.0, 0.5])
            problem.v_inf = 0.0
            problem.environment = object()
            problem.simulation = object()

            def evaluate(
                _propeller: object,
                bemt: FakeBEMT,
                _performance: FakePerformance,
                *,
                advance_ratio: float,
            ) -> tuple[float, float, float, float, np.ndarray]:
                del bemt
                return (
                    0.6 + advance_ratio,
                    1.0e-7 + advance_ratio * 1.0e-8,
                    0.0,
                    100.0 + advance_ratio,
                    np.zeros((1, 1)),
                )

            problem._evaluate_operating_point = evaluate
            with (
                patch("LFProp.Optimize.common.problem.Propeller", return_value=object()),
                patch("LFProp.Optimize.common.problem.BEMT", FakeBEMT),
            ):
                problem._calibrate_reference_blade()

        np.testing.assert_allclose(problem.min_thrust, [10.0, 9.5])
        np.testing.assert_allclose(
            problem.reference_aerodynamic_efficiency,
            [0.6, 1.1],
        )
        np.testing.assert_allclose(
            problem.reference_acoustic_intensity,
            [1.0e-7, 1.05e-7],
        )
        np.testing.assert_allclose(problem.reference_max_stress, [100.0, 100.5])
        self.assertTrue(problem.objectives_are_relative)


class OptimizationStressConstraintTests(unittest.TestCase):
    def test_relative_constraint_uses_worst_per_condition_ratio(self) -> None:
        problem = object.__new__(ProblemOutputs)
        problem.min_thrust = np.ones(3)
        problem.material_strength = None
        problem.reference_max_stress = np.array([100.0, 50.0, 25.0])

        margin, condition = problem._stress_constraint([90.0, 40.0, 30.0])

        self.assertAlmostEqual(margin, 0.2)
        self.assertEqual(condition, 2)

    def test_absolute_constraint_remains_available(self) -> None:
        problem = object.__new__(ProblemOutputs)
        problem.min_thrust = np.ones(3)
        problem.material_strength = 80.0
        problem.reference_max_stress = None

        margin, condition = problem._stress_constraint([60.0, 88.0, 70.0])

        self.assertAlmostEqual(margin, 0.1)
        self.assertEqual(condition, 1)


if __name__ == "__main__":
    unittest.main()
