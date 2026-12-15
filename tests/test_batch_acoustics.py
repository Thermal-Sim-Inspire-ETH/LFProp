from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from LFProp import Propeller
from LFProp.Analyze import BEMT, Environment, Simulation
from LFProp.Analyze.aeroacoustics.batch import run_bpm_batch, run_f1a_batch
from LFProp.Analyze.aeroacoustics.bpm import BPM
from LFProp.Analyze.aeroacoustics.f1a import F1A
from LFProp.geometry import load_propeller_geometry


class BatchAcousticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        geometry_path = Path(__file__).resolve().parents[1] / "Data" / "APC Dicts" / "10x7E.pkl"
        geometry = load_propeller_geometry(geometry_path)
        environment = Environment()
        cls.models: list[tuple[F1A, BPM]] = []
        for rpm in (6500.0, 7000.0):
            simulation = Simulation(
                revolutions=1,
                timesteps_per_revolution=18,
                device="cpu",
            )
            propeller = Propeller(geometry, environment, simulation)
            bemt = BEMT(propeller, rpm=rpm, v_inf=0.0)
            f1a = F1A(propeller, bemt)
            bpm = BPM(propeller, bemt, kinematics=f1a.kinematics)
            cls.models.append((f1a, bpm))
        cls.observers = np.asarray(((1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0)))
        for f1a, bpm in cls.models:
            duration = f1a.propeller.simulation.duration
            f1a.run(cls.observers, duration, n_observer_times=18)
            bpm.run(cls.observers, duration, n_observer_times=18)

    def test_batched_f1a_matches_scalar_overall_levels(self) -> None:
        ospl, oaspl = run_f1a_batch(
            [model[0] for model in self.models],
            self.observers,
            observer_batch_size=2,
        )
        expected_ospl = np.stack(
            [model[0].ospl.detach().cpu().numpy() for model in self.models]
        )
        expected_oaspl = np.stack(
            [model[0].oaspl.detach().cpu().numpy() for model in self.models]
        )
        # Compare linear RMS pressure relative to the loudest observer. At
        # tonal cancellation nulls, float32 reduction noise can differ by
        # several dB while remaining negligible in physical pressure.
        for actual, expected in ((ospl, expected_ospl), (oaspl, expected_oaspl)):
            reference = expected.max(axis=1, keepdims=True)
            actual_pressure = 10 ** ((actual.cpu().numpy() - reference) / 20)
            expected_pressure = 10 ** ((expected - reference) / 20)
            np.testing.assert_allclose(
                actual_pressure, expected_pressure, rtol=1e-5, atol=1e-6
            )

    def test_batched_bpm_matches_scalar_overall_levels(self) -> None:
        ospl, oaspl = run_bpm_batch(
            [model[1] for model in self.models],
            self.observers,
            observer_batch_size=2,
        )
        expected_ospl = np.stack(
            [model[1].ospl.detach().cpu().numpy() for model in self.models]
        )
        expected_oaspl = np.stack(
            [model[1].oaspl.detach().cpu().numpy() for model in self.models]
        )
        np.testing.assert_allclose(ospl.cpu(), expected_ospl, atol=1.0e-5)
        np.testing.assert_allclose(oaspl.cpu(), expected_oaspl, atol=1.0e-5)

    def test_single_observer_vector_matches_observer_matrix(self) -> None:
        for runner, index in ((run_f1a_batch, 0), (run_bpm_batch, 1)):
            with self.subTest(runner=runner.__name__):
                models = [model[index] for model in self.models]
                vector_result = runner(models, self.observers[0])
                matrix_result = runner(models, self.observers[:1])
                for vector, matrix in zip(vector_result, matrix_result, strict=True):
                    np.testing.assert_array_equal(vector.cpu(), matrix.cpu())

    def test_invalid_observer_shape_is_rejected(self) -> None:
        for runner, index in ((run_f1a_batch, 0), (run_bpm_batch, 1)):
            with self.subTest(runner=runner.__name__):
                with self.assertRaisesRegex(ValueError, "shape"):
                    runner([model[index] for model in self.models], np.ones((2, 2)))

    def test_load_only_bemt_preserves_integrated_performance(self) -> None:
        propeller = self.models[0][0].propeller
        advance_ratios = np.array([0.0, 0.3, 0.6])
        full = BEMT(propeller, rpm=7000.0, J=advance_ratios)
        load_only = BEMT(
            propeller,
            rpm=7000.0,
            J=advance_ratios,
            calculate_boundary_layer=False,
        )
        parallel = BEMT(
            propeller,
            rpm=7000.0,
            J=advance_ratios,
            calculate_boundary_layer=False,
            polar_workers=4,
        )

        np.testing.assert_array_equal(
            load_only.performance.to_numpy(),
            full.performance.to_numpy(),
        )
        np.testing.assert_array_equal(
            parallel.solution_data.to_numpy(),
            load_only.solution_data.to_numpy(),
        )
        np.testing.assert_array_equal(
            parallel.performance.to_numpy(),
            load_only.performance.to_numpy(),
        )
        boundary_layer_columns = [
            column
            for column in load_only.solution_data.columns
            if column.startswith(("upper_", "lower_", "neuralfoil_"))
        ]
        self.assertTrue(boundary_layer_columns)
        self.assertTrue(
            load_only.solution_data[boundary_layer_columns].isna().all().all()
        )
        self.assertTrue(load_only.solution_data["section_pitching_moment"].isna().all())


if __name__ == "__main__":
    unittest.main()
