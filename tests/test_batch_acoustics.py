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
        geometry_path = Path(__file__).resolve().parents[1] / "Data" / "10x7E.pkl"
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
        cls.observers = np.asarray(
            ((1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0))
        )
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
        # Candidate batching changes float32 reduction order. The only larger
        # dB differences occur at deep tonal cancellation nulls.
        np.testing.assert_allclose(ospl.cpu(), expected_ospl, atol=2.0)
        np.testing.assert_allclose(oaspl.cpu(), expected_oaspl, atol=2.0)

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


if __name__ == "__main__":
    unittest.main()
