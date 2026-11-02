import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from optimization import improves, run


class GAN:
    def __init__(self):
        self.encoded = []

    def encode(self, blade):
        self.encoded.append(blade["x"])
        return np.array([blade["x"]])

    def decode(self, latent):
        return dict(x=float(latent[0]) + 0.1)

    def projection_error(self, a, b):
        return abs(a["x"] - b["x"])


class Box:
    dim = 1
    max_displacement = 0.003
    bounds = np.array([[-0.003, 0.003]])

    def __init__(self, baseline, **kwargs):
        self.baseline = baseline

    def deform(self, parameters):
        return dict(x=self.baseline["x"] - abs(parameters[0]) * 100)


class Evaluator:
    def __init__(self):
        self.records = []
        self.counts = dict(total_evaluations=0)

    def __call__(self, geometry, metadata):
        blade = geometry()
        result = dict(
            id=len(self.records),
            geometry=blade,
            F=np.array([blade["x"], blade["x"]]),
            G=np.array([0.0, 0.0]),
            metadata=metadata,
        )
        self.records.append(result)
        self.counts["total_evaluations"] += 1
        return result


def config():
    return dict(
        search=dict(
            population=4,
            generations=2,
            seed=42,
            latent_bound=3.0,
            initial_latent_sigma=1.0,
            ffd_max_evaluations=10,
            ffd_stall_evaluations=3,
            ffd_step_fraction=0.15,
            evaluate_projection=False,
        ),
        ffd={},
    )


@pytest.mark.parametrize(
    "mode", ["gan_only", "ffd_only", "gan_then_ffd", "alternating"]
)
def test_modes(tmp_path, mode):
    gan, evaluator = GAN(), Evaluator()
    history, transitions = run(
        gan, evaluator, dict(x=0.0), config(), tmp_path, Box, mode
    )
    assert len(history) == 2
    assert (tmp_path / "optimization.pkl").exists()
    stages = [c["metadata"]["optimization_stage"] for c in evaluator.records]
    assert all(1 <= c["metadata"]["blade_index"] <= 4 for c in evaluator.records)
    if mode == "gan_only":
        assert stages == ["gan"] * 8
    if mode == "alternating":
        assert stages.count("gan") == 8
        assert stages.count("ffd") <= 80
        for transition in transitions:
            baseline = evaluator.records[transition["baseline_identifier"]]
            chosen = evaluator.records[transition["selected_identifier"]]
            assert chosen["geometry"]["x"] <= baseline["geometry"]["x"]
            assert transition["encoded_latent"][0] == chosen["geometry"]["x"]
            assert transition["projection"]["x"] != chosen["geometry"]["x"]
    assert gan.encoded[0] == 0.0


def test_dominance():
    a = dict(F=np.array([1.0, 2.0]), G=np.array([0.0, 0.0]))
    b = dict(F=np.array([2.0, 3.0]), G=np.array([0.0, 0.0]))
    assert improves(a, b)
    assert not improves(b, a)
    assert not improves(a, a)
    assert improves(b, dict(F=a["F"], G=np.array([1.0, 0.0])))


def test_iterative_displacement_can_exceed_initial_limit(tmp_path):
    class IterativeBox(Box):
        def __init__(self, baseline, displacement_steps=1, **kwargs):
            super().__init__(baseline)
            assert kwargs["displacement_mode"] == "parent"
            extent = displacement_steps * self.max_displacement
            self.bounds = np.array([[-extent, extent]])

        def deform(self, parameters):
            # Positive cumulative displacements strictly improve both objectives.
            return dict(x=self.baseline["x"] - parameters[0] * 100)

    settings = config()
    settings["ffd"] = dict(displacement_mode="parent")
    settings["search"].update(ffd_step_fraction=1.0, ffd_stall_evaluations=10)
    evaluator = Evaluator()
    run(GAN(), evaluator, dict(x=0.0), settings, tmp_path, IterativeBox)
    trials = [
        c for c in evaluator.records if c["metadata"]["optimization_stage"] == "ffd"
    ]
    assert any(
        np.max(np.abs(c["metadata"]["ffd_design_vector"])) > 0.003 for c in trials
    )
    for candidate in trials:
        metadata = candidate["metadata"]
        parent = evaluator.records[metadata["ffd_parent_identifier"]]
        baseline = evaluator.records[metadata["ffd_baseline_identifier"]]
        np.testing.assert_allclose(
            metadata["ffd_design_vector"],
            metadata["ffd_parent_design_vector"] + metadata["ffd_step_vector"],
        )
        assert np.max(np.abs(metadata["ffd_step_vector"])) <= 0.003 + 1e-12
        # Every trial starts from the accepted incumbent, not a rejected trial.
        np.testing.assert_allclose(
            parent["geometry"]["x"],
            baseline["geometry"]["x"] - metadata["ffd_parent_design_vector"][0] * 100,
        )
