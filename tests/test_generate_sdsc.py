"""Parallel archive scheduling must preserve per-sample data and resumability."""

import pickle
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

import generate_sdsc as generator


def test_bounded_scheduler_does_not_submit_entire_dataset():
    class CountingExecutor:
        def __init__(self):
            self.pool = ThreadPoolExecutor(max_workers=2)
            self.submitted = 0

        def submit(self, function, task):
            self.submitted += 1
            return self.pool.submit(function, task)

    executor = CountingExecutor()
    try:
        results = generator.completed_results(executor, range(100), 2, function=abs)
        first = next(results)
        assert executor.submitted == 4
        values = [first] + list(results)
        assert sorted(values) == list(range(100))
    finally:
        executor.pool.shutdown()


def test_worker_writes_indexed_record_and_compacts_stress(monkeypatch, tmp_path):
    problem = SimpleNamespace(
        gan=object(),
        environment={},
        simulation={},
        r_observers=np.zeros((1, 3)),
        neuralfoil_device="cpu",
    )
    monkeypatch.setattr(
        generator, "_WORKER", (problem, {}, {"simulation": {}}, tmp_path, 1, None)
    )
    monkeypatch.setattr(
        generator,
        "_blade",
        lambda *args: {
            "thickness_distribution": {"family": "bounded_bernstein_exponential"}
        },
    )
    seen = []

    def evaluate(problem, blade, *, operating_point):
        seen.append((blade, operating_point))
        return {
            "stress": [
                {
                    "result": {
                        "state": {
                            "von_mises_stress": np.array([1.0, np.nan, 5.0]),
                            "points": np.arange(9).reshape(3, 3),
                        }
                    }
                }
            ]
        }

    monkeypatch.setattr(generator, "evaluate_blade", evaluate)
    design = np.arange(30, dtype=float)
    result = generator.evaluate_sample((17, design, 42))
    assert result == tmp_path / "blade_000017.pkl"
    assert not result.with_suffix(".pkl.tmp").exists()
    record = pickle.loads(result.read_bytes())
    assert record["index"] == 17
    assert record["execution"]["threads_per_worker"] == 1
    assert seen[0][0]["metadata"]["dataset"]["sample_index"] == 17
    assert seen[0][0]["metadata"]["dataset"]["design_vector"] == design[:-2].tolist()
    assert seen[0][1] == (28.0, 29.0)
    stress = record["stress"][0]["result"]
    assert stress["max_von_mises_stress_pa"] == 5.0
    assert stress["point_index"] == 2
    np.testing.assert_array_equal(stress["location"], [6, 7, 8])


def test_manifest_allows_same_identity_and_rejects_changed_sampling(tmp_path):
    identity = {"count": 10, "seed": 42, "bounds": [[0.0, 1.0]]}
    generator.manifest(tmp_path, identity)
    generator.manifest(tmp_path, identity)
    with pytest.raises(ValueError, match="Incompatible existing manifest"):
        generator.manifest(tmp_path, {**identity, "seed": 43})


def test_transfer_failure_keeps_worker_output_for_resume(monkeypatch, tmp_path):
    staged = tmp_path / "blade_000000.pkl"
    staged.write_bytes(b"completed evaluation")
    destination = tmp_path / "results"
    destination.mkdir()
    import evaluate_blade_dataset

    def fail(*args):
        raise OSError("disconnected destination")

    with monkeypatch.context() as patch:
        patch.setattr(evaluate_blade_dataset.shutil, "copyfile", fail)
        with pytest.raises(OSError):
            generator.transfer_result(staged, destination)
    assert staged.exists()
    generator.transfer_result(staged, destination)
    assert not staged.exists()
    assert (destination / staged.name).read_bytes() == b"completed evaluation"
