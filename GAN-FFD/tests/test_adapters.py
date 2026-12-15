"""Exercise the original LFProp scalar policy with inexpensive captured physics."""

import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import adapters

from LFProp.Analyze.environment import Environment
from LFProp.Analyze.simulation import Simulation
from LFProp.Optimize.common.problem import ProblemOutputs


@pytest.mark.parametrize("failure", [False, True, "thrust", "stress"])
def test_sdsc_capture_and_shared_policy(tmp_path, monkeypatch, capsys, failure):
    root = Path(__file__).resolve().parents[2]
    with (root / "Data/APC Dicts/10x7E.pkl").open("rb") as stream:
        geometry = pickle.load(stream)
    p = ProblemOutputs.__new__(ProblemOutputs)
    p.environment, p.simulation = Environment(), Simulation(1, 8, "cpu")
    p.bemt_workers, p.acoustic_batch_size = 1, 1
    p.min_thrust = np.array([1.0])
    p.advance_ratios, p.advance_ratio_weights = np.array([0.0]), np.array([1.0])
    p.objectives_are_relative = True
    p.reference_aerodynamic_efficiency, p.reference_acoustic_intensity = (
        np.array([0.5]),
        np.array([2.0]),
    )
    p.device = "cpu"
    p.r_observers = np.array([[0.0, -1.88, 0.0]])
    p._hub_radius_for_tip = lambda tip: geometry["hub_radius"]
    p._notify_candidate = lambda event: None
    p.reference_max_stress = np.array([0.8 if failure == "stress" else 1.0])
    p.material_strength = None
    calls = []

    def select(*args):
        calls.append("physics")
        if failure is True:
            raise ValueError("mock physical failure")
        return (
            7000.0,
            [
                SimpleNamespace(
                    rpm=torch.tensor(7000.0), operating_points=[(7000.0, 0.0)]
                )
            ],
            [SimpleNamespace(thrust=0.5 if failure == "thrust" else 1.0)],
        )

    p._select_rpm_for_thrust = select
    p._evaluate_operating_point = lambda *a, **k: (0.5, 2.0, None, 1.0, np.array([1.0]))

    def sdsc(problem, blade):
        record = dict(geometry=blade, format_version=2, status="ok", errors=[])
        try:
            problem._select_rpm_for_thrust(None)
            problem._evaluate_operating_point(None, None, None, advance_ratio=0.0)
        except ValueError as error:
            record.update(status="error", errors=[str(error)])
        return record

    monkeypatch.setattr(adapters.sdsc, "evaluate_blade", sdsc)
    plotted = []
    evaluator = adapters.PhysicalEvaluator(
        p,
        tmp_path,
        dict(search=dict(generations=20, population=20, ffd_max_evaluations=10)),
        on_candidate=lambda event, metadata: plotted.append((event, metadata)),
    )
    result = evaluator(
        lambda: geometry,
        dict(
            optimization_stage="ffd",
            stage_generation=2,
            blade_index=7,
            stage_evaluation=3,
            ffd_baseline_identifier=0,
        ),
    )
    assert len(plotted) == 1
    event, provenance = plotted[0]
    assert event.generation == 2
    assert event.evaluation_number == 1
    assert provenance["blade_index"] == 7
    if failure is not True:
        assert event.error is None
        assert event.figure_of_merit == 1.0
        assert event.acoustic_intensity == 1.0
        assert event.violates_thrust == (failure == "thrust")
        assert event.violates_stress == (failure == "stress")
    else:
        assert event.error is not None
    logs = capsys.readouterr().out
    assert "Generation 2/20 | blade 7/20 | FFD deformation 3/10" in logs
    assert "Error processing blade 0" not in logs
    if failure is True:
        assert "ERROR: mock physical failure" in logs
        assert "stress not evaluated" in logs
    elif failure:
        assert "OPTIMIZER WARNING:" in logs
        assert "ERROR:" not in logs
        assert (
            "stress violated" if failure == "stress" else "stress satisfied"
        ) in logs
    else:
        assert "OK: constraints satisfied" in logs
    assert calls == ["physics"]  # replay must not rerun physical solvers
    if failure is True or failure == "thrust":
        np.testing.assert_array_equal(result["F"], [0.0, 1e6])
        np.testing.assert_array_equal(result["G"], [1.0, 10.0])
    else:
        np.testing.assert_array_equal(result["F"], [-1.0, 1.0])
        np.testing.assert_allclose(
            result["G"], [0.0, 0.25 if failure == "stress" else 0.0]
        )
    with (tmp_path / "blade_000000.pkl").open("rb") as stream:
        record = pickle.load(stream)
    assert record["format_version"] == 2
    assert record["optimization_diagnostics"]["stress_evaluated"] == (
        failure is not True
    )
    assert record["optimization_diagnostics"]["stress_constraint_applied"] == (
        failure is not True and failure != "thrust"
    )
    np.testing.assert_array_equal(record["geometry"]["airfoils"], geometry["airfoils"])
    assert evaluator.counts["ffd_evaluations"] == 1

    def invalid():
        raise ValueError("invalid geometry")

    invalid_result = evaluator(invalid, dict(optimization_stage="ffd"))
    np.testing.assert_array_equal(invalid_result["G"], [1.0, 10.0])
    assert evaluator.counts["ffd_evaluations"] == 1


def test_single_ffd_configuration_source(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "config.toml"
    captured = {}

    def builder(config, directory):
        captured.update(config=config, directory=directory)
        return SimpleNamespace(n_downward_hemisphere_observers=2)

    monkeypatch.setattr(adapters, "_build_configured_problem", builder)
    problem = adapters.build_problem(path)
    config = captured["config"]
    assert config["problem"]["parametrization_kwargs"] == config["ffd"]
    assert config["problem"]["parametrization_kwargs"] is not config["ffd"]
    assert captured["directory"] == path.parent
    assert problem.n_downward_hemisphere_observers == 1
