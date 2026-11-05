"""Regression checks for independent thrust-matching operating points."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from pymoo.core.population import Population

from LFProp.Optimize.common import problem as problem_module
from LFProp.Optimize.common.launcher import (
    PymooProblemAdapter,
    _population_condition_rpms,
    _result_condition_rpms,
)
from LFProp.Optimize.common.problem import ProblemOutputs


@pytest.fixture
def search_problem(monkeypatch):
    calls = []

    class BEMT:
        def __init__(
            self, *, rpm, calculate_boundary_layer, J=None, v_inf=None, **kwargs
        ):
            self.rpm = rpm
            self.J = J
            ratios = np.atleast_1d(J if J is not None else v_inf)
            self.operating_points = np.array([[rpm, ratio] for ratio in ratios])
            self.full = calculate_boundary_layer
            calls.append(self)

        def performance_for(self, *args):
            # Positive, monotonic thrust with a different requirement at each J.
            return SimpleNamespace(thrust=(self.rpm / 1000.0) ** 2)

    monkeypatch.setattr(problem_module, "BEMT", BEMT)
    problem = object.__new__(ProblemOutputs)
    problem.advance_ratios = np.array([0.0, 0.3, 0.6])
    problem.min_thrust = np.array([16.0, 36.0, 64.0])
    problem.rpm_search_mode = "per_condition"
    problem.rpm = 7000.0
    problem.rpm_bounds = (3000.0, 15000.0)
    problem.rpm_search_tolerance = 1.0
    problem.rpm_search_max_iterations = 50
    problem.bemt_polar_workers = 1
    problem.v_inf = 0.0
    return problem, calls


def test_independent_rpms_match_each_conditions_thrust(search_problem):
    problem, calls = search_problem
    summary, bemts, performances = problem._select_rpm_for_thrust(object())
    rpms = problem._condition_rpms(bemts)
    required = np.array([4000.0, 6000.0, 8000.0])
    assert np.all(rpms >= required)
    assert np.all(rpms - required <= problem.rpm_search_tolerance)
    assert summary == max(rpms)
    np.testing.assert_array_equal([b.J for b in bemts], problem.advance_ratios)
    assert all(b.full for b in bemts)
    assert all(p.thrust >= t for p, t in zip(performances, problem.min_thrust))
    assert sum(b.full for b in calls) == 3


def test_lower_bound_and_infeasible_upper_bound_are_per_condition(search_problem):
    problem, _ = search_problem
    problem.min_thrust = np.array([1.0, 36.0, 400.0])
    summary, bemts, performances = problem._select_rpm_for_thrust(object())
    rpms = problem._condition_rpms(bemts)
    assert rpms[0] == problem.rpm_bounds[0]
    assert 6000 <= rpms[1] <= 6001
    assert rpms[2] == summary == problem.rpm_bounds[1]
    assert performances[2].thrust < problem.min_thrust[2]
    assert not bemts[2].full


def test_without_bounds_rpm_stays_fixed(search_problem):
    problem, _ = search_problem
    problem.rpm_bounds = None
    summary, bemts, _ = problem._select_rpm_for_thrust(object())
    np.testing.assert_array_equal(problem._condition_rpms(bemts), [7000] * 3)
    assert summary == 7000
    assert all(b.full for b in bemts)


def test_single_freestream_condition_still_searches_rpm(search_problem):
    problem, _ = search_problem
    problem.advance_ratios = None
    problem.min_thrust = np.array([36.0])
    summary, bemts, _ = problem._select_rpm_for_thrust(object())
    assert len(bemts) == 1
    assert bemts[0].J is None
    assert 6000 <= summary <= 6001


def test_reconstruction_keeps_full_schedule(search_problem, monkeypatch):
    problem, _ = search_problem
    problem.decode_design_variables = lambda x: ([np.zeros(1)], [7000], [0.127])
    problem._generate_blade_dict = lambda *args: {}
    monkeypatch.setattr(problem_module, "Propeller", lambda **kwargs: object())
    problem.environment = problem.simulation = None
    (blade,) = problem.generate_blade_dicts(np.zeros((1, 1)))
    assert blade["condition_rpms"].shape == (3,)
    assert blade["condition_rpms"][0] < blade["condition_rpms"][1]
    assert blade["design_rpm"] == max(blade["condition_rpms"])


def test_adapter_carries_schedule_through_population_and_final_result():
    schedules = np.array([[4000, 6000, 8000], [5000, 5500, 6500]])

    class Evaluator:
        bounds = torch.tensor([[0.0], [1.0]])
        dim = 1
        min_thrust = np.ones(3)
        last_design_rpms = schedules.max(axis=1)
        last_condition_rpms = schedules

        def __call__(self, x, **kwargs):
            return torch.zeros((len(x), 4))

        def generate_blade_dicts(self, x):
            raise AssertionError("Final results must use evaluated RPMs.")

    evaluator = Evaluator()
    adapter = PymooProblemAdapter(evaluator)
    out = {}
    adapter._evaluate(np.array([[0.2], [0.8]]), out)
    pop = Population.new(**out)
    np.testing.assert_array_equal(_population_condition_rpms(pop, 2), schedules)
    result = SimpleNamespace(opt=pop)
    np.testing.assert_array_equal(
        _result_condition_rpms(result, evaluator, np.zeros((2, 1))), schedules
    )
    np.testing.assert_array_equal(pop.get("design_rpm"), [8000, 6500])


@pytest.mark.parametrize("staged", [False, True])
def test_evaluation_paths_keep_condition_rpms(search_problem, monkeypatch, staged):
    problem, _ = search_problem
    problem.bemt_workers = 1
    problem.acoustic_batch_size = 2 if staged else 1
    problem.device = torch.device("cpu")
    problem.r_hub = 0.01
    problem.environment = None
    problem.simulation = SimpleNamespace(
        revolutions=1, timesteps_per_revolution=4, device=problem.device
    )
    problem._hub_radius_for_tip = lambda tip: 0.01
    problem.decode_design_variables = lambda x: (
        np.zeros((len(x), 1)),
        np.full(len(x), 7000),
        np.full(len(x), 0.127),
    )
    problem._generate_blade_dict = lambda *args: {"tip_radius": 0.127}
    monkeypatch.setattr(problem_module, "Propeller", lambda **kwargs: object())
    problem.objectives_are_relative = False
    problem.advance_ratio_weights = np.full(3, 1 / 3)
    problem.reference_max_stress = np.ones(3) * 10
    problem.material_strength = None
    events = []
    problem.candidate_callback = events.append
    seen_rpms = []

    def evaluate(propeller, bemt, performance, *, advance_ratio):
        seen_rpms.append(bemt.rpm)
        return (0.5, bemt.rpm / 1000, None, 1.0, np.ones(1))

    problem._evaluate_operating_point = evaluate

    def evaluate_batch(batch, *, condition_index, advance_ratio):
        for candidate in batch:
            candidate.condition_results.append(
                evaluate(
                    candidate.propeller,
                    candidate.bemts[condition_index],
                    candidate.performances[condition_index],
                    advance_ratio=advance_ratio,
                )
            )

    problem._evaluate_acoustic_batch = evaluate_batch
    output = problem(torch.zeros((2, 1)))
    assert output.shape == (2, 4)
    assert all(event.feasible for event in events)
    assert len(events) == 2
    assert problem.last_condition_rpms.shape == (2, 3)
    for index, event in enumerate(events):
        np.testing.assert_array_equal(
            event.geometry["condition_rpms"], problem.last_condition_rpms[index]
        )
        assert event.rpm == max(problem.last_condition_rpms[index])
        assert abs(-output[index, 1].item() - 6.0) < 0.001
    assert len(seen_rpms) == 6
    assert min(seen_rpms) < 4001
    assert max(seen_rpms) > 7999


@pytest.mark.parametrize("targets", [[16, 36, 64], [1, 1, 1], [16, 36, 400]])
def test_shared_mode_uses_one_rpm_for_every_j(search_problem, targets):
    problem, _ = search_problem
    problem.rpm_search_mode = "shared"
    problem.min_thrust = np.array(targets)
    summary, bemts, performances = problem._select_rpm_for_thrust(object())
    np.testing.assert_array_equal(problem._condition_rpms(bemts), [summary] * 3)
    required = np.sqrt(max(targets)) * 1000
    if required > problem.rpm_bounds[1]:
        assert summary == problem.rpm_bounds[1]
        assert not all(b.full for b in bemts)
        assert performances[-1].thrust < targets[-1]
    elif required < problem.rpm_bounds[0]:
        assert summary == problem.rpm_bounds[0]
    else:
        assert required <= summary <= required + problem.rpm_search_tolerance


@pytest.mark.parametrize("mode", [None, "shared", "per_condition"])
def test_config_selects_rpm_search_mode(monkeypatch, mode):
    import tomllib
    from pathlib import Path

    from LFProp.Optimize.common.launcher import _build_configured_problem

    monkeypatch.setattr(ProblemOutputs, "_calibrate_reference_blade", lambda self: None)
    with Path("optimization_ffd_config.toml").open("rb") as handle:
        config = tomllib.load(handle)
    if mode is None:
        config["problem"].pop("rpm_search_mode")
    else:
        config["problem"]["rpm_search_mode"] = mode
    problem = _build_configured_problem(config, Path.cwd())
    assert problem.rpm_search_mode == (mode or "shared")


def test_invalid_rpm_search_mode_is_rejected():
    with pytest.raises(ValueError, match="rpm_search_mode"):
        ProblemOutputs(
            environment=None,
            simulation=None,
            rpm=7000,
            gan=None,
            n_downward_hemisphere_observers=2,
            sphere_radius=1,
            rpm_search_mode="typo",
        )


@pytest.mark.parametrize("curve", ["quadratic", "linear", "step", "irregular"])
def test_interpolated_search_keeps_feasible_bracket_and_rpm_tolerance(
    search_problem, curve
):
    problem, _ = search_problem
    calls = []
    target = 8123.4

    def margin(rpm):
        calls.append(rpm)
        if curve == "quadratic":
            return (rpm / target) ** 2 - 1
        if curve == "linear":
            return rpm / target - 1
        if curve == "step":
            return 1.0 if rpm >= target else -1.0
        # Finite discontinuities/flat regions need the bracket safeguards.
        return (
            np.floor((rpm - target) / 30.0)
            if rpm < target
            else (rpm - target) / 10000.0
        )

    lower, upper = problem.rpm_bounds
    result = problem._refine_rpm_bracket(
        lower, upper, margin(lower), margin(upper), margin
    )
    assert target <= result <= target + problem.rpm_search_tolerance
    assert margin(result) >= 0
    assert all(lower <= rpm <= upper for rpm in calls)
    if curve == "quadratic":
        assert len(calls) <= 6


def test_interpolated_search_handles_nonfinite_intermediate_margin(search_problem):
    problem, _ = search_problem
    target = 8123.4

    def margin(rpm):
        if 5000 < rpm < 7000:
            return np.nan
        return rpm / target - 1

    lower, upper = problem.rpm_bounds
    result = problem._refine_rpm_bracket(
        lower, upper, margin(lower), margin(upper), margin
    )
    assert target <= result <= target + problem.rpm_search_tolerance
