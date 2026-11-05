"""Dataset archives retain independent metrics even for infeasible/partial blades."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from evaluate_blade_dataset import evaluate_blade
from LFProp.Analyze.aerodynamics import BEMTPerformance
from LFProp.Optimize.common import problem as problem_module


@pytest.mark.parametrize("failure", [None, "acoustics", "stress", "section"])
def test_archive_attempts_all_conditions_and_independent_metrics(monkeypatch, failure):
    propeller = SimpleNamespace(aerodynamic_section_mask=np.ones(2, dtype=bool))
    monkeypatch.setattr(problem_module, "Propeller", lambda **kwargs: propeller)

    def bemt(*, propeller, rpm, v_inf):
        frame = pd.DataFrame(
            {"inflow_angle_deg": [5.0, np.nan if failure == "section" else 3.0]},
            index=pd.MultiIndex.from_product([[rpm], [v_inf], [0, 1]]),
        )
        return SimpleNamespace(
            propeller=propeller,
            rpm=rpm,
            v_inf=v_inf,
            solution_data=frame,
            operating_points=[(rpm, v_inf)],
            calculate_boundary_layer=True,
            performance_for=lambda: BEMTPerformance(1.0, 0.1, 0.1, 0.01, 0.5),
        )

    monkeypatch.setattr(problem_module, "BEMT", bemt)
    problem = SimpleNamespace(
        environment=None,
        simulation=None,
        min_thrust=np.full(3, 2.0),
        advance_ratios=np.array([0.0, 0.3, 0.6]),
        advance_ratio_weights=np.full(3, 1 / 3),
        objectives_are_relative=True,
        reference_aerodynamic_efficiency=np.ones(3),
        reference_acoustic_intensity=np.full(3, 2.0),
        reference_max_stress=np.full(3, 10.0),
        _register_stress_conditions=lambda *args: None,
        _clear_stress_conditions=lambda *args: None,
    )
    acoustic_calls = []
    stress_calls = []

    def acoustics(propeller, case):
        acoustic_calls.append(case.v_inf)
        if failure == "acoustics" and case.v_inf == 1:
            raise ValueError("acoustic failure")
        return 4.0, None

    def stress(calculator, cases):
        stress_calls.extend(case.v_inf for case in cases)
        if failure == "stress" and cases[0].v_inf == 1:
            raise ValueError("stress failure")
        return [SimpleNamespace(von_mises_stress=np.array([20e6])) for _ in cases]

    problem._evaluate_acoustic_operating_point = acoustics
    problem._compute_stress_batch = stress
    problem._stress_result_for = lambda propeller, case: problem._compute_stress_batch(
        None, [case]
    )[0]

    def select(propeller):
        cases = [
            problem_module.BEMT(propeller=propeller, rpm=15000.0, v_inf=i)
            for i in range(3)
        ]
        return 15000.0, cases, [case.performance_for() for case in cases]

    problem._select_rpm_for_thrust = select
    record = evaluate_blade(problem, {"test_geometry": True})
    assert acoustic_calls == [0, 1, 2]
    assert set(stress_calls) == {0, 1, 2}
    assert len(record["condition_metrics"]) == 3
    assert len(record["bemt"]) == 3
    assert not record["feasible"]
    assert record["constraints"][0] == 0.5
    assert np.isfinite(record["objectives"][0])
    if failure == "acoustics":
        assert np.isnan(record["objectives"][1])
        assert record["constraints"][1] == 1.0
    else:
        assert record["objectives"][1] == -2.0
    if failure == "stress":
        assert np.isnan(record["constraints"][1])
    if failure == "section":
        assert record["status"] == "partial"
        assert len(record["unconverged_sections"]) == 3
    elif failure:
        assert record["status"] == "error"
    else:
        assert record["status"] == "ok"
