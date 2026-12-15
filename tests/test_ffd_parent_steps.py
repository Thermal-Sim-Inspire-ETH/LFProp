"""Parent-relative steps preserve lineage bounds through Pymoo mating."""

import numpy as np
import pytest
from pymoo.core.problem import Problem
from pymoo.optimize import minimize

from LFProp.Optimize.common.launcher import _build_algorithm
from LFProp.Optimize.deformative.mating import ParentRelativeMating
from LFProp.Optimize.deformative.sampling import ReferenceSeededSampling


@pytest.mark.parametrize("adaptive", [False, True])
@pytest.mark.parametrize("name", ["nsga2", "sms_emoa"])
def test_steps_through_optimizer(name, adaptive):
    class ToyProblem(Problem):
        def __init__(self):
            super().__init__(
                n_var=3,
                n_obj=2,
                n_ieq_constr=1,
                xl=[-1.0, -1.0, 10.0],
                xu=[1.0, 1.0, 20.0],
            )

        def _evaluate(self, x, out, *args, **kwargs):
            out["F"] = np.column_stack((-x[:, 0], -x[:, 1]))
            out["G"] = np.full((len(x), 1), -1.0)

    algorithm = _build_algorithm(
        {"name": name, "pop_size": 12, "adaptive_epsilon": adaptive}
    )
    mating = algorithm.mating
    algorithm.mating = ParentRelativeMating(
        mating.selection,
        mating.crossover,
        mating.mutation,
        shape_dim=2,
        max_displacement=0.1,
        repair=mating.repair,
        eliminate_duplicates=mating.eliminate_duplicates,
    )
    algorithm.initialization.sampling = ReferenceSeededSampling(
        algorithm.initialization.sampling,
        [0.0, 0.0, 15.0],
        shape_dim=2,
        max_displacement=0.1,
    )
    checked = []

    def check(current):
        if current.n_gen == 1:
            assert np.max(np.abs(current.pop.get("X")[:, :2])) <= 0.1
        else:
            x = current.off.get("X")
            anchors = current.off.get("ffd_parent_displacement")
            assert np.max(np.abs(x[:, :2] - anchors)) <= 0.1 + 1e-12
            assert np.all((x[:, 2] >= 10.0) & (x[:, 2] <= 20.0))
            checked.append(x[:, :2])

    minimize(ToyProblem(), algorithm, ("n_gen", 8), seed=4, callback=check)
    assert len(checked) == 7
    assert np.max(np.abs(np.concatenate(checked))) > 0.1


def test_parent_config_horizon(monkeypatch):
    from LFProp.Optimize.common.launcher import build_problem_from_config
    from LFProp.Optimize.common.problem import ProblemOutputs

    monkeypatch.setattr(ProblemOutputs, "_calibrate_reference_blade", lambda self: None)
    problem = build_problem_from_config("optimization_ffd_parent_config.toml")
    assert problem.ffd.displacement_mode == "parent"
    assert problem.ffd.displacement_steps == 100
    assert problem.ffd.allow_radial_movement
    assert problem.dim == problem.shape_dim == 810
    assert problem.r_tip_index is None
    np.testing.assert_allclose(problem.ffd.bounds[:, 1], 0.3)


def test_total_mode_remains_default_and_parent_geometry_is_reproducible():
    from LFProp.geometry import load_propeller_geometry
    from LFProp.Optimize.deformative import FFDBox

    geometry = load_propeller_geometry("Data/APC Dicts/10x7E.pkl")
    total = FFDBox(geometry)
    assert total.displacement_mode == "total"
    np.testing.assert_allclose(total.bounds[:, 1], 0.003)
    incremental = FFDBox(geometry, displacement_mode="parent", displacement_steps=10)
    design = np.full(incremental.dim, 0.004)
    first = incremental.deform(design)
    incremental.deform(-design)
    second = incremental.deform(design)
    for key in ("chord", "twist", "sweep", "rake", "airfoils"):
        np.testing.assert_array_equal(first[key], second[key])
