"""Reuse exact solved roots only for matching BEMT inputs and operating points."""

from unittest.mock import patch

import numpy as np

from evaluate_blade_dataset import snapshot
from LFProp import Propeller
from LFProp.Analyze import BEMT, BEMTAerodynamicCache, NeuralFoilConfig


def test_final_bemt_reuses_matching_roots_and_invalidates_changed_inputs():
    propeller = Propeller.from_file("Data/APC Dicts/10x7E.pkl")
    cache = BEMTAerodynamicCache()
    settings = dict(
        rpm=7000.0,
        neuralfoil_config=NeuralFoilConfig(model_size="small"),
        aerodynamic_cache=cache,
    )
    calls = []
    original = BEMT._vectorized_inflow_roots

    def counted(self, *args):
        calls.append(1)
        return original(self, *args)

    with patch.object(BEMT, "_vectorized_inflow_roots", counted):
        source = BEMT(
            propeller, J=[0.0, 0.3, 0.6], calculate_boundary_layer=False, **settings
        )
        expected = BEMT(propeller, J=0.3, **settings)
        before = len(calls)
        actual = BEMT(propeller, J=0.3, _load_solution=source, **settings)
        assert len(calls) == before
        np.testing.assert_array_equal(actual.solution_data, expected.solution_data)
        np.testing.assert_array_equal(actual.performance, expected.performance)
        assert "_inflow_roots" not in snapshot(actual)["state"]
        BEMT(propeller, J=0.31, _load_solution=source, **settings)
        assert len(calls) == before + 1
        changed_twist = propeller.geometry["twist"].copy()
        changed_twist[10] += 1.0
        propeller.geometry["twist"] = changed_twist
        BEMT(propeller, J=0.3, _load_solution=source, **settings)
        assert len(calls) == before + 2


def test_scalar_bemt_uses_original_solve_path_when_no_roots_were_stored():
    propeller = Propeller.from_file("Data/APC Dicts/10x7E.pkl")
    config = NeuralFoilConfig(model_size="small")
    settings = dict(rpm=7000.0, J=0.3, vectorized_root=False, neuralfoil_config=config)
    source = BEMT(propeller, calculate_boundary_layer=False, **settings)
    actual = BEMT(propeller, _load_solution=source, **settings)
    expected = BEMT(propeller, **settings)
    np.testing.assert_array_equal(actual.solution_data, expected.solution_data)
