"""Check aerodynamic cache correctness across changing queries and geometries."""

import copy

import aerosandbox as asb
import numpy as np
import pytest

from LFProp import Propeller
from LFProp.Analyze import BEMT, BEMTAerodynamicCache, NeuralFoilConfig
from LFProp.Analyze._aerodynamic_cache import SectionAerodynamicCache


@pytest.mark.parametrize("alpha", [7.0, np.array([-3.0, 5.0, 12.0])])
def test_prepared_airfoil_preserves_normalization_and_all_neuralfoil_outputs(alpha):
    coordinates = asb.Airfoil("naca4412").coordinates
    angle = 0.19
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )
    coordinates = 1.7 * coordinates @ rotation.T + [0.2, -0.13]
    airfoil = asb.Airfoil(coordinates=coordinates)
    cache = SectionAerodynamicCache(coordinates)
    for reynolds in (100000.0, 210000.0):
        inputs = dict(
            alpha=alpha,
            Re=reynolds,
            mach=0.13,
            model_size="small",
            n_crit=6.0,
            xtr_upper=0.8,
            xtr_lower=0.9,
        )
        expected = airfoil.get_aero_from_neuralfoil(**inputs)
        actual = cache.query(**inputs)
        assert actual.keys() == expected.keys()
        for key in expected:
            np.testing.assert_array_equal(actual[key], expected[key], err_msg=key)


def test_rpm_trials_reuse_queries_and_clear_without_changing_results(monkeypatch):
    propeller = Propeller.from_file("Data/APC Dicts/10x7E.pkl")
    cache = BEMTAerodynamicCache()
    config = NeuralFoilConfig(model_size="small")
    query_count = 0
    original = SectionAerodynamicCache.query

    def counted(self, **kwargs):
        nonlocal query_count
        query_count += 1
        return original(self, **kwargs)

    monkeypatch.setattr(SectionAerodynamicCache, "query", counted)

    def solve(rpm, aerodynamic_cache=None, neuralfoil_config=config):
        return BEMT(
            propeller,
            rpm=rpm,
            J=[0.0, 0.3, 0.6],
            calculate_boundary_layer=False,
            neuralfoil_config=neuralfoil_config,
            aerodynamic_cache=aerodynamic_cache,
        )

    solve(6500.0, cache)
    first_count = query_count
    query_count = 0
    reused = solve(6501.0, cache)
    reused_count = query_count
    assert 0 <= reused_count < first_count
    query_count = 0
    fresh = solve(6501.0)
    fresh_count = query_count
    assert reused_count < fresh_count
    np.testing.assert_array_equal(reused.solution_data, fresh.solution_data)
    np.testing.assert_array_equal(reused.performance, fresh.performance)

    cache.clear_tables()
    query_count = 0
    cleared = solve(6501.0, cache)
    assert query_count == fresh_count
    np.testing.assert_array_equal(cleared.solution_data, fresh.solution_data)

    # Different transition settings must never reuse the old coefficients.
    changed_config = NeuralFoilConfig(model_size="small", n_crit=4.0)
    changed = solve(6501.0, cache, changed_config)
    reference = solve(6501.0, neuralfoil_config=changed_config)
    np.testing.assert_array_equal(changed.solution_data, reference.solution_data)
    assert not np.array_equal(changed.performance, fresh.performance)


def test_changed_geometry_invalidates_both_airfoil_fit_and_polar_tables():
    propeller = Propeller.from_file("Data/APC Dicts/10x7E.pkl")
    cache = BEMTAerodynamicCache()
    settings = dict(
        rpm=7000.0,
        J=0.3,
        calculate_boundary_layer=False,
        neuralfoil_config=NeuralFoilConfig(model_size="small"),
    )
    original = BEMT(propeller, aerodynamic_cache=cache, **settings)
    geometry = copy.deepcopy(propeller.geometry)
    geometry["airfoils"][25][10, 1] += 0.003
    edited_propeller = Propeller(geometry)
    reused = BEMT(edited_propeller, aerodynamic_cache=cache, **settings)
    fresh = BEMT(edited_propeller, **settings)
    np.testing.assert_array_equal(reused.solution_data, fresh.solution_data)
    np.testing.assert_array_equal(reused.performance, fresh.performance)
    assert not np.array_equal(reused.performance, original.performance)


def test_warm_multicondition_solve_does_not_create_polar_workers(monkeypatch):
    propeller = Propeller.from_file("Data/APC Dicts/10x7E.pkl")
    cache = BEMTAerodynamicCache()
    settings = dict(
        rpm=7000.0,
        J=[0.0, 0.3, 0.6],
        calculate_boundary_layer=False,
        polar_workers=4,
        neuralfoil_config=NeuralFoilConfig(model_size="small"),
        aerodynamic_cache=cache,
    )
    cold = BEMT(propeller, **settings)

    def unexpected_pool(*args, **kwargs):
        raise AssertionError("A fully cached polar lookup must not create workers.")

    monkeypatch.setattr(
        "LFProp.Analyze.aerodynamics.ThreadPoolExecutor", unexpected_pool
    )
    warm = BEMT(propeller, **settings)
    np.testing.assert_array_equal(warm.solution_data, cold.solution_data)
    np.testing.assert_array_equal(warm.performance, cold.performance)
