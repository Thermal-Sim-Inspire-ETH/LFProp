"""Pressure reuse and Mach-independent inference retain the reference physics."""

from dataclasses import replace
from unittest.mock import patch

import aerosandbox as asb
import neuralfoil as nf
import numpy as np
import pytest

from evaluate_blade_dataset import snapshot
from LFProp import Propeller
from LFProp.Analyze import BEMT, BEMTAerodynamicCache, NeuralFoilConfig
from LFProp.Analyze._aerodynamic_cache import SectionAerodynamicCache
from LFProp.Analyze._structural_pressure import surface_pressure_batch
from LFProp.Analyze.enriched import _quadrature
from LFProp.Analyze.stress import BladeStressCalculator


@pytest.mark.parametrize("mach", [0.0, 0.5, 0.95, 1.2])
def test_split_inference_matches_all_reference_fields_at_every_mach(mach):
    coordinates = asb.Airfoil("naca4412").coordinates
    angle = 0.17
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )
    coordinates = coordinates @ rotation.T * 1.3 + [0.2, -0.04]
    cache = SectionAerodynamicCache(coordinates)
    args = dict(
        alpha=np.linspace(-180.0, 180.0, 121),
        Re=2e5,
        mach=mach,
        model_size="small",
        n_crit=6.0,
        xtr_upper=0.8,
        xtr_lower=0.7,
    )
    expected = asb.Airfoil(coordinates=coordinates).get_aero_from_neuralfoil(**args)
    actual = cache.query(**args)
    assert expected.keys() == actual.keys()
    for key in expected:
        np.testing.assert_allclose(
            actual[key], expected[key], rtol=1e-10, atol=1e-11, err_msg=key
        )


def test_raw_cache_reuses_mach_but_separates_reynolds_model_and_transition():
    cache = SectionAerodynamicCache(asb.Airfoil("naca2412").coordinates)
    args = dict(
        alpha=np.linspace(-20.0, 40.0, 121), Re=1e5, mach=0.2, model_size="small"
    )
    with patch.object(
        nf, "get_aero_from_kulfan_parameters", wraps=nf.get_aero_from_kulfan_parameters
    ) as query:
        first = cache.query(**args)
        second = cache.query(**{**args, "mach": 0.6})
        assert query.call_count == 1
        assert not np.array_equal(first["CL"], second["CL"])
        for change in [
            dict(Re=2e5),
            dict(model_size="medium"),
            dict(n_crit=6.0),
            dict(xtr_upper=0.7),
            dict(xtr_lower=0.8),
        ]:
            cache.query(**{**args, **change})
        assert query.call_count == 6
        # Returned data cannot mutate a stored prediction.
        first["upper_bl_ue/vinf_0"][:] = 99
        third = cache.query(**args)
        assert not np.any(third["upper_bl_ue/vinf_0"] == 99)
        for index in range(12):
            cache.query(**{**args, "Re": 3e5 + index * 1000})
        assert len(cache._incompressible_cache) == 8
        cache.clear_tables()
        assert not cache._incompressible_cache


def test_other_dependency_versions_use_public_evaluator(monkeypatch):
    cache = SectionAerodynamicCache(asb.Airfoil("naca0012").coordinates)
    monkeypatch.setattr(asb, "__version__", "future-version")
    monkeypatch.setattr(
        cache,
        "_incompressible_prediction",
        lambda *args, **kwargs: pytest.fail("Unsupported adapter version"),
    )
    assert np.isfinite(
        cache.query(
            alpha=np.linspace(-20, 40, 121), Re=1e5, mach=0.2, model_size="small"
        )["CL"]
    ).all()


def test_pressure_reuses_saved_states_and_invalidates_changed_inputs():
    propeller = Propeller.from_file("Data/APC Dicts/10x7E.pkl")
    bemt = BEMT(
        propeller,
        rpm=7000.0,
        J=[0.0, 0.3],
        aerodynamic_cache=BEMTAerodynamicCache("cpu"),
        neuralfoil_config=NeuralFoilConfig(model_size="small"),
    )
    cases = [(bemt, float(rpm), float(speed)) for rpm, speed in bemt.operating_points]
    calculator = BladeStressCalculator(propeller)
    with patch.object(
        asb.Airfoil,
        "get_aero_from_neuralfoil",
        side_effect=AssertionError("Unexpected pressure inference"),
    ):
        actual = surface_pressure_batch(calculator, cases)
    with patch.object(bemt, "boundary_layer_output", return_value=None):
        expected = surface_pressure_batch(calculator, cases)
    for x, y in zip(actual, expected, strict=True):
        np.testing.assert_allclose(x, y, rtol=1e-10, atol=1e-8, equal_nan=True)
    station = int(np.flatnonzero(propeller.aerodynamic_section_mask)[0])
    rpm, speed = bemt.operating_points[0]
    state = bemt.solution_for(rpm, speed).iloc[station].copy()
    assert bemt.boundary_layer_output(rpm, speed, station, state) is not None
    state.angle_of_attack_deg += 1
    assert bemt.boundary_layer_output(rpm, speed, station, state) is None
    state = bemt.solution_for(rpm, speed).iloc[station].copy()
    original = bemt.neuralfoil_config
    bemt.neuralfoil_config = replace(original, n_crit=6.0)
    assert bemt.boundary_layer_output(rpm, speed, station, state) is None
    bemt.neuralfoil_config = original
    saved = propeller.geometry["airfoils"][station].copy()
    propeller.geometry["airfoils"][station] *= 1.01
    assert bemt.boundary_layer_output(rpm, speed, station, state) is None
    propeller.geometry["airfoils"][station] = saved
    key = next(iter(bemt._boundary_layer_outputs))
    del bemt._boundary_layer_outputs[key]
    original_query = asb.Airfoil.get_aero_from_neuralfoil
    calls = []

    def query(airfoil, **kwargs):
        calls.append(kwargs)
        return original_query(airfoil, **kwargs)

    with patch.object(asb.Airfoil, "get_aero_from_neuralfoil", query):
        repaired = surface_pressure_batch(calculator, cases)
    assert len(calls) == 1
    for x, y in zip(repaired, expected, strict=True):
        np.testing.assert_allclose(x, y, rtol=1e-10, atol=1e-8, equal_nan=True)
    assert "_boundary_layer_outputs" not in snapshot(bemt)["state"]


def test_shared_quadrature_is_exact_and_immutable():
    a, b = _quadrature(6)
    x, y = np.polynomial.legendre.leggauss(6)
    np.testing.assert_array_equal(a, x)
    np.testing.assert_array_equal(b, y)
    with pytest.raises(ValueError):
        a[0] = 0
