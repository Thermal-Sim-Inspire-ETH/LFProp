"""Exact-state batches preserve geometry corrections and partial-section results."""

from unittest.mock import patch

import aerosandbox as asb
import numpy as np
import pytest

from LFProp import Propeller
from LFProp.Analyze import BEMT, NeuralFoilConfig
from LFProp.Analyze._aerodynamic_cache import SectionAerodynamicCache


def test_distinct_geometry_batch_preserves_every_neuralfoil_field():
    caches = []
    for index, name in enumerate(["naca0012", "naca4412", "naca2412"]):
        angle = 0.1 * index
        rotation = np.array(
            [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        )
        coordinates = asb.Airfoil(name).coordinates @ rotation.T * (1 + 0.2 * index) + [
            0.1 * index,
            -0.03 * index,
        ]
        caches.append(SectionAerodynamicCache(coordinates))
    inputs = dict(
        alpha=np.array([-4.0, 7.0, 25.0]),
        Re=np.array([8e4, 2e5, 4e5]),
        mach=np.array([0.1, 0.4, 0.8]),
    )
    config = dict(model_size="small", n_crit=6.0, xtr_upper=0.7, xtr_lower=0.9)
    actual = SectionAerodynamicCache.query_batch(caches, **inputs, **config)
    for index, cache in enumerate(caches):
        expected = cache.query(
            **{name: value[index] for name, value in inputs.items()}, **config
        )
        assert actual.keys() == expected.keys()
        for name in expected:
            np.testing.assert_allclose(
                actual[name][index],
                expected[name],
                rtol=1e-10,
                atol=1e-11,
                err_msg=name,
            )


@pytest.mark.parametrize("failed_section", [False, True])
def test_boundary_batch_preserves_solution_and_nan_sections(failed_section):
    propeller = Propeller.from_file("Data/APC Dicts/10x7E.pkl")
    original = BEMT._vectorized_inflow_roots

    def roots(self, *args):
        result = original(self, *args)
        if failed_section:
            result[next(iter(result))] = None
        return result

    kwargs = dict(
        rpm=7000.0, J=[0.0, 0.3], neuralfoil_config=NeuralFoilConfig(model_size="small")
    )
    with patch.object(BEMT, "_vectorized_inflow_roots", roots):
        with patch.object(BEMT, "_preload_boundary_layers", lambda *args: None):
            baseline = BEMT(propeller, **kwargs)
        with patch.object(
            SectionAerodynamicCache,
            "query_batch",
            wraps=SectionAerodynamicCache.query_batch,
        ) as query:
            batched = BEMT(propeller, **kwargs)
            assert query.call_count == 2
    np.testing.assert_allclose(
        batched.solution_data,
        baseline.solution_data,
        rtol=1e-8,
        atol=1e-9,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        batched.performance, baseline.performance, rtol=1e-9, atol=1e-10
    )
    if failed_section:
        assert (
            batched.solution_data.inflow_angle_deg.isna().sum()
            == baseline.solution_data.inflow_angle_deg.isna().sum()
        )
