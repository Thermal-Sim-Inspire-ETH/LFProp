"""Polar batching retains operating-state bins, configuration and solver physics."""

from unittest.mock import patch

import aerosandbox as asb
import numpy as np

from LFProp import Propeller
from LFProp.Analyze import BEMT, BEMTAerodynamicCache, Environment, NeuralFoilConfig
from LFProp.Analyze._aerodynamic_cache import SectionAerodynamicCache
from LFProp.Analyze.section import SectionForces


def test_batched_polars_match_individual_queries_and_only_fill_missing_bins():
    coordinates = asb.Airfoil("naca4412").coordinates
    prepared = SectionAerodynamicCache(coordinates)
    section = SectionForces(
        prepared.airfoil,
        r=0.07,
        dr=0.005,
        chord=0.02,
        theta=0.4,
        environment=Environment(),
        omega=700.0,
        tip_radius=0.1,
        hub_radius=0.01,
        n_blades=2,
        aerodynamic_cache=prepared,
        neuralfoil_config=NeuralFoilConfig(
            model_size="small", n_crit=6.0, xtr_upper=0.8, xtr_lower=0.9
        ),
    )
    states = [
        (100123.0, 0.5041),
        (100123.0, 0.5049),
        (120876.0, 0.5051),
        (140123.0, 0.4949),
    ]
    with patch.object(
        section, "_query_neuralfoil", wraps=section._query_neuralfoil
    ) as query:
        section._preload_coefficient_tables(states)
        assert query.call_count == 1
        assert query.call_args.kwargs["alpha"].shape == (363,)
        np.testing.assert_array_equal(
            query.call_args.kwargs["mach"], np.repeat([0.50, 0.51, 0.49], 121)
        )
        assert len(section._tables) == 3
        for state in states:
            table = section._coefficient_table(*state)
            key = section._coefficient_table_key(*state)
            raw = prepared.query(
                alpha=table.alpha,
                Re=key[0],
                mach=key[1],
                model_size="small",
                n_crit=6.0,
                xtr_upper=0.8,
                xtr_lower=0.9,
            )
            for name, values in [
                ("CL", table.lift_coefficient),
                ("CD", table.drag_coefficient),
                ("CM", table.pitching_moment_coefficient),
                ("analysis_confidence", table.analysis_confidence),
            ]:
                np.testing.assert_allclose(values, raw[name], rtol=1e-11, atol=1e-12)
        section._preload_coefficient_tables(states)
        assert query.call_count == 1
        section._preload_coefficient_tables(states + [(160000.0, 0.6)])
        assert query.call_count == 2
    tables = list(section._tables.values())
    assert not np.shares_memory(tables[0].lift_coefficient, tables[1].lift_coefficient)


def test_multi_condition_batch_matches_unbatched_bemt():
    propeller = Propeller.from_file("Data/APC Dicts/10x7E.pkl")
    kwargs = dict(
        rpm=7000.0,
        J=[0.0, 0.3, 0.6],
        calculate_boundary_layer=True,
        aerodynamic_cache=BEMTAerodynamicCache("cpu"),
        neuralfoil_config=NeuralFoilConfig(model_size="small"),
    )
    with patch.object(BEMT, "_preload_operating_polars", lambda *args: None):
        baseline = BEMT(propeller, **kwargs)
    batched = BEMT(propeller, **kwargs)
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
