"""End-to-end checks for the merged analysis and optimization repository."""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest

from FastBEMT import BEMT, Environment, Propeller, Simulation
from FastBEMT.Utils import load_propeller_geometry
from LFProp import ProblemOutputs

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def test_analysis_and_optimization_packages_share_one_checkout() -> None:
    assert REPOSITORY_ROOT in Path(inspect.getfile(BEMT)).resolve().parents
    assert REPOSITORY_ROOT in Path(inspect.getfile(ProblemOutputs)).resolve().parents


def test_reference_propeller_runs_through_bemt() -> None:
    geometry = load_propeller_geometry(REPOSITORY_ROOT / "Data" / "10x7E.pkl")
    propeller = Propeller(
        geometry,
        Environment(),
        Simulation(
            revolutions=1,
            timesteps_per_revolution=20,
            device="cpu",
        ),
    )

    performance = BEMT(propeller, rpm=7000.0, v_inf=0.0).performance_for()

    assert performance.thrust == pytest.approx(7.9864, rel=1e-3)
    assert performance.figure_of_merit == pytest.approx(0.6273, rel=1e-3)
