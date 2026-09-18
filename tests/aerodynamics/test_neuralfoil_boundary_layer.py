from __future__ import annotations

from types import SimpleNamespace

import aerosandbox as asb
import numpy as np
import pandas as pd
import pytest

from FastBEMT import Environment, NeuralFoilConfig
from FastBEMT.Aerodynamics.BEMT import BEMT, SOLUTION_COLUMNS
from FastBEMT.Aerodynamics.Section import (
    NEURALFOIL_CF_STATIONS,
    NEURALFOIL_TE_X_OVER_C,
    BoundaryLayerSideState,
    BoundaryLayerState,
    SectionForces,
    SectionSolution,
    derive_trailing_edge_skin_friction,
)


def _section(
    *,
    chord: float = 0.2,
    config: NeuralFoilConfig | None = None,
) -> SectionForces:
    return SectionForces(
        airfoil=asb.Airfoil("naca0012"),
        r=0.5,
        dr=0.05,
        chord=chord,
        theta=np.radians(15.0),
        environment=Environment(),
        omega=100.0,
        tip_radius=1.0,
        hub_radius=0.1,
        n_blades=2,
        neuralfoil_config=config,
    )


def _side_state(seed: float) -> BoundaryLayerSideState:
    return BoundaryLayerSideState(
        momentum_thickness=seed,
        displacement_thickness=2.0 * seed,
        shape_factor=1.5 + seed,
        edge_velocity_ratio=0.9 + seed,
        skin_friction_coefficient=0.004 + seed,
        transition_x_over_c=0.2 + seed,
    )


def _boundary_layer_state() -> BoundaryLayerState:
    return BoundaryLayerState(
        upper=_side_state(0.001),
        lower=_side_state(0.002),
        analysis_confidence=0.95,
    )


def test_neuralfoil_config_preserves_defaults_and_validates_values() -> None:
    assert NeuralFoilConfig() == NeuralFoilConfig(
        model_size="xxxlarge",
        n_crit=9.0,
        xtr_upper=1.0,
        xtr_lower=1.0,
    )

    with pytest.raises(ValueError, match="model_size"):
        NeuralFoilConfig(model_size="")
    with pytest.raises(ValueError, match="n_crit"):
        NeuralFoilConfig(n_crit=0.0)
    with pytest.raises(ValueError, match="xtr_upper"):
        NeuralFoilConfig(xtr_upper=1.01)
    with pytest.raises(ValueError, match="xtr_lower"):
        NeuralFoilConfig(xtr_lower=np.nan)


def test_skin_friction_fit_differentiates_quadratics_at_final_station() -> None:
    x = (np.asarray(NEURALFOIL_CF_STATIONS, dtype=float) + 0.5) / 32.0
    theta = 0.001 + 0.002 * x + 0.003 * x**2
    log_edge_speed = 0.1 - 0.05 * x + 0.02 * x**2
    shape_factor = 1.7
    expected = 2.0 * (
        0.002
        + 0.006 * NEURALFOIL_TE_X_OVER_C
        + (shape_factor + 2.0) * theta[-1] * (-0.05 + 0.04 * NEURALFOIL_TE_X_OVER_C)
    )

    actual = derive_trailing_edge_skin_friction(
        theta,
        np.exp(log_edge_speed),
        shape_factor,
    )

    assert actual == pytest.approx(expected, rel=1.0e-12, abs=1.0e-12)


def test_skin_friction_retains_negative_values_and_rejects_bad_profiles() -> None:
    theta = np.full(5, 0.01)
    decreasing_edge_speed = np.exp(-np.arange(5, dtype=float))

    result = derive_trailing_edge_skin_friction(
        theta,
        decreasing_edge_speed,
        shape_factor=2.0,
    )

    assert result < 0.0
    assert np.isnan(
        derive_trailing_edge_skin_friction(
            theta,
            np.array([1.0, 1.0, 0.0, 1.0, 1.0]),
            shape_factor=2.0,
        )
    )
    with pytest.raises(ValueError, match="5 trailing-edge stations"):
        derive_trailing_edge_skin_friction(
            theta[:-1],
            decreasing_edge_speed,
            shape_factor=2.0,
        )


def test_exact_boundary_layer_query_forwards_config_and_converts_units(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = NeuralFoilConfig(
        model_size="large",
        n_crit=7.5,
        xtr_upper=0.1,
        xtr_lower=0.2,
    )
    section = _section(chord=0.25, config=config)
    calls: list[dict[str, object]] = []
    theta_upper = np.linspace(0.0020, 0.0024, 5)
    theta_lower = np.linspace(0.0010, 0.0012, 5)
    edge_upper = np.linspace(1.1, 1.0, 5)
    edge_lower = -np.linspace(0.8, 0.9, 5)

    def fake_neuralfoil_query(
        airfoil: asb.Airfoil,
        **kwargs: object,
    ) -> dict[str, np.ndarray]:
        del airfoil
        calls.append(kwargs)
        output = {
            "analysis_confidence": np.array([0.97]),
            "Top_Xtr": np.array([0.1]),
            "Bot_Xtr": np.array([0.2]),
            "upper_bl_H_31": np.array([1.6]),
            "lower_bl_H_31": np.array([1.8]),
        }
        for offset, station in enumerate(NEURALFOIL_CF_STATIONS):
            output[f"upper_bl_theta_{station}"] = np.array([theta_upper[offset]])
            output[f"lower_bl_theta_{station}"] = np.array([theta_lower[offset]])
            output[f"upper_bl_ue/vinf_{station}"] = np.array([edge_upper[offset]])
            output[f"lower_bl_ue/vinf_{station}"] = np.array([edge_lower[offset]])
        return output

    monkeypatch.setattr(
        asb.Airfoil,
        "get_aero_from_neuralfoil",
        fake_neuralfoil_query,
    )

    state = section.boundary_layer_characteristics(
        alpha=4.0,
        reynolds_number=123_456.0,
        mach_number=0.12,
    )

    assert calls == [
        {
            "alpha": 4.0,
            "Re": 123_456.0,
            "mach": 0.12,
            "n_crit": 7.5,
            "xtr_upper": 0.1,
            "xtr_lower": 0.2,
            "model_size": "large",
        }
    ]
    assert state.upper.momentum_thickness == pytest.approx(
        theta_upper[-1] * section.chord
    )
    assert state.upper.displacement_thickness == pytest.approx(
        1.6 * theta_upper[-1] * section.chord
    )
    assert state.lower.momentum_thickness == pytest.approx(
        theta_lower[-1] * section.chord
    )
    assert state.lower.edge_velocity_ratio == pytest.approx(-edge_lower[-1])
    assert state.lower.skin_friction_coefficient == pytest.approx(
        derive_trailing_edge_skin_friction(
            theta_lower,
            -edge_lower,
            1.8,
        )
    )
    assert state.analysis_confidence == pytest.approx(0.97)
    assert section.boundary_layer_state is state


def test_solve_queries_boundary_layer_at_converged_reynolds_and_mach(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    section = _section(chord=0.15)
    relative_velocity = 42.0
    boundary_layer = _boundary_layer_state()
    captured: list[tuple[float, float, float]] = []

    monkeypatch.setattr(
        "FastBEMT.Aerodynamics.Section.scipy.optimize.root_scalar",
        lambda *args, **kwargs: SimpleNamespace(converged=True, root=0.2),
    )
    monkeypatch.setattr(
        section,
        "section_parameters",
        lambda phi: (
            3.5,
            0.5,
            0.01,
            0.9,
            1.2,
            0.03,
            relative_velocity,
            0.45,
            0.08,
            8.0,
            40.0,
        ),
    )

    def capture_boundary_layer(
        alpha: float,
        reynolds_number: float,
        mach_number: float,
    ) -> BoundaryLayerState:
        captured.append((alpha, reynolds_number, mach_number))
        return boundary_layer

    monkeypatch.setattr(
        section,
        "boundary_layer_characteristics",
        capture_boundary_layer,
    )

    solution = section.solve(v_inf=5.0)
    expected_re = (
        section.environment.rho
        * relative_velocity
        * section.chord
        / section.environment.mu
    )
    expected_mach = relative_velocity / section.environment.a_inf

    assert captured == [pytest.approx((3.5, expected_re, expected_mach), rel=1.0e-12)]
    assert solution.reynolds_number == pytest.approx(expected_re)
    assert solution.mach_number == pytest.approx(expected_mach)
    assert solution.boundary_layer is boundary_layer


def test_bemt_row_maps_all_boundary_layer_fields() -> None:
    boundary_layer = _boundary_layer_state()
    solution = SectionSolution(
        inflow_angle=0.2,
        section_thrust=1.0,
        section_torque=2.0,
        angle_of_attack=3.0,
        induced_velocity=4.0,
        tangential_induction_factor=5.0,
        normal_force_coefficient=6.0,
        tangential_force_coefficient=7.0,
        prandtl_loss_factor=8.0,
        relative_velocity=9.0,
        reynolds_number=10.0,
        mach_number=11.0,
        boundary_layer=boundary_layer,
    )
    section = SimpleNamespace(solve=lambda *args, **kwargs: solution)
    bemt = object.__new__(BEMT)
    bemt.propeller = SimpleNamespace(
        geometry={
            "r": np.array([0.1]),
            "dr": np.array([0.01]),
            "chord": np.array([0.02]),
            "twist": np.array([12.0]),
        }
    )

    row = bemt._solve_section(section, 0, 0.0, None)
    mapped = dict(zip(SOLUTION_COLUMNS, row, strict=True))

    assert len(row) == len(SOLUTION_COLUMNS)
    assert mapped["upper_momentum_thickness"] == (
        boundary_layer.upper.momentum_thickness
    )
    assert mapped["lower_displacement_thickness"] == (
        boundary_layer.lower.displacement_thickness
    )
    assert mapped["upper_shape_factor"] == boundary_layer.upper.shape_factor
    assert mapped["lower_edge_velocity_ratio"] == (
        boundary_layer.lower.edge_velocity_ratio
    )
    assert mapped["upper_skin_friction_coefficient"] == (
        boundary_layer.upper.skin_friction_coefficient
    )
    assert mapped["lower_transition_x_over_c"] == (
        boundary_layer.lower.transition_x_over_c
    )
    assert mapped["neuralfoil_analysis_confidence"] == (
        boundary_layer.analysis_confidence
    )
    assert len(bemt._empty_section_row(0)) == len(SOLUTION_COLUMNS)


def test_bemt_passes_one_shared_config_to_sections(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = NeuralFoilConfig(xtr_upper=0.05, xtr_lower=0.1)
    propeller = SimpleNamespace(
        environment=Environment(),
        geometry={
            "tip_radius": 1.0,
            "hub_radius": 0.1,
            "airfoils": [
                asb.Airfoil("naca0012").coordinates,
            ],
            "r": np.array([0.5]),
            "dr": np.array([0.1]),
            "chord": np.array([0.2]),
            "twist": np.array([10.0]),
        },
        aerodynamic_section_mask=np.array([True]),
        n_blades=2,
        n_sections=1,
    )
    monkeypatch.setattr(
        BEMT,
        "_solve",
        lambda self: pd.DataFrame(columns=SOLUTION_COLUMNS),
    )
    monkeypatch.setattr(
        BEMT,
        "_integrate_performance",
        lambda self: pd.DataFrame(),
    )

    bemt = BEMT(
        propeller,
        rpm=7000.0,
        v_inf=0.0,
        neuralfoil_config=config,
    )
    sections = bemt._build_sections(7000.0)

    assert bemt.neuralfoil_config is config
    assert len(sections) == 1
    assert sections[0][1].neuralfoil_config is config
