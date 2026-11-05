from types import SimpleNamespace
from unittest.mock import Mock

import aerosandbox as asb
import numpy as np
import pytest

from LFProp.Analyze.environment import Environment
from LFProp.Analyze.section import SectionForces


def constant_section(cl):
    s = SectionForces(
        asb.Airfoil("naca0012"),
        r=0.07,
        dr=0.005,
        chord=0.02,
        theta=0.4,
        environment=Environment(),
        omega=700.0,
        tip_radius=0.1,
        hub_radius=0.01,
        n_blades=2,
    )
    s.airfoil_coefficients = Mock(return_value=(cl, 0.01, 0.0))
    s._inflow_root_confidence = Mock(return_value=1.0)
    return s


@pytest.mark.parametrize("cl", [0.5, -0.5])
@pytest.mark.parametrize("speed", [0.0, 5.0, 20.0])
def test_signed_axial_and_angular_momentum_balance(cl, speed):
    s = constant_section(cl)
    result = s.solve(speed, calculate_boundary_layer=False)
    va = speed + result.induced_velocity
    vt = s.omega * s.r * (1 - result.tangential_induction_factor)
    factor = (
        4
        * np.pi
        * s.environment.rho
        * result.prandtl_loss_factor
        * s.r
        * s.dr
        * abs(va)
    )
    assert result.section_thrust == pytest.approx(
        factor * (va - speed), rel=2e-5, abs=1e-10
    )
    assert result.section_torque == pytest.approx(
        factor * s.r * (s.omega * s.r - vt), rel=2e-5, abs=1e-10
    )
    assert np.arctan2(va, vt) == pytest.approx(result.inflow_angle, abs=1e-6)
    if speed == 0:
        assert np.sign(result.inflow_angle) == np.sign(cl)
        assert np.sign(result.section_thrust) == np.sign(cl)


@pytest.mark.parametrize("speed", [0.0, 10.0])
@pytest.mark.parametrize("phi", [0.01, 0.2, 1.2])
def test_positive_flow_induction_preserves_the_original_formula(speed, phi):
    s = constant_section(0.5)
    s.v_inf = speed
    s.re = 1e5
    s.ma = 0.1
    state = s.section_parameters(phi)
    F = s.prandtl_loss(phi)
    cn = 0.5 * np.cos(phi) - 0.01 * np.sin(phi)
    ct = 0.5 * np.sin(phi) + 0.01 * np.cos(phi)
    denominator = 4 * F * np.sin(phi) * np.cos(phi)
    ka = s.sigma * cn / denominator
    kt = s.sigma * ct / denominator
    assert state[4] == s.omega * s.r * ka / (1 + kt)
    assert state[5] == kt / (1 + kt)


def test_vectorized_and_scalar_reverse_flow_preserve_momentum(monkeypatch):
    from pathlib import Path

    import torch

    from LFProp import Propeller
    from LFProp.Analyze import BEMT, Simulation
    from LFProp.geometry import load_propeller_geometry

    torch.set_num_threads(2)
    from LFProp.Analyze.section import _CoefficientTable

    def table(self, *args, **kwargs):
        alpha = np.linspace(-20.0, 40.0, 121)
        return _CoefficientTable(
            alpha=alpha,
            lift_coefficient=np.full_like(alpha, -0.5),
            drag_coefficient=np.full_like(alpha, 0.01),
            pitching_moment_coefficient=np.zeros_like(alpha),
            analysis_confidence=np.ones_like(alpha),
        )

    monkeypatch.setattr(SectionForces, "_coefficient_table", table)
    geometry = load_propeller_geometry(
        Path(__file__).resolve().parents[1] / "Data" / "10x7E.pkl"
    )
    outputs = []
    for vectorized in [False, True]:
        p = Propeller(
            geometry,
            simulation=Simulation(
                revolutions=1, timesteps_per_revolution=8, device="cpu"
            ),
        )
        b = BEMT(
            p,
            rpm=7000.0,
            v_inf=0.0,
            collective_deg=0.0,
            vectorized_root=vectorized,
            calculate_boundary_layer=False,
        )
        f = b.solution_data.loc[(7000.0, 0.0)].loc[p.aerodynamic_section_mask]
        assert np.isfinite(
            f[
                [
                    "inflow_angle_deg",
                    "induced_velocity",
                    "tangential_induction_factor",
                    "section_thrust",
                    "section_torque",
                ]
            ].to_numpy()
        ).all()
        assert (f.inflow_angle_deg < 0).all()
        va = f.induced_velocity.to_numpy()
        vt = (
            (7000.0 * 2 * np.pi / 60)
            * f.r.to_numpy()
            * (1 - f.tangential_induction_factor.to_numpy())
        )
        factor = (
            4
            * np.pi
            * p.environment.rho
            * f.prandtl_loss_factor
            * f.r
            * f.dr
            * np.abs(va)
        )
        np.testing.assert_allclose(f.section_thrust, factor * va, rtol=2e-5, atol=1e-8)
        np.testing.assert_allclose(
            f.section_torque,
            factor * f.r * ((7000.0 * 2 * np.pi / 60) * f.r - vt),
            rtol=2e-5,
            atol=1e-8,
        )
        outputs.append(f)
    np.testing.assert_allclose(
        outputs[0].inflow_angle_deg, outputs[1].inflow_angle_deg, rtol=2e-5, atol=1e-5
    )


def test_search_recovers_a_root_below_the_initial_scan_margin():
    s = constant_section(-0.5)
    root = np.radians(-0.005)
    s._physical_phi_bounds = Mock(return_value=(np.radians(0.1), np.radians(89.9)))
    s.residual_function = lambda phi: phi - root
    s.section_parameters = lambda phi: (*([0.0] * 9), np.tan(phi), 1.0)
    s._coefficient_table = Mock(
        return_value=SimpleNamespace(alpha=np.array([-20.0, 40.0]))
    )
    roots = s._candidate_inflow_roots()
    assert roots == pytest.approx([root], abs=1e-10)


def test_sign_change_across_a_pole_is_not_accepted_as_a_root():
    s = constant_section(0.5)
    s.residual_function = lambda phi: 1.0 / (phi - 0.3)
    assert s._scan_inflow_grid(np.array([0.2, 0.4])) == []
