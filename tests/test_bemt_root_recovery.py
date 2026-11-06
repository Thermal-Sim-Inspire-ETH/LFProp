from types import SimpleNamespace
from unittest.mock import Mock, patch

import aerosandbox as asb
import numpy as np
import pytest
import torch

from LFProp.Analyze.aeroacoustics.bpm_components import lbl, tbl
from LFProp.Analyze.aerodynamics import BEMT, SOLUTION_COLUMNS
from LFProp.Analyze.environment import Environment
from LFProp.Analyze.section import SectionForces


def section():
    value = SectionForces(
        asb.Airfoil("naca0012"),
        r=0.07,
        dr=0.005,
        chord=0.02,
        theta=0.4,
        environment=Environment(),
        omega=700,
        tip_radius=0.1,
        hub_radius=0.01,
        n_blades=2,
    )
    value.re = 100000.0
    value.ma = 0.1
    return value


@pytest.mark.parametrize("vectorized", [False, True])
def test_failed_sections_do_not_stop_remaining_sections(vectorized):
    solver = BEMT.__new__(BEMT)
    solver.propeller = SimpleNamespace(
        n_sections=4,
        geometry={
            "r": np.arange(4) * 0.02 + 0.02,
            "dr": np.full(4, 0.02),
            "chord": np.full(4, 0.01),
            "twist": np.full(4, 10.0),
        },
    )
    solver.vectorized_root = vectorized
    solver._vectorized_inflow_roots = Mock(
        return_value={0: None, 1: 0.2, 2: None, 3: 0.3}
    )

    def solved(s, index, *args, **kwargs):
        if index in (0, 2):
            raise RuntimeError("BEMT inflow root solve failed")
        row = solver._empty_section_row(index)
        row[4:] = [index + 1.0] * (len(SOLUTION_COLUMNS) - 4)
        return row

    solver._solve_section = Mock(side_effect=solved)
    with pytest.warns(RuntimeWarning, match="retaining NaN") as warnings:
        frame = solver._solve_operating_point(list(enumerate([object()] * 4)), 0.0)
    assert len(warnings) == 2
    assert [call.args[1] for call in solver._solve_section.call_args_list] == (
        [1, 3] if vectorized else [0, 1, 2, 3]
    )
    assert np.isnan(frame.loc[[0, 2], list(SOLUTION_COLUMNS[4:])]).all().all()
    assert np.isfinite(frame.loc[[1, 3], list(SOLUTION_COLUMNS[4:])]).all().all()


def test_newton_equivalent_physical_root_is_wrapped():
    s = section()
    s.section_parameters = lambda phi: (*([0.0] * 9), np.tan(phi), 1.0)
    s._initial_phi_bracket = Mock(return_value=[0.1, 0.5])
    s._physical_phi_bounds = Mock(return_value=(0.01, 1.5))
    s.residual_function = Mock(return_value=0.0)
    with patch(
        "LFProp.Analyze.section.scipy.optimize.root_scalar",
        side_effect=[
            ValueError("no sign change"),
            SimpleNamespace(root=0.3 + 4 * np.pi, converged=True),
        ],
    ):
        assert s._fallback_inflow_root(None) == pytest.approx(0.3)


@pytest.mark.parametrize(
    "root,residual", [(np.radians(3410.559), 0.0), (0.3, 0.1), (float("nan"), 0.0)]
)
def test_unphysical_or_nonroot_newton_results_are_rejected(root, residual):
    s = section()
    s._initial_phi_bracket = Mock(return_value=[0.1, 0.5])
    s._physical_phi_bounds = Mock(return_value=(0.01, 1.5))
    s.residual_function = Mock(return_value=residual)
    with patch(
        "LFProp.Analyze.section.scipy.optimize.root_scalar",
        side_effect=[
            ValueError("no sign change"),
            SimpleNamespace(root=root, converged=True),
        ],
    ):
        with pytest.raises(RuntimeError, match="physical root"):
            s._fallback_inflow_root(None)


def test_scalar_root_failure_does_not_substitute_a_guessed_angle():
    s = section()
    s._select_inflow_root = Mock(side_effect=RuntimeError("failed"))
    with pytest.raises(RuntimeError, match="failed"):
        s.solve(0.0, prev_phi=0.3)


def test_section_physics_is_periodic_in_pitch_and_inflow():
    s = section()
    s.airfoil_coefficients = Mock(return_value=(0.6, 0.03, 0.0))
    expected = s.section_parameters(0.2)
    expected_residual = s.residual_function(0.2)
    for turns in [-3, -1, 1, 4]:
        s.theta = 0.4 + turns * 2 * np.pi
        np.testing.assert_allclose(
            s.section_parameters(0.2 + turns * 2 * np.pi),
            expected,
            rtol=1e-10,
            atol=1e-10,
        )
        assert s.residual_function(0.2 + turns * 2 * np.pi) == pytest.approx(
            expected_residual
        )


def test_warm_start_bracket_and_continuation_are_periodic():
    s = section()
    s.residual_function = lambda phi: phi - 0.2
    np.testing.assert_allclose(
        s._initial_phi_bracket(0.2), s._initial_phi_bracket(0.2 + 6 * np.pi)
    )
    assert s._nearest_inflow_root([0.2, 0.7], 0.65 + 4 * np.pi) == 0.7


def test_bpm_angle_correlations_are_360_periodic():
    a = torch.tensor([4.5], dtype=torch.float64)
    re = torch.tensor([1e5], dtype=torch.float64)
    m = torch.tensor([0.2], dtype=torch.float64)
    for fn, args in [
        (tbl.st2, (m,)),
        (tbl.delta_k1, (re / 100,)),
        (tbl.k2, (re, m)),
        (lbl.st_peak_prime, (re,)),
    ]:
        torch.testing.assert_close(fn(*args, a), fn(*args, a + 720))
    for fn in (lbl.re_c0, lbl.g3):
        torch.testing.assert_close(fn(a), fn(a - 1080))


def test_full_bemt_is_unchanged_by_complete_pitch_revolutions():
    from pathlib import Path

    from LFProp import Propeller
    from LFProp.Analyze import Simulation
    from LFProp.geometry import load_propeller_geometry

    geometry = load_propeller_geometry(
        Path(__file__).resolve().parents[1] / "Data" / "10x7E.pkl"
    )
    torch.set_num_threads(2)
    original = BEMT(
        Propeller(
            geometry,
            simulation=Simulation(
                revolutions=1, timesteps_per_revolution=8, device="cpu"
            ),
        ),
        rpm=7000.0,
        v_inf=0.0,
    )
    geometry["twist"] = np.asarray(geometry["twist"]) + 720.0
    shifted = BEMT(
        Propeller(
            geometry,
            simulation=Simulation(
                revolutions=1, timesteps_per_revolution=8, device="cpu"
            ),
        ),
        rpm=7000.0,
        v_inf=0.0,
    )
    columns = [c for c in SOLUTION_COLUMNS if c != "twist"]
    np.testing.assert_allclose(
        original.solution_data[columns],
        shifted.solution_data[columns],
        rtol=1e-7,
        atol=1e-8,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        original.performance, shifted.performance, rtol=1e-7, atol=1e-8, equal_nan=True
    )


@pytest.mark.parametrize("component", ["tbl", "lbl", "teb", "ti", "tv"])
def test_bpm_component_spectra_are_periodic(component):
    import inspect

    from LFProp.Analyze.aeroacoustics import bpm_components

    module = getattr(bpm_components, component)
    fn = getattr(module, f"compute_{component}_noise")

    def vector(value):
        return torch.full((3,), value, dtype=torch.float64)

    base = torch.ones((1, 3, 2, 1), dtype=torch.float64)
    values = dict(
        frequencies=torch.tensor([100.0, 1000.0], dtype=torch.float64),
        r=torch.tensor([0.03, 0.06, 0.1], dtype=torch.float64),
        dr=vector(0.02),
        chord=vector(0.02),
        alpha=vector(5.0),
        psi=vector(5.0),
        u=vector(68.6),
        re_c=vector(1e5),
        m=vector(0.2),
        delta_p=vector(0.0001),
        delta_s=vector(0.0002),
        rho=torch.tensor(1.225, dtype=torch.float64),
        a_inf=torch.tensor(343.0, dtype=torch.float64),
        base_val_te=base,
        base_val_low=base,
        base_val_le=base,
        turbulence_length_scale=1.0,
        turbulence_intensity=0.01,
    )
    args = {k: values[k] for k in inspect.signature(fn).parameters}
    expected = fn(**args)
    for angle in ("alpha", "psi"):
        if angle in args:
            shifted = {**args, angle: args[angle] + 720.0}
            torch.testing.assert_close(fn(**shifted), expected)


@pytest.mark.parametrize("degrees", [False, True])
@pytest.mark.parametrize("backend", ["numpy32", "numpy64", "torch32", "torch64"])
def test_canonical_angles_preserve_exact_input_bits(degrees, backend):
    from LFProp.Analyze.angles import wrap_degrees, wrap_radians

    half = 180.0 if degrees else np.pi
    values = [-half, -0.1234567, -0.0, 0.0, 0.1234567, half * 0.9]
    fn = wrap_degrees if degrees else wrap_radians
    if backend.startswith("numpy"):
        angle = np.asarray(
            values, dtype=np.float32 if backend.endswith("32") else np.float64
        )
        actual = fn(angle)
        assert actual.dtype == angle.dtype
        assert actual.tobytes() == angle.tobytes()
    else:
        angle = torch.tensor(
            values, dtype=torch.float32 if backend.endswith("32") else torch.float64
        )
        actual = fn(angle)
        assert actual.dtype == angle.dtype
        assert actual.numpy().tobytes() == angle.numpy().tobytes()


def test_valid_near_zero_root_is_not_rejected_by_the_scan_margin():
    s = section()
    s.section_parameters = lambda phi: (*([0.0] * 9), np.tan(phi), 1.0)
    s._initial_phi_bracket = Mock(return_value=[np.radians(0.1), np.radians(89.9)])
    s._physical_phi_bounds = Mock(return_value=(np.radians(0.1), np.radians(89.9)))
    root = np.radians(0.008064)
    s.residual_function = Mock(return_value=1e-10)
    with patch(
        "LFProp.Analyze.section.scipy.optimize.root_scalar",
        side_effect=[
            ValueError("no bracket"),
            SimpleNamespace(root=root, converged=True),
        ],
    ):
        assert s._fallback_inflow_root(None) == root


def test_converged_root_can_cross_the_signed_scan_interval():
    s = section()
    s.section_parameters = lambda phi: (*([0.0] * 9), np.tan(phi), 1.0)
    s._initial_phi_bracket = Mock(return_value=[0.01, 1.5])
    s._physical_phi_bounds = Mock(return_value=(0.01, 1.5))
    s.residual_function = Mock(return_value=1e-10)
    with patch(
        "LFProp.Analyze.section.scipy.optimize.root_scalar",
        side_effect=[
            ValueError("no bracket"),
            SimpleNamespace(root=-0.2, converged=True),
        ],
    ):
        assert s._fallback_inflow_root(None) == -0.2


def test_polar_cache_rounds_mach_to_two_decimals():
    s = section()

    def query(**kwargs):
        values = np.zeros_like(kwargs["alpha"])
        return dict(CL=values, CD=values, CM=values, analysis_confidence=values)

    s._query_neuralfoil = Mock(side_effect=query)
    a = s._coefficient_table(100000.0, 0.5041)
    assert s._coefficient_table(100000.0, 0.5049) is a
    b = s._coefficient_table(100000.0, 0.5051)
    assert b is not a
    s._coefficient_table(100000.0, 0.4949)
    assert [call.kwargs["mach"] for call in s._query_neuralfoil.call_args_list] == [
        0.50,
        0.51,
        0.49,
    ]
    assert s._query_neuralfoil.call_count == 3


@pytest.mark.parametrize(
    "axial,tangential", [(0.2, -1.0), (0.8, 1.0), (float("nan"), 1.0)]
)
def test_fallback_rejects_inconsistent_velocity_triangle(axial, tangential):
    s = section()
    s._initial_phi_bracket = Mock(return_value=[0.1, 0.5])
    s.residual_function = Mock(return_value=0.0)
    s.section_parameters = lambda phi: (*([0.0] * 9), axial, tangential)
    with patch(
        "LFProp.Analyze.section.scipy.optimize.root_scalar",
        return_value=SimpleNamespace(root=0.2, converged=True),
    ):
        with pytest.raises(RuntimeError, match="physical root"):
            s._fallback_inflow_root(None)


@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("nearest", [0.08, -0.04, 1e-5])
def test_root_selection_checks_closer_roots_on_both_sides(fast, nearest):
    s = section()
    s.fast_root = fast
    s.section_parameters = lambda phi: (*([0.0] * 9), np.tan(phi), 1.0)
    s.residual_function = lambda phi: (phi - nearest) * (phi - 0.15) * (phi - 0.2)
    s._coefficient_table = Mock(
        return_value=SimpleNamespace(alpha=np.array([-20.0, 40.0]))
    )
    s._candidate_inflow_roots = Mock(return_value=[0.15, 0.2])
    s._fixed_point_inflow_root = Mock(return_value=0.2)
    # Neither confidence nor fixed-point attractiveness ranks physical roots.
    s._inflow_root_confidence = Mock(side_effect=AssertionError("confidence ranking"))
    s._fixed_point_slope = Mock(side_effect=AssertionError("stability ranking"))
    assert s._select_inflow_root(0.2) == pytest.approx(nearest, abs=1e-10)
