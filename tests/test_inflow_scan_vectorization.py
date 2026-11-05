"""Compare accelerated root scans with scalar section physics."""

import aerosandbox as asb
import numpy as np
import pytest

from LFProp.Analyze import Environment, NeuralFoilConfig, SectionCorrectionConfig
from LFProp.Analyze.section import SectionForces


def section(theta=35.0, speed=0.0, corrections=None):
    value = SectionForces(
        asb.Airfoil("naca4412"),
        r=0.07,
        dr=0.005,
        chord=0.02,
        theta=np.radians(theta),
        environment=Environment(),
        omega=700.0,
        tip_radius=0.1,
        hub_radius=0.01,
        n_blades=2,
        neuralfoil_config=NeuralFoilConfig(model_size="small"),
        correction_config=corrections,
    )
    value.re, value.ma, value.v_inf = 120000.0, 0.15, speed
    return value


@pytest.mark.parametrize("theta", [-25.0, 0.0, 35.0])
@pytest.mark.parametrize("speed", [0.0, 10.0])
def test_scan_grid_matches_scalar_physics_and_selected_roots(theta, speed, monkeypatch):
    value = section(theta, speed)
    grid = np.unique(np.r_[np.linspace(-1.56, 1.56, 361), -1e-12, 1e-12])
    with np.errstate(divide="ignore", invalid="ignore"):
        scalar = np.asarray([value._safe_residual(phi) for phi in grid])
        actual = value._inflow_scan_residuals(grid)
    np.testing.assert_array_equal(np.isfinite(actual), np.isfinite(scalar))
    finite = np.isfinite(scalar)
    np.testing.assert_allclose(actual[finite], scalar[finite], rtol=1e-12, atol=1e-12)
    accelerated_roots = value._candidate_inflow_roots()
    monkeypatch.setattr(
        value,
        "_inflow_scan_residuals",
        lambda values: np.asarray([value._safe_residual(phi) for phi in values]),
    )
    scalar_roots = value._candidate_inflow_roots()
    np.testing.assert_allclose(accelerated_roots, scalar_roots, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize(
    "corrections",
    [
        SectionCorrectionConfig(rotational_augmentation=True),
        SectionCorrectionConfig(compressibility=True),
        SectionCorrectionConfig(radial_flow_correction=True),
    ],
)
def test_optional_corrections_preserve_scalar_scan(corrections):
    value = section(corrections=corrections)
    value.radial_velocity = 3.0
    grid = np.linspace(0.01, 1.5, 50)
    expected = np.asarray([value._safe_residual(phi) for phi in grid])
    np.testing.assert_array_equal(value._inflow_scan_residuals(grid), expected)


def test_custom_residual_is_honored(monkeypatch):
    value = section()
    grid = np.linspace(-1.0, 1.0, 11)
    monkeypatch.setattr(value, "residual_function", lambda phi: phi**3 - 0.1)
    expected = np.asarray([value._safe_residual(phi) for phi in grid])
    np.testing.assert_array_equal(value._inflow_scan_residuals(grid), expected)
