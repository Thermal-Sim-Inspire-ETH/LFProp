"""Geometry stays unchanged unless a trailing-edge modification is explicit."""

from unittest.mock import patch

import numpy as np
import pytest
import torch

from LFProp.geometry import (
    load_propeller_geometry,
    normalize_propeller_geometry,
    set_airfoil_trailing_edge_thickness,
)


@pytest.mark.parametrize("initial_gap", [0.0, 0.0026, 0.04])
def test_profile_has_two_percent_te_preserving_camber_and_le(initial_gap):
    x = np.array([1.0, 0.96, 0.5, 0.0])
    camber = 0.04 * x * (1 - x) + 0.005 * x
    half_thickness = 0.1 * np.sqrt(x) * (1 - x) + initial_gap / 2 * x
    upper = np.column_stack((x, camber + half_thickness))
    lower = np.column_stack((x[-2::-1], (camber - half_thickness)[-2::-1]))
    profile = np.concatenate((upper, lower))
    original = profile.copy()
    result = set_airfoil_trailing_edge_thickness(profile)
    assert result[0, 1] - result[-1, 1] == pytest.approx(0.02)
    np.testing.assert_array_equal(result[:, 0], profile[:, 0])
    np.testing.assert_array_equal(result[3], profile[3])
    np.testing.assert_allclose(
        (result[:3, 1] + result[-1:-4:-1, 1]) / 2, camber[:3], atol=1e-16
    )
    np.testing.assert_array_equal(profile, original)
    np.testing.assert_allclose(set_airfoil_trailing_edge_thickness(result), result)


def test_reference_normalization_preserves_original_profiles():
    geometry = load_propeller_geometry("Data/APC Dicts/10x7E.pkl")
    original = np.asarray(geometry["airfoils"]).copy()
    normalized = normalize_propeller_geometry(geometry)
    airfoils = np.asarray(normalized["airfoils"])
    np.testing.assert_array_equal(airfoils, original)
    np.testing.assert_array_equal(geometry["airfoils"], original)
    np.testing.assert_allclose(
        normalize_propeller_geometry(normalized)["airfoils"], airfoils
    )


def test_optimizer_ffd_exports_same_geometry_as_propeller(monkeypatch):
    from LFProp import Propeller
    from LFProp.Optimize.common.launcher import build_problem_from_config
    from LFProp.Optimize.common.problem import ProblemOutputs

    monkeypatch.setattr(ProblemOutputs, "_calibrate_reference_blade", lambda self: None)
    problem = build_problem_from_config("optimization_ffd_config.toml")
    parameters = np.zeros(problem.shape_dim)
    parameters[0] = 0.0001
    blade = problem._generate_blade_dict(parameters, 7000.0, 0.127)
    expected = problem.ffd.deform(
        parameters,
        tip_radius=None if problem.ffd.allow_radial_movement else 0.127,
        n_blades=problem.n_blades,
    )
    airfoils = np.asarray(blade["airfoils"])
    np.testing.assert_array_equal(airfoils, expected["airfoils"])
    propeller = Propeller(blade)
    np.testing.assert_allclose(propeller.geometry["airfoils"], airfoils)


def test_bpm_bluntness_uses_physical_gap_from_geometry():
    from LFProp.Analyze.aeroacoustics.bpm_components import teb

    chord = torch.tensor([0.02, 0.04], dtype=torch.float64)
    profile = set_airfoil_trailing_edge_thickness(
        np.array([[1.0, 0.0], [0.5, 0.1], [0.0, 0.0], [0.5, -0.1], [1.0, 0.0]])
    )
    physical_gap = chord * float(profile[0, 1] - profile[-1, 1])
    with patch.object(teb, "st", wraps=teb.st) as strouhal:
        power = teb.compute_teb_noise(
            frequencies=torch.tensor([1000.0, 2000.0], dtype=torch.float64),
            chord=chord,
            u=torch.tensor([30.0, 40.0], dtype=torch.float64),
            m=torch.tensor([0.1, 0.12], dtype=torch.float64),
            delta_p=torch.tensor([0.001, 0.002], dtype=torch.float64),
            delta_s=torch.tensor([0.0015, 0.0025], dtype=torch.float64),
            psi=torch.tensor([5.0, 8.0], dtype=torch.float64),
            base_val_te=torch.ones((1, 2, 1, 1), dtype=torch.float64),
        )
    torch.testing.assert_close(strouhal.call_args.args[1], physical_gap)
    assert torch.isfinite(power).all()
    assert (power > 0).all()


def test_generative_assembly_preserves_generated_te():
    from LFProp.Optimize.generative.geometry_generation import assemble_blade_dict

    class Generator:
        latent_dim = 1
        noise_dim = 0

        def get_airfoil(self, latent, noise):
            profile = np.array(
                [
                    [1.0, 0.0],
                    [0.96, 0.01],
                    [0.5, 0.1],
                    [0.0, 0.0],
                    [0.5, -0.1],
                    [0.96, -0.01],
                    [1.0, 0.0],
                ]
            )
            return np.repeat(profile[None], len(latent), axis=0)

    blade = assemble_blade_dict(
        np.zeros(2),
        radii=np.array([0.01, 0.02, 0.03, 0.04]),
        chord=np.full(4, 0.02),
        twist=np.full(4, 20.0),
        gan=Generator(),
        r_hub=0.01,
        r_tip=0.05,
        n_airfoils=2,
    )
    profiles = blade["airfoils"][1:]
    np.testing.assert_array_equal(profiles[:, 0, 1] - profiles[:, -1, 1], 0.0)


def test_te_blend_is_local_and_reaches_target():
    x = np.linspace(0.0, 1.0, 1001)
    upper = np.column_stack((x[::-1], (0.08 * np.sqrt(x) * (1 - x))[::-1]))
    lower = np.column_stack((x[1:], -0.08 * np.sqrt(x[1:]) * (1 - x[1:])))
    profile = np.concatenate((upper, lower))
    result = set_airfoil_trailing_edge_thickness(profile)
    np.testing.assert_array_equal(
        result[profile[:, 0] <= 0.95], profile[profile[:, 0] <= 0.95]
    )
    assert result[0, 1] - result[-1, 1] == pytest.approx(0.02)
    # The correction starts with zero slope and curvature at 95% chord.
    delta = result[:1001, 1] - profile[:1001, 1]
    assert abs(delta[49] - delta[50]) < 1e-6
    np.testing.assert_allclose(
        set_airfoil_trailing_edge_thickness(result), result, atol=1e-16
    )
