from __future__ import annotations

from unittest.mock import patch

import numpy as np

from LFProp.Optimize.generative.geometry_generation import assemble_blade_dict
from LFProp.Optimize.common.problem import ProblemOutputs


class _FakeGan:
    latent_dim = 1
    noise_dim = 0

    def get_airfoil(
        self,
        latent: np.ndarray,
        noise: np.ndarray | None = None,
    ) -> np.ndarray:
        del noise
        profile = np.array(
            [[1.0, 0.0], [0.5, 0.1], [0.0, 0.0], [0.5, -0.1]],
            dtype=float,
        )
        return np.repeat(profile[np.newaxis, :, :], latent.shape[0], axis=0)


def test_assembler_preserves_parametrization_owned_curves() -> None:
    radii = np.linspace(0.0, 0.099, 8)
    chord = np.linspace(0.02, 0.001, radii.size)
    twist = np.linspace(30.0, 5.0, radii.size)

    blade = assemble_blade_dict(
        np.array([0.25, 0.75]),
        radii=radii,
        chord=chord,
        twist=twist,
        gan=_FakeGan(),
        r_hub=0.0,
        r_tip=0.1,
        n_airfoils=2,
    )

    assert isinstance(blade, dict)
    np.testing.assert_array_equal(blade["r"], radii)
    np.testing.assert_array_equal(blade["chord"], chord)
    np.testing.assert_array_equal(blade["twist"], twist)


def test_apc_continuous_does_not_use_another_parametrization() -> None:
    problem = object.__new__(ProblemOutputs)
    problem.parametrization = "apc_continuous"
    problem.parametrization_kwargs = {
        "chord_root": 0.01677416,
        "chord_log_q_shape_bias": [0.0] * 8,
        "chord_minimum_turning_point": -1.0,
        "chord_turning_fraction_floor": 0.055,
        "chord_turning_coordinate_exponent": 4.0,
        "chord_root_blend_end_fraction": 0.2,
        "twist_parametrization": "peak_tail",
    }
    problem.gan = _FakeGan()
    problem.n_airfoils = 2
    problem.airfoil_interpolation = "coordinates"
    problem.n_sections = 16
    problem.n_blades = 2
    problem.r_hub = 0.0

    chord_parameters = np.concatenate((np.zeros(8), [0.4, 1.0]))
    twist_parameters = np.array([35.0, 8.0, 0.15, 2.0])
    shape = np.concatenate(([0.25, 0.75], chord_parameters, twist_parameters))

    with patch(
        "LFProp.Optimize.common.problem.generate_blade_dict",
        side_effect=AssertionError("generic parametrization dispatcher was used"),
    ):
        blade = problem._generate_blade_dict(shape, rpm=7000.0, tip_radius=0.1)

    assert blade["metadata"]["geometry"]["parametrization"] == "apc_continuous"
    assert blade["metadata"]["chord"]["evaluation"] == "direct_at_radial_stations"
    assert blade["metadata"]["twist"]["evaluation"] == "direct_at_radial_stations"
    assert np.all(np.isfinite(blade["chord"]))
    assert np.all(np.isfinite(blade["twist"]))
