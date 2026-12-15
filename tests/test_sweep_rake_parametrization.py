"""Optional offset layer preserves legacy designs and survives reconstruction."""

import numpy as np
import pytest
import torch

from LFProp.Analyze.environment import Environment
from LFProp.Analyze.simulation import Simulation
from LFProp.Optimize.common import sweep_rake
from LFProp.Optimize.common.plotting import build_optimized_blade_section_mesh_numpy
from LFProp.Optimize.common.problem import ProblemOutputs


class GAN:
    latent_dim = 4
    noise_dim = 0
    bounds = (-3.0, 3.0)
    n_points = 193

    def get_airfoil(self, codes, noise=None):
        x = np.linspace(0, 1, 97)
        half = 0.05 * np.sin(np.pi * x)
        profile = np.concatenate(
            [np.column_stack([x, half])[::-1], np.column_stack([x, -half])[1:]]
        )
        return np.repeat(profile[None], len(codes), axis=0)


def problem(options=None, **kwargs):
    return ProblemOutputs(
        environment=Environment(),
        simulation=Simulation(1, 16, "cpu"),
        rpm=7000,
        gan=GAN(),
        min_thrust=1.0,
        material_strength=100.0,
        r_hub=0.01,
        r_tip=0.1,
        n_sections=8,
        parametrization_kwargs=options,
        **kwargs,
    )


def test_legacy_and_disabled_vectors_and_geometry_are_identical():
    old, disabled = problem(), problem({"sweep_rake": None})
    np.testing.assert_array_equal(old.bounds, disabled.bounds)
    x = old.bounds.mean(dim=0)
    a, b = old.generate_blade_dicts(x)[0], disabled.generate_blade_dicts(x)[0]
    for key in ["r", "chord", "twist", "sweep", "rake", "airfoils"]:
        np.testing.assert_array_equal(a[key], b[key])
    assert "sweep_rake" not in b["metadata"]


@pytest.mark.parametrize("mode", ["parametric", "apc_continuous"])
@pytest.mark.parametrize("thickness", [False, True])
def test_controls_are_after_native_shape_before_radius_and_survive_thickness(
    thickness, mode
):
    options = {"sweep_rake": {}}
    if mode == "apc_continuous":
        options.update(
            chord_minimum_turning_point=-1.0,
            chord_turning_fraction_floor=0.055,
            chord_turning_coordinate_exponent=4.0,
            chord_root_blend_end_fraction=0.2,
        )
    if thickness:
        options["thickness_parametrization"] = "bounded_bernstein_exponential"
    base_options = sweep_rake.base_options(options)
    native = problem(base_options, parametrization=mode, r_tip_bounds=(0.08, 0.12))
    enabled = problem(options, parametrization=mode, r_tip_bounds=(0.08, 0.12))
    assert enabled.dim == native.dim + 10
    assert enabled.r_tip_index == native.r_tip_index + 10
    x = enabled.bounds.mean(dim=0).cpu().numpy()
    controls = np.r_[np.full(5, 0.02), np.full(5, -0.03)]
    x[-11:-1] = controls
    x[-1] = 0.11
    blade = enabled.generate_blade_dicts(torch.tensor(x))[0]
    native_x = np.r_[x[:-11], x[-1]]
    baseline = native.generate_blade_dicts(native_x)[0]
    np.testing.assert_allclose(blade["airfoils"], baseline["airfoils"])
    theta = np.radians(blade["twist"])
    np.testing.assert_allclose(
        blade["sweep"] - 0.5 * blade["chord"] * np.cos(theta), 0.11 * 0.02
    )
    np.testing.assert_allclose(
        blade["rake"] - 0.5 * blade["chord"] * np.sin(theta), -0.11 * 0.03
    )
    assert (
        blade["metadata"]["sweep_rake"]["sweep_controls_over_radius"]
        == controls[:5].tolist()
    )
    if mode == "parametric":
        return  # This legacy family has no analytic chord/twist sampling metadata.
    # Oversampling must not reset offsets to the original mid-chord axis.
    xx, yy, zz = build_optimized_blade_section_mesh_numpy(
        blade, airfoil_points=16, span_interpolation_factor=3
    )
    centered = sweep_rake.apply(blade, np.zeros(10))
    x0, y0, z0 = build_optimized_blade_section_mesh_numpy(
        centered, airfoil_points=16, span_interpolation_factor=3
    )
    np.testing.assert_allclose(xx - x0, -0.11 * 0.02)
    np.testing.assert_allclose(zz - z0, -0.11 * 0.03)
    np.testing.assert_array_equal(yy, y0)


def test_offset_layer_runs_after_native_generation_for_ffd_and_apc(monkeypatch):
    from LFProp.Optimize.common import problem as module

    for mode in ["ffd", "apc_continuous", "area_spline"]:
        instance = object.__new__(ProblemOutputs)
        instance.parametrization = mode
        instance.parametrization_kwargs = {"sweep_rake": {}}
        instance.shape_dim = 12
        seen = []

        def generate(self, parameters, rpm, radius):
            seen.append(parameters.copy())
            return dict(
                r=np.array([0.0, 0.01, 0.1]),
                chord=np.full(3, 0.02),
                twist=np.zeros(3),
                sweep=np.ones(3),
                rake=np.ones(3),
                hub_radius=0.01,
                tip_radius=0.1,
                metadata={},
            )

        monkeypatch.setattr(
            module.ProblemOutputs, "_generate_base_blade_dict", generate
        )
        blade = instance._generate_blade_dict(np.r_[1.0, 2.0, np.zeros(10)], 7000, 0.1)
        np.testing.assert_array_equal(seen[0], [1.0, 2.0])
        np.testing.assert_allclose(blade["sweep"], 0.01)
        np.testing.assert_allclose(blade["rake"], 0.0)


@pytest.mark.parametrize(
    "config",
    [
        False,
        {"family": "unknown"},
        {"oops": 1},
        {"sweep_bounds": [1, -1]},
        {"rake_bounds": [0, np.nan]},
    ],
)
def test_invalid_config_rejected(config):
    with pytest.raises(ValueError):
        sweep_rake.parameter_bounds({"sweep_rake": config})


def test_ffd_configuration_and_reconstruction(monkeypatch):
    import tomllib
    from pathlib import Path

    from LFProp.Optimize.common.launcher import _build_configured_problem

    monkeypatch.setattr(ProblemOutputs, "_calibrate_reference_blade", lambda self: None)
    with Path("optimization_ffd_config.toml").open("rb") as handle:
        config = tomllib.load(handle)
    native = _build_configured_problem(config, Path.cwd())
    config["problem"]["parametrization_kwargs"]["sweep_rake"] = {}
    enabled = _build_configured_problem(config, Path.cwd())
    assert enabled.dim == native.dim + 10
    x = enabled.bounds.mean(dim=0).cpu().numpy()
    # FFD configuration has no optimized radius; all ten controls are last.
    assert enabled.r_tip_index is None
    x[-10:] = np.r_[np.full(5, 0.02), np.full(5, -0.01)]
    shapes, rpms, tips = enabled.decode_design_variables(x)
    blade = enabled._generate_blade_dict(shapes[0], rpms[0], tips[0])
    theta = np.radians(blade["twist"])
    np.testing.assert_allclose(
        blade["sweep"] - 0.5 * blade["chord"] * np.cos(theta),
        0.02 * blade["tip_radius"],
    )
    np.testing.assert_allclose(
        blade["rake"] - 0.5 * blade["chord"] * np.sin(theta),
        -0.01 * blade["tip_radius"],
    )


def test_nonconstant_controls_endpoints_hub_extension_and_scaling():
    controls = np.linspace(-0.06, 0.09, 10)
    r = np.array([0.0, 0.01, 0.055, 0.1])
    sweep, rake = sweep_rake.offsets(r, np.zeros(4), np.zeros(4), controls, 0.01, 0.1)
    np.testing.assert_allclose(sweep[:2], 0.1 * controls[0])
    np.testing.assert_allclose(rake[:2], 0.1 * controls[5])
    assert sweep[-1] == pytest.approx(0.1 * controls[4])
    assert rake[-1] == pytest.approx(0.1 * controls[9])
    np.testing.assert_allclose(sweep[2], 0.1 * np.mean(controls[:5]))
    scaled = sweep_rake.offsets(2 * r, np.zeros(4), np.zeros(4), controls, 0.02, 0.2)
    np.testing.assert_allclose(scaled, 2 * np.array([sweep, rake]))
