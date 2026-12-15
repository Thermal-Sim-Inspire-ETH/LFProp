import numpy as np
import pytest

from LFProp.Optimize.generative.design_space import generate_bounds
from LFProp.Optimize.generative.thickness import (
    FAMILY,
    LEGACY_FAMILY,
    parameter_bounds,
    scale_airfoils,
    thickness_ratio,
)


def test_thickness_law_endpoints_positivity_and_inner_peak():
    s = np.linspace(0, 1, 1001)
    for shoulder in [0.03, 0.2, 0.55]:
        p = [0.044, 0.13, 4.0, 1.5, shoulder]
        y = thickness_ratio(s, p)
        np.testing.assert_allclose(y[[0, -1]], p[:2], atol=1e-12)
        assert np.all(y > 0)
        assert y.min() >= min(p[0], p[1], p[4]) - 1e-14
        assert y.max() <= max(p[0], p[1], p[4]) + 1e-14
    assert y.max() > 0.2


def test_scaling_reaches_target_and_preserves_resampled_camber():
    x = 0.5 * (1 - np.cos(np.linspace(0, np.pi, 97)))
    camber = 0.03 * 4 * x * (1 - x)
    half = 0.06 * np.sin(np.pi * x)
    original = np.concatenate(
        [
            np.column_stack([x, camber + half])[::-1],
            np.column_stack([x, camber - half])[1:],
        ]
    )
    result = scale_airfoils(np.array([original, original]), [0.3, 0.05])
    for profile, target in zip(result, [0.3, 0.05]):
        upper = profile[:97, 1][::-1]
        lower = np.r_[profile[96, 1], profile[97:, 1]]
        np.testing.assert_allclose((upper + lower) / 2, camber, atol=1e-14)
        np.testing.assert_allclose((upper - lower).max(), target, atol=1e-14)
        assert np.all(np.linalg.norm(np.diff(profile, axis=0), axis=1) > 0)


@pytest.mark.parametrize(
    "mode", ["parametric", "nurbs", "area_spline", "apc_bezier", "apc_continuous"]
)
def test_five_parameters_append_without_changing_existing_bounds(mode):
    base = generate_bounds(mode, 4)
    options = {"thickness_parametrization": FAMILY}
    bounds = generate_bounds(mode, 4, **options)
    np.testing.assert_array_equal(bounds[:-5], base)
    np.testing.assert_array_equal(bounds[-5:], parameter_bounds(options))


def test_invalid_thickness_options_fail():
    with pytest.raises(ValueError):
        parameter_bounds({"thickness_q_bounds": [-2, 10]})
    with pytest.raises(ValueError):
        thickness_ratio([0.0, 1.0], [0.3, 0.1, 0.0, 1.0, 0.0])


def test_direct_generator_batch_scales_after_interpolation():
    from LFProp.Optimize.generative.geometry_generation import generate_blade_dict

    class GAN:
        latent_dim = 4
        noise_dim = 0

        def get_airfoil(self, codes, noise=None):
            x = np.linspace(0, 1, 97)
            half = 0.05 * np.sin(np.pi * x)
            profile = np.concatenate(
                [np.column_stack([x, half])[::-1], np.column_stack([x, -half])[1:]]
            )
            return np.repeat(profile[None], len(codes), axis=0)

    options = {"thickness_parametrization": FAMILY}
    bounds = generate_bounds("parametric", 4, **options)
    designs = np.repeat(bounds.mean(axis=1)[None], 2, axis=0)
    designs[:, -5:] = [[0.3, 0.1, 8, 1.2, 0.2], [0.2, 0.05, 10, 1, 0.4]]
    blades = generate_blade_dict(
        designs,
        parametrization="parametric",
        gan=GAN(),
        r_hub=0.01,
        r_tip=0.1,
        n_sections=8,
        parametrization_kwargs=options,
    )
    for blade, design in zip(blades, designs):
        s = (blade["r"] - 0.01) / 0.09
        profiles = blade["airfoils"]
        actual = [
            (p[:97, 1][::-1] - np.r_[p[96, 1], p[97:, 1]]).max() for p in profiles
        ]
        np.testing.assert_allclose(actual, thickness_ratio(s, design[-5:]), atol=1e-12)


def test_convex_hull_guarantee_at_all_domain_corners_and_random_samples():
    from itertools import product

    from scipy.stats import qmc

    bounds = parameter_bounds({})
    points = list(product(*bounds))
    random = qmc.scale(
        qmc.LatinHypercube(d=5, seed=42).random(10_000), bounds[:, 0], bounds[:, 1]
    )
    points.extend(random)
    s = np.linspace(0, 1, 257)
    for parameters in points:
        y = thickness_ratio(s, parameters)
        controls = np.asarray(parameters)[[0, 1, 4]]
        assert y.min() >= controls.min() - 1e-14
        assert y.max() <= controls.max() + 1e-14
        np.testing.assert_allclose(y[[0, -1]], parameters[:2], atol=1e-12)


def test_legacy_vectors_require_explicit_family_and_keep_original_geometry():
    s = np.linspace(0, 1, 101)
    parameters = [0.3, 0.1, 10.0, 1.0, 15.0]
    old = thickness_ratio(s, parameters, family=LEGACY_FAMILY)
    w = (np.exp(-10 * s) - np.exp(-10)) / (1 - np.exp(-10))
    np.testing.assert_allclose(old, 0.1 * (1 - w) + 0.3 * (1 + 15 * s) * w, atol=1e-14)
    bounds = parameter_bounds({"thickness_parametrization": LEGACY_FAMILY})
    np.testing.assert_array_equal(bounds[-1], [-1.0, 60.0])


def test_live_plot_thickness_uses_surface_gap_and_clears_with_other_panes(tmp_path):
    from types import SimpleNamespace

    from LFProp.Optimize.common.plotting import (
        LiveOptimizationPlotter,
        section_thickness_ratios,
    )

    x = np.linspace(0, 1, 97)
    camber = 0.2 * np.sin(np.pi * x)
    half = 0.05 * np.sin(np.pi * x)
    profile = np.concatenate(
        [
            np.column_stack([x, camber + half])[::-1],
            np.column_stack([x, camber - half])[1:],
        ]
    )
    profiles = np.repeat(profile[None], 3, axis=0)
    np.testing.assert_allclose(section_thickness_ratios(profiles), 0.1)
    event = SimpleNamespace(
        geometry={
            "r": np.array([0.01, 0.05, 0.1]),
            "chord": np.array([0.02, 0.03, 0.001]),
            "twist": np.array([20.0, 15.0, 5.0]),
            "airfoils": profiles,
            "hub_radius": 0.01,
        },
        tip_radius=0.1,
        error=None,
        feasible=True,
        violates_thrust=False,
        violates_stress=False,
    )
    plotter = LiveOptimizationPlotter(output_path=tmp_path / "progress.png")
    try:
        plotter._draw_spanwise_distributions(event)
        np.testing.assert_allclose(plotter.thickness_axis.lines[0].get_ydata(), 10.0)
        assert plotter.thickness_axis.get_ylabel() == "Thickness-to-chord ratio [%]"
        plotter._draw_distribution_error(ValueError("bad geometry"))
        assert len(plotter.thickness_axis.lines) == 0
        assert len(plotter.thickness_axis.texts) == 1
        plotter.reset()
        assert len(plotter.thickness_axis.texts) == 0
    finally:
        plotter.close()
