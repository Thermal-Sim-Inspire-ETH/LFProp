from __future__ import annotations

from math import comb

import numpy as np

from LFProp.Optimize.design_space import generate_bounds
from LFProp.Optimize.plotting import (
    build_optimized_blade_section_mesh_numpy,
    sample_parametrized_chord_twist,
)
from LFProp.Optimize.problem import (
    APC_CONTINUOUS_LOG_Q_BASELINE,
    _apc_continuous_chord_distribution,
    _apc_peak_tail_twist_distribution,
    _apc_turning_chord_distribution,
)


def _blade() -> dict[str, object]:
    radii = np.linspace(0.0, 1.0, 4)
    chord_controls = np.linspace(0.2, 0.0, 10)
    span = radii[:, None]
    basis = np.stack(
        [
            comb(9, index) * (1.0 - span[:, 0]) ** (9 - index) * span[:, 0] ** index
            for index in range(10)
        ],
        axis=1,
    )
    chord = basis @ chord_controls
    twist = 5.0 + 15.0 * (
        ((radii + 0.2) ** -1.5 - 1.2**-1.5)
        / (0.2**-1.5 - 1.2**-1.5)
    )
    profile = np.array(
        [[1.0, 0.0], [0.5, 0.1], [0.0, 0.0], [0.5, -0.1]],
        dtype=float,
    )
    theta = np.radians(twist)
    return {
        "r": radii,
        "chord": chord,
        "twist": twist,
        "sweep": 0.5 * chord * np.cos(theta),
        "rake": 0.5 * chord * np.sin(theta),
        "airfoils": np.repeat(profile[None, :, :], radii.size, axis=0),
        "section_alignment": "midchord",
        "metadata": {
            "schema_version": 3,
            "geometry": {"hub_radius_m": 0.0, "tip_radius_m": 1.0},
            "chord": {
                "family": "degree_9_single_peak_bezier",
                "control_points_m": chord_controls.tolist(),
            },
            "twist": {
                "family": "normalized_inverse_power",
                "tip_deg": 5.0,
                "root_tip_difference_deg": 15.0,
                "exponent": 1.5,
                "offset": 0.2,
            },
        },
    }


def test_parametrized_sampling_preserves_original_stations() -> None:
    blade = _blade()

    chord, twist = sample_parametrized_chord_twist(blade, blade["r"])

    np.testing.assert_allclose(chord, blade["chord"])
    np.testing.assert_allclose(twist, blade["twist"])


def test_mesh_can_oversample_parametrized_sections() -> None:
    blade = _blade()

    x, y, z = build_optimized_blade_section_mesh_numpy(
        blade,
        airfoil_points=8,
        span_interpolation_factor=3,
    )

    assert x.shape == y.shape == z.shape == (8 + 1, 10)
    np.testing.assert_allclose(y[0], np.linspace(0.0, 1.0, 10))


def test_continuous_chord_and_peak_tail_twist_can_be_sampled() -> None:
    blade = _blade()
    coefficients = np.linspace(-1.0, 1.0, 9)
    twist_parameters = np.array([35.0, 8.0, 0.15, 2.0])
    blade["metadata"]["chord"] = {
        "family": "positive_derivative_factor",
        "log_q_coefficients": coefficients.tolist(),
        "root_chord_m": 0.12,
    }
    blade["metadata"]["twist"] = {
        "family": "zero_hub_peak_tail",
        "peak_deg": twist_parameters[0],
        "tip_deg": twist_parameters[1],
        "peak_span_fraction": twist_parameters[2],
        "exponent": twist_parameters[3],
    }
    query = np.linspace(0.0, 1.0, 17)

    chord, twist = sample_parametrized_chord_twist(blade, query)

    np.testing.assert_allclose(
        chord,
        _apc_continuous_chord_distribution(
            query,
            coefficients,
            root_chord=0.12,
        )[0],
    )
    np.testing.assert_allclose(
        twist,
        _apc_peak_tail_twist_distribution(
            query,
            twist_parameters,
            r_tip=1.0,
        ),
    )


def test_continuous_chord_root_is_independent_of_outboard_progression() -> None:
    span = np.linspace(0.0, 1.0, 101)
    coefficients = np.linspace(-1.0, 1.0, 9)
    common = {
        "progression_root_chord": 0.01677416,
        "root_blend_end_fraction": 0.2,
    }

    narrow_root, narrow_peak = _apc_continuous_chord_distribution(
        span,
        coefficients,
        root_chord=0.010,
        **common,
    )
    wide_root, wide_peak = _apc_continuous_chord_distribution(
        span,
        coefficients,
        root_chord=0.020,
        **common,
    )

    np.testing.assert_allclose(narrow_root[0], 0.010)
    np.testing.assert_allclose(wide_root[0], 0.020)
    np.testing.assert_allclose(narrow_peak, wide_peak)
    np.testing.assert_allclose(narrow_root[span >= 0.2], wide_root[span >= 0.2])


def test_turning_chord_supports_peaked_and_strictly_decreasing_profiles() -> None:
    span = np.linspace(0.0, 1.0, 501)
    shape = np.zeros(8)
    common = {
        "root_chord": 0.02,
        "minimum_turning_point": -1.0,
        "turning_fraction_floor": 0.055,
        "turning_coordinate_exponent": 4.0,
        "progression_root_ratio": 1.0,
        "root_blend_end_fraction": 0.2,
    }

    peaked, positive_turning_point = _apc_turning_chord_distribution(
        span,
        shape,
        0.05,
        **common,
    )
    decreasing, negative_turning_point = _apc_turning_chord_distribution(
        span,
        shape,
        0.8,
        **common,
    )

    assert 0.0 < positive_turning_point < 1.0
    assert negative_turning_point < 0.0
    assert np.any(np.diff(peaked) > 0.0)
    assert np.any(np.diff(peaked) < 0.0)
    assert np.all(np.diff(decreasing) < 0.0)
    np.testing.assert_allclose([peaked[0], decreasing[0]], 0.02)
    np.testing.assert_allclose([peaked[-1], decreasing[-1]], 0.0)


def test_turning_chord_metadata_can_be_sampled() -> None:
    blade = _blade()
    shape = np.linspace(-1.0, 1.0, 8)
    blade["metadata"]["chord"] = {
        "family": "continuous_turning_point",
        "log_q_shape_coefficients": shape.tolist(),
        "turning_coordinate": 0.4,
        "minimum_turning_point": -1.0,
        "turning_fraction_floor": 0.055,
        "turning_coordinate_exponent": 4.0,
        "root_chord_m": 0.12,
        "progression_root_ratio": 0.9,
        "root_blend_end_fraction": 0.2,
    }
    query = np.linspace(0.0, 1.0, 17)

    chord, _ = sample_parametrized_chord_twist(blade, query)

    np.testing.assert_allclose(
        chord,
        _apc_turning_chord_distribution(
            query,
            shape,
            0.4,
            root_chord=0.12,
            minimum_turning_point=-1.0,
            turning_fraction_floor=0.055,
            turning_coordinate_exponent=4.0,
            progression_root_ratio=0.9,
            root_blend_end_fraction=0.2,
        )[0],
    )


def test_turning_chord_contains_the_legacy_continuous_family() -> None:
    span = np.linspace(0.0, 1.0, 501)
    root_chord = 0.01677416
    progression_root = 0.02476104144847213
    minimum_turning_point = -1.0
    turning_fraction_floor = 0.055
    turning_coordinate_exponent = 4.0
    legacy, legacy_turning_point = _apc_continuous_chord_distribution(
        span,
        APC_CONTINUOUS_LOG_Q_BASELINE,
        root_chord=root_chord,
        progression_root_chord=progression_root,
        root_blend_end_fraction=0.2,
    )
    shape = (
        APC_CONTINUOUS_LOG_Q_BASELINE[:-1]
        - APC_CONTINUOUS_LOG_Q_BASELINE[-1]
    )
    nodes, weights = np.polynomial.legendre.leggauss(64)
    nodes = (nodes + 1.0) / 2.0
    weights = weights / 2.0
    degree = shape.size
    basis = np.stack(
        [
            comb(degree, index)
            * nodes**index
            * (1.0 - nodes) ** (degree - index)
            for index in range(degree + 1)
        ],
        axis=1,
    )
    q = np.exp(basis @ np.concatenate((shape, [0.0])))
    centroid = np.sum(weights * nodes * q) / np.sum(weights * q)
    effective_turning_fraction = (centroid - legacy_turning_point) / (
        centroid - minimum_turning_point
    )
    turning_coordinate = (
        (effective_turning_fraction - turning_fraction_floor)
        / (1.0 - turning_fraction_floor)
    ) ** (1.0 / turning_coordinate_exponent)

    reparameterized, turning_point = _apc_turning_chord_distribution(
        span,
        shape,
        turning_coordinate,
        root_chord=root_chord,
        minimum_turning_point=minimum_turning_point,
        turning_fraction_floor=turning_fraction_floor,
        turning_coordinate_exponent=turning_coordinate_exponent,
        progression_root_ratio=progression_root / root_chord,
        root_blend_end_fraction=0.2,
    )

    np.testing.assert_allclose(turning_point, legacy_turning_point)
    np.testing.assert_allclose(reparameterized, legacy, rtol=1.0e-12, atol=1.0e-12)


def test_fixed_continuous_root_is_removed_from_design_vector() -> None:
    common = {
        "parametrization": "apc_continuous",
        "latent_dim": 4,
        "n_airfoils": 2,
        "twist_parametrization": "peak_tail",
    }

    variable_root = generate_bounds(
        **common,
        chord_root_bounds=(0.005, 0.020),
    )
    fixed_root = generate_bounds(
        **common,
        chord_root=0.01677416,
    )

    assert fixed_root.shape == (variable_root.shape[0] - 1, 2)


def test_mesh_oversampling_requires_parametrization_metadata() -> None:
    blade = _blade()
    blade.pop("metadata")

    with np.testing.assert_raises_regex(ValueError, "metadata is required"):
        build_optimized_blade_section_mesh_numpy(
            blade,
            airfoil_points=8,
            span_interpolation_factor=2,
        )
