"""FFD geometry and shared optimization integration checks."""

import tomllib
from pathlib import Path

import numpy as np
import pytest

from LFProp.geometry import load_propeller_geometry
from LFProp.Optimize.common.plotting import build_optimized_blade_section_mesh_numpy
from LFProp.Optimize.deformative import FFDBox


def test_reference_and_ffd_mesh_reconstruction():
    geometry = load_propeller_geometry("Data/APC Dicts/10x7E.pkl")
    box = FFDBox(geometry)
    baseline = box.deform(np.zeros(box.dim))
    for key in ("r", "chord", "twist", "sweep", "rake", "airfoils"):
        np.testing.assert_array_equal(baseline[key], geometry[key])
    parameters = np.linspace(-0.0002, 0.0002, box.dim)
    blade = box.deform(parameters)
    # Reconstruct physical points using the repository's leading-edge datum.
    for index, (points, weights) in enumerate(
        zip(box.points, box.weights, strict=True)
    ):
        expected = points.copy()
        for axis in (0, 2):
            mask = np.array([a == axis for *_, a in box.active])
            expected[:, axis] += weights[:, mask] @ parameters[mask]
        profile = np.asarray(blade["airfoils"][index]) * blade["chord"][index]
        angle = np.deg2rad(blade["twist"][index])
        actual = np.column_stack(
            (
                profile[:, 0] * np.cos(angle)
                + profile[:, 1] * np.sin(angle)
                - blade["sweep"][index],
                np.full(len(profile), blade["r"][index]),
                -profile[:, 0] * np.sin(angle)
                + profile[:, 1] * np.cos(angle)
                + blade["rake"][index],
            )
        )
        np.testing.assert_allclose(actual, expected, atol=1e-12)
    build_optimized_blade_section_mesh_numpy(blade, span_interpolation_factor=2)


@pytest.mark.parametrize("allow_radial_movement", [False, True])
def test_ffd_config_uses_shared_evaluator_without_gan(
    monkeypatch, allow_radial_movement
):
    from LFProp.Optimize.common.launcher import _build_configured_problem
    from LFProp.Optimize.common.problem import ProblemOutputs

    monkeypatch.setattr(ProblemOutputs, "_calibrate_reference_blade", lambda self: None)
    with Path("optimization_ffd_config.toml").open("rb") as handle:
        config = tomllib.load(handle)
    config["problem"]["parametrization_kwargs"]["allow_radial_movement"] = (
        allow_radial_movement
    )
    problem = _build_configured_problem(config, Path.cwd())
    assert problem.gan is None
    nx, ny, nz = problem.ffd.control_points
    assert problem.shape_dim == nx * (ny - 1) * nz * (3 if allow_radial_movement else 2)
    assert problem.dim == problem.shape_dim
    assert problem.r_tip_index is None
    design = np.zeros(problem.dim)
    monkeypatch.setattr(
        problem, "_select_rpm_for_thrust", lambda propeller: (7000.0, [], [])
    )
    blade = problem.generate_blade_dicts(design)[0]
    np.testing.assert_allclose(blade["chord"], problem.ffd.geometry["chord"])
    assert problem.advance_ratios.tolist() == [0, 0.3, 0.6]
    if allow_radial_movement:
        for index, (_, j, _, axis) in enumerate(problem.ffd.active):
            if axis == 1:
                design[index] = -0.003 * j / (ny - 1)
        shorter = problem.generate_blade_dicts(design)[0]
        np.testing.assert_allclose(shorter["tip_radius"], 0.124)


def test_radial_config_rejects_separate_tip_radius_variable(monkeypatch):
    from LFProp.Optimize.common.launcher import _build_configured_problem
    from LFProp.Optimize.common.problem import ProblemOutputs

    monkeypatch.setattr(ProblemOutputs, "_calibrate_reference_blade", lambda self: None)
    with Path("optimization_ffd_config.toml").open("rb") as handle:
        config = tomllib.load(handle)
    config["geometry"]["r_tip_bounds"] = [0.075, 0.127]
    with pytest.raises(ValueError, match="omit r_tip_bounds"):
        _build_configured_problem(config, Path.cwd())


@pytest.mark.parametrize("shortening", [-0.003, 0.003])
def test_radial_movement_reslices_surface_and_derives_tip(shortening):
    from LFProp.geometry import _radial_widths

    geometry = load_propeller_geometry("Data/APC Dicts/10x7E.pkl")
    geometry["dr"] = _radial_widths(geometry["r"])
    box = FFDBox(geometry, allow_radial_movement=True)
    nx, ny, nz = box.control_points
    assert box.dim == nx * (ny - 1) * nz * 3
    baseline = box.deform(np.zeros(box.dim))
    for key in ("r", "chord", "twist", "sweep", "rake", "airfoils"):
        np.testing.assert_array_equal(baseline[key], geometry[key])
    design = np.zeros(box.dim)
    for index, (i, j, k, axis) in enumerate(box.active):
        if axis == 1:
            design[index] = shortening * j / (ny - 1)
    blade = box.deform(design)
    np.testing.assert_allclose(blade["tip_radius"], geometry["tip_radius"] + shortening)
    raw_radii = geometry["r"] * (1 + shortening / geometry["tip_radius"])
    actual = FFDBox._build_section_points(blade)
    reference = np.stack(box.points)
    for vertex in range(reference.shape[1]):
        for axis in (0, 2):
            expected = np.interp(blade["r"], raw_radii, reference[:, vertex, axis])
            np.testing.assert_allclose(
                np.stack(actual)[:, vertex, axis], expected, atol=1e-12
            )
    for index, points in enumerate(actual):
        np.testing.assert_array_equal(
            points[:, 1], np.full(len(points), blade["r"][index])
        )
    assert np.all(np.diff(blade["r"]) > 0)
    assert blade["r"][-1] == blade["tip_radius"]
    np.testing.assert_allclose(blade["dr"], _radial_widths(blade["r"]))
    assert blade["hub_radius"] == geometry["hub_radius"]
    assert blade["metadata"]["allow_radial_movement"] is True
    build_optimized_blade_section_mesh_numpy(blade, span_interpolation_factor=2)
    np.testing.assert_array_equal(box.geometry["r"], geometry["r"])


def test_independent_radial_control_points_rebuild_warped_sections():
    geometry = load_propeller_geometry("Data/APC Dicts/10x7E.pkl")
    box = FFDBox(geometry, allow_radial_movement=True)
    design = np.zeros(box.dim)
    for index, (i, j, k, axis) in enumerate(box.active):
        if axis == 1:
            design[index] = -0.001 * (1 + i + 0.2 * k) * j / (box.control_points[1] - 1)
        else:
            design[index] = 0.00005 * j
    surface = np.stack(box.points).copy()
    for axis, mask in box._axis_masks.items():
        for index, weights in enumerate(box.weights):
            surface[index, :, axis] += weights[:, mask] @ design[mask]
    assert np.ptp(surface[-1, :, 1]) > 1e-6
    blade = box.deform(design)
    assert blade["tip_radius"] == np.min(surface[-1, :, 1])
    assert blade["tip_radius"] < geometry["tip_radius"]
    actual = np.stack(FFDBox._build_section_points(blade))
    for vertex in range(surface.shape[1]):
        for axis in (0, 2):
            expected = np.interp(
                blade["r"], surface[:, vertex, 1], surface[:, vertex, axis]
            )
            np.testing.assert_allclose(actual[:, vertex, axis], expected, atol=1e-12)
    np.testing.assert_array_equal(
        actual[:, :, 1], np.broadcast_to(blade["r"][:, None], actual[:, :, 1].shape)
    )


def test_radial_movement_rejects_folded_surface_and_separate_tip_radius():
    box = FFDBox(load_propeller_geometry("Data/APC Dicts/10x7E.pkl"), allow_radial_movement=True)
    design = np.zeros(box.dim)
    for index, (_, j, _, axis) in enumerate(box.active):
        if axis == 1 and j == 1:
            design[index] = -1
    with pytest.raises(ValueError, match="folded or collapsed"):
        box.deform(design)
    with pytest.raises(ValueError, match="omit tip_radius"):
        box.deform(np.zeros(box.dim), tip_radius=0.1)


@pytest.mark.parametrize("counts", [(1, 5, 2), (2, 2.5, 2)])
def test_invalid_box(counts):
    with pytest.raises(ValueError):
        FFDBox(load_propeller_geometry("Data/APC Dicts/10x7E.pkl"), control_points=counts)


def test_nsga2_population_contains_reference():
    from pymoo.core.problem import Problem
    from pymoo.operators.sampling.rnd import FloatRandomSampling

    from LFProp.Optimize.common.launcher import _build_algorithm
    from LFProp.Optimize.deformative.sampling import ReferenceSeededSampling

    algorithm = _build_algorithm(
        {"name": "nsga2", "pop_size": 5, "adaptive_epsilon": True}
    )
    reference = np.array([0.0, 0.127])
    algorithm.initialization.sampling = ReferenceSeededSampling(
        FloatRandomSampling(),
        reference,
    )
    problem = Problem(n_var=2, n_obj=2, xl=[-0.003, 0.075], xu=[0.003, 0.127])
    population = algorithm.initialization.do(
        problem, 5, random_state=np.random.default_rng(1)
    )
    np.testing.assert_array_equal(population.get("X")[0], reference)
