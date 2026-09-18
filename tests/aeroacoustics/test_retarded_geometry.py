from __future__ import annotations

import numpy as np
import pytest
import torch

from FastBEMT import Environment, Propeller, Simulation
from FastBEMT.Aeroacoustics._retarded_geometry import RetardedRotorGeometry
from FastBEMT.Aeroacoustics.BPM import BPM
from FastBEMT.Kinematics import Kinematics


@pytest.fixture
def propeller() -> Propeller:
    airfoil = np.array(
        [
            [1.00, 0.010],
            [0.97, 0.012],
            [0.50, 0.080],
            [0.00, 0.000],
            [0.50, -0.080],
            [0.97, -0.012],
            [1.00, -0.010],
        ]
    )
    section_count = 4
    geometry = {
        "r": np.array([0.08, 0.14, 0.20, 0.26]),
        "chord": np.array([0.050, 0.045, 0.038, 0.030]),
        "twist": np.array([30.0, 24.0, 18.0, 12.0]),
        "sweep": np.array([0.000, 0.002, 0.004, 0.006]),
        "rake": np.array([0.000, 0.001, 0.002, 0.003]),
        "airfoils": np.repeat(airfoil[None, :, :], section_count, axis=0),
        "n_blades": 2,
        "hub_radius": 0.05,
        "tip_radius": 0.30,
    }
    return Propeller(
        geometry,
        Environment(),
        Simulation(
            revolutions=2,
            timesteps_per_revolution=16,
            device="cpu",
        ),
    )


@pytest.fixture
def kinematics(propeller: Propeller) -> Kinematics:
    return Kinematics(propeller, rpm=6000.0)


def test_chord_fraction_helper_matches_reference_kinematics(
    kinematics: Kinematics,
) -> None:
    positions, velocities = kinematics.section_position_velocity_at_chord_fraction(0.75)

    torch.testing.assert_close(
        positions,
        kinematics.section_position_global_frame,
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        velocities,
        kinematics.section_velocity_global_frame,
        rtol=0.0,
        atol=0.0,
    )

    fractions = torch.tensor(
        [0.70, 0.80, 0.90, 1.00],
        dtype=kinematics.dtype,
    )
    varied_positions, varied_velocities = (
        kinematics.section_position_velocity_at_chord_fraction(fractions)
    )
    expected_velocities = torch.linalg.cross(
        kinematics.omega_vec,
        varied_positions,
        dim=-1,
    )
    torch.testing.assert_close(varied_velocities, expected_velocities)


def test_shared_x_axis_rotations_match_cached_kinematics(
    kinematics: Kinematics,
) -> None:
    angles = kinematics.blade_angles_rad
    global_to_rotating = Kinematics.global_to_rotating_frame_rotation_matrix(angles)
    rotating_to_global = Kinematics.rotating_to_global_frame_rotation_matrix(angles)

    torch.testing.assert_close(
        global_to_rotating,
        kinematics.global_to_blade_rotation_matrix,
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        rotating_to_global,
        kinematics.blade_to_global_rotation_matrix,
        rtol=0.0,
        atol=0.0,
    )
    identity = torch.eye(
        3,
        dtype=kinematics.dtype,
        device=kinematics.device,
    ).expand(*angles.shape, -1, -1)
    torch.testing.assert_close(
        global_to_rotating @ rotating_to_global,
        identity,
        rtol=1.0e-6,
        atol=1.0e-7,
    )


@pytest.mark.parametrize(
    ("fraction", "error_type"),
    [
        (np.array([0.5, 1.0]), ValueError),
        (np.array([0.5, 0.75, np.nan, 1.0]), ValueError),
    ],
)
def test_chord_fraction_helper_validates_input(
    kinematics: Kinematics,
    fraction: np.ndarray,
    error_type: type[Exception],
) -> None:
    with pytest.raises(error_type):
        kinematics.section_position_velocity_at_chord_fraction(fraction)


def _bpm_geometry_stub(
    propeller: Propeller,
    kinematics: Kinematics,
    selected_sections: torch.Tensor,
) -> BPM:
    bpm = object.__new__(BPM)
    bpm.propeller = propeller
    bpm.kinematics = kinematics
    bpm.dtype = propeller.dtype
    bpm.device = torch.device(propeller.device)
    bpm._selected_sections = selected_sections
    bpm.n_sections = int(selected_sections.sum().item())
    bpm.n_blades = kinematics.n_blades
    bpm.n_source_times = int(propeller.simulation.source_times_one_revolution.shape[0])
    bpm.source_times = kinematics.source_times[: bpm.n_source_times]
    bpm.rotation_period = 60.0 / kinematics.rpm
    bpm.a_inf = propeller.a_inf_tensor
    bpm.trailing_edge_offset = 0.5 * propeller.section_chord[selected_sections]
    bpm.source_rotation_repetitions = None
    bpm.observer_rotations = None
    bpm.observer_duration = None
    bpm.n_observer_times = None
    bpm.sample_spacing = None
    return bpm


def test_retarded_geometry_matches_bpm_source_and_interpolation_conventions(
    propeller: Propeller,
    kinematics: Kinematics,
) -> None:
    selected_sections = torch.tensor([False, True, True, False])
    bpm = _bpm_geometry_stub(propeller, kinematics, selected_sections)
    selected_chord = propeller.section_chord[selected_sections]
    legacy_fraction = 0.75 + bpm.trailing_edge_offset / selected_chord
    engine = RetardedRotorGeometry(
        propeller,
        kinematics,
        selected_sections=selected_sections,
        chord_fraction=legacy_fraction,
    )
    observers = torch.tensor(
        [
            [1.70, 0.40, 0.20],
            [-0.80, 1.30, -0.40],
            [0.25, -1.60, 0.55],
        ],
        dtype=propeller.dtype,
    )

    bpm_positions, bpm_angles = bpm._source_trajectory()
    bpm_reception_times = bpm._calculate_source_reception_times(
        observers,
        bpm_positions,
    )
    (
        interpolation_times,
        interpolation_positions,
        interpolation_angles,
    ) = bpm._extend_periodic_sources(
        bpm_reception_times,
        bpm_positions,
        bpm_angles,
    )
    bpm_output_times = bpm._observer_output_times(
        interpolation_times,
        observer_duration=2.0 * bpm.rotation_period,
        n_observer_times=32,
    )
    bpm_observer_positions = bpm._interpolate_positions(
        bpm_output_times,
        interpolation_times,
        interpolation_positions,
    )
    bpm_observer_angles = bpm._interpolate_positions(
        bpm_output_times,
        interpolation_times,
        interpolation_angles,
    ).squeeze(-1)

    result = engine.evaluate(
        observers,
        observer_duration=2.0 * bpm.rotation_period,
        n_observer_times=32,
    )

    torch.testing.assert_close(
        engine.source_positions_global,
        bpm_positions,
        rtol=1.0e-6,
        atol=1.0e-8,
    )
    torch.testing.assert_close(
        result.source_reception_times,
        bpm_reception_times,
        rtol=1.0e-6,
        atol=1.0e-8,
    )
    torch.testing.assert_close(
        result.observer_times,
        bpm_output_times,
        rtol=1.0e-6,
        atol=1.0e-8,
    )
    torch.testing.assert_close(
        result.source_positions_global,
        bpm_observer_positions,
        rtol=1.0e-6,
        atol=1.0e-8,
    )
    torch.testing.assert_close(
        result.blade_angles_rad,
        bpm_observer_angles,
        rtol=1.0e-6,
        atol=1.0e-7,
    )
    expected_distance = torch.linalg.vector_norm(
        observers[None, None, None, :, :] - bpm_observer_positions,
        dim=-1,
    )
    torch.testing.assert_close(
        result.distance_m,
        expected_distance,
        rtol=1.0e-6,
        atol=1.0e-8,
    )
    assert result.observer_rotations == bpm.observer_rotations == 1
    assert result.n_observer_times == bpm.n_observer_times == 16
    assert result.source_rotation_repetitions == 2


def test_bpm_shared_retarded_pipeline_preserves_golden_geometry(
    propeller: Propeller,
    kinematics: Kinematics,
) -> None:
    """Shared helpers preserve BPM's legacy offset and interpolation outputs."""
    selected_sections = torch.tensor([False, True, True, False])
    bpm = _bpm_geometry_stub(propeller, kinematics, selected_sections)
    observers = torch.tensor(
        [
            [1.70, 0.40, 0.20],
            [-0.80, 1.30, -0.40],
            [0.25, -1.60, 0.55],
        ],
        dtype=propeller.dtype,
    )

    source_positions, source_angles = bpm._source_trajectory()
    source_reception_times = bpm._calculate_source_reception_times(
        observers,
        source_positions,
    )
    (
        interpolation_times,
        interpolation_positions,
        interpolation_angles,
    ) = bpm._extend_periodic_sources(
        source_reception_times,
        source_positions,
        source_angles,
    )
    source_count = bpm.n_source_times
    torch.testing.assert_close(
        interpolation_times[source_count:],
        source_reception_times + bpm.rotation_period,
    )
    torch.testing.assert_close(
        interpolation_positions[source_count:],
        source_positions,
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        interpolation_angles[source_count:],
        source_angles + 2.0 * np.pi,
    )
    output_times = bpm._observer_output_times(
        interpolation_times,
        observer_duration=2.0 * bpm.rotation_period,
        n_observer_times=32,
    )
    observer_positions = bpm._interpolate_positions(
        output_times,
        interpolation_times,
        interpolation_positions,
    )
    observer_angles = bpm._interpolate_positions(
        output_times,
        interpolation_times,
        interpolation_angles,
    ).squeeze(-1)

    torch.testing.assert_close(
        torch.stack(
            (
                source_positions[0, 0, 0],
                source_positions[5, 1, 1],
                source_positions[15, 0, 1],
            )
        ),
        torch.tensor(
            [
                [-0.0218789373, 0.1400000006, -0.0533869341],
                [-0.0126783065, 0.0311047789, -0.2035944313],
                [-0.0218789373, -0.1089128330, 0.1028987989],
            ],
            dtype=propeller.dtype,
        ),
        rtol=1.0e-6,
        atol=1.0e-8,
    )
    torch.testing.assert_close(
        torch.stack(
            (
                source_reception_times[0, 0, 0, 0],
                source_reception_times[7, 1, 1, 2],
                source_reception_times[15, 0, 1, 1],
            )
        ),
        torch.tensor(
            [0.0051304270, 0.0099366764, 0.0142911598],
            dtype=propeller.dtype,
        ),
        rtol=1.0e-6,
        atol=1.0e-9,
    )
    torch.testing.assert_close(
        torch.stack((output_times[0, 0], output_times[5, 1], output_times[15, 2])),
        torch.tensor(
            [0.0053090174, 0.0082346434, 0.0149586881],
            dtype=propeller.dtype,
        ),
        rtol=1.0e-6,
        atol=1.0e-9,
    )
    torch.testing.assert_close(
        torch.stack(
            (
                observer_positions[0, 0, 0, 0],
                observer_positions[6, 1, 1, 2],
                observer_positions[15, 0, 1, 1],
            )
        ),
        torch.tensor(
            [
                [-0.0218789373, 0.1429121792, -0.0362121612],
                [-0.0126783065, 0.1166542768, -0.1670459658],
                [-0.0218789373, -0.1180192903, 0.0883951336],
            ],
            dtype=propeller.dtype,
        ),
        rtol=1.0e-6,
        atol=1.0e-8,
    )
    torch.testing.assert_close(
        torch.stack(
            (
                observer_angles[0, 0, 0, 0],
                observer_angles[6, 1, 1, 2],
                observer_angles[15, 0, 1, 1],
            )
        ),
        torch.tensor(
            [0.1170120463, 5.5640339851, 9.1471128464],
            dtype=propeller.dtype,
        ),
        rtol=1.0e-6,
        atol=1.0e-7,
    )
    assert bpm.source_rotation_repetitions == 2
    assert bpm.observer_rotations == 1
    assert bpm.observer_duration == pytest.approx(0.01)
    assert bpm.n_observer_times == 16
    assert bpm.sample_spacing == pytest.approx(0.000625)


def test_observer_batching_matches_full_evaluation(
    propeller: Propeller,
    kinematics: Kinematics,
) -> None:
    selected_sections = torch.tensor([False, True, True, False])
    engine = RetardedRotorGeometry(
        propeller,
        kinematics,
        selected_sections=selected_sections,
        chord_fraction=1.0,
    )
    trailing_edge_positions, trailing_edge_velocities = (
        kinematics.section_position_velocity_at_chord_fraction(1.0)
    )
    source_count = engine.n_source_times
    torch.testing.assert_close(
        engine.source_positions_global,
        trailing_edge_positions[
            :source_count,
            :,
            selected_sections,
            :,
        ].permute(0, 2, 1, 3),
    )
    torch.testing.assert_close(
        engine.source_velocities_global,
        trailing_edge_velocities[
            :source_count,
            :,
            selected_sections,
            :,
        ].permute(0, 2, 1, 3),
    )
    observers = torch.tensor(
        [
            [1.70, 0.40, 0.20],
            [-0.80, 1.30, -0.40],
            [0.25, -1.60, 0.55],
        ],
        dtype=propeller.dtype,
    )
    full = engine.evaluate(observers)
    batches = list(
        engine.iter_evaluate(
            observers,
            observer_batch_size=1,
        )
    )

    assert [batch_slice for batch_slice, _ in batches] == [
        slice(0, 1),
        slice(1, 2),
        slice(2, 3),
    ]
    batch_results = [result for _, result in batches]
    torch.testing.assert_close(
        torch.cat(
            [result.source_reception_times for result in batch_results],
            dim=3,
        ),
        full.source_reception_times,
    )
    torch.testing.assert_close(
        torch.cat([result.observer_times for result in batch_results], dim=1),
        full.observer_times,
    )
    for field in (
        "source_positions_global",
        "source_velocities_global",
        "blade_angles_rad",
        "distance_m",
        "unit_r_global",
        "unit_r_airfoil",
    ):
        torch.testing.assert_close(
            torch.cat([getattr(result, field) for result in batch_results], dim=3),
            getattr(full, field),
        )


def test_doppler_factor_matches_reception_time_derivative(
    propeller: Propeller,
    kinematics: Kinematics,
) -> None:
    selected_sections = torch.tensor([False, True, True, False])
    engine = RetardedRotorGeometry(
        propeller,
        kinematics,
        selected_sections=selected_sections,
        chord_fraction=1.0,
    )
    observer = torch.tensor([[1.7, 0.4, 0.2]], dtype=propeller.dtype)
    reception_times = engine._source_reception_times(observer)
    source_positions = engine.source_positions_global
    source_velocities = engine.source_velocities_global
    r_vec = observer[None, None, None, :, :] - source_positions[..., None, :]
    unit_r = r_vec / torch.linalg.vector_norm(r_vec, dim=-1)[..., None]
    analytic = 1.0 - torch.sum(
        source_velocities[..., None, :] * unit_r,
        dim=-1,
    ) / float(propeller.environment.a_inf)

    finite_difference = (reception_times[2:] - reception_times[:-2]) / (
        engine.source_times[2:, None, None, None]
        - engine.source_times[:-2, None, None, None]
    )
    torch.testing.assert_close(
        analytic[1:-1],
        finite_difference,
        rtol=3.0e-2,
        atol=2.0e-3,
    )


def test_retarded_geometry_validates_selected_sections_and_observers(
    propeller: Propeller,
    kinematics: Kinematics,
) -> None:
    with pytest.raises(TypeError, match="boolean"):
        RetardedRotorGeometry(
            propeller,
            kinematics,
            selected_sections=torch.tensor([0, 1, 2, 3]),
            chord_fraction=1.0,
        )
    with pytest.raises(ValueError, match="at least one"):
        RetardedRotorGeometry(
            propeller,
            kinematics,
            selected_sections=torch.zeros(4, dtype=torch.bool),
            chord_fraction=1.0,
        )

    engine = RetardedRotorGeometry(
        propeller,
        kinematics,
        selected_sections=torch.tensor([False, True, True, False]),
        chord_fraction=1.0,
    )
    with pytest.raises(ValueError, match="at least one observer"):
        engine.evaluate(torch.empty((0, 3)))
