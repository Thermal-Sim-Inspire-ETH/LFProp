from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from FastBEMT import Environment, Propeller, Simulation
from FastBEMT.Aeroacoustics._roger_moreau import (
    chase_howe_wall_pressure_psd,
    corrected_strip_pressure_psd,
    roger_moreau_l_te,
    spanwise_pressure_spectrum,
)
from FastBEMT.Aeroacoustics.RogerMoreau import RogerMoreau
from FastBEMT.Aeroacoustics.Utils import a_weighting_db


def _propeller(device: str = "cpu", n_blades: int = 2) -> Propeller:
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
    section_count = 3
    geometry = {
        "r": np.array([0.10, 0.16, 0.22]),
        "chord": np.array([0.050, 0.042, 0.034]),
        "twist": np.array([28.0, 21.0, 15.0]),
        "sweep": np.array([0.000, 0.002, 0.004]),
        "rake": np.array([0.000, 0.001, 0.002]),
        "airfoils": np.repeat(airfoil[None, :, :], section_count, axis=0),
        "n_blades": n_blades,
        "hub_radius": 0.05,
        "tip_radius": 0.27,
    }
    return Propeller(
        geometry,
        Environment(),
        Simulation(
            revolutions=2,
            timesteps_per_revolution=12,
            device=device,
        ),
    )


@dataclass
class _SolvedBEMT:
    propeller: Propeller
    solution: pd.DataFrame
    rpm: float = 6000.0
    v_inf: float = 0.0

    def resolve_operating_point(
        self,
        rpm: float | None,
        v_inf: float | None,
    ) -> tuple[float, float]:
        if rpm is None and v_inf is None:
            return self.rpm, self.v_inf
        if rpm is None or v_inf is None:
            raise ValueError
        return float(rpm), float(v_inf)

    def solution_for(
        self,
        rpm: float | None = None,
        v_inf: float | None = None,
    ) -> pd.DataFrame:
        self.resolve_operating_point(rpm, v_inf)
        return self.solution


def _bemt(propeller: Propeller, *, invalid_upper: bool = False) -> _SolvedBEMT:
    section_count = propeller.n_sections
    data: dict[str, np.ndarray] = {
        "relative_velocity": np.linspace(42.0, 58.0, section_count),
        "neuralfoil_analysis_confidence": np.full(section_count, 0.95),
    }
    for surface in ("upper", "lower"):
        data[f"{surface}_momentum_thickness"] = np.full(
            section_count,
            2.0e-4,
        )
        data[f"{surface}_displacement_thickness"] = np.full(
            section_count,
            4.0e-4,
        )
        data[f"{surface}_shape_factor"] = np.full(section_count, 2.0)
        data[f"{surface}_edge_velocity_ratio"] = np.full(section_count, 1.0)
        data[f"{surface}_skin_friction_coefficient"] = np.full(
            section_count,
            0.005,
        )
        data[f"{surface}_transition_x_over_c"] = np.full(
            section_count,
            0.05,
        )
    if invalid_upper:
        data["upper_skin_friction_coefficient"][:] = -0.005
    return _SolvedBEMT(propeller, pd.DataFrame(data))


def test_model_outputs_shapes_bands_and_retained_sources() -> None:
    propeller = _propeller()
    model = RogerMoreau(propeller, _bemt(propeller))
    observers = torch.tensor(
        [[2.0, 0.8, 0.6], [-1.5, 1.2, 0.7]],
        dtype=propeller.dtype,
    )
    model.run(
        observers,
        observer_duration=60.0 / 6000.0,
        n_observer_times=12,
        psd_frequencies_hz=torch.tensor([500.0, 1000.0]),
        frequency_bands_hz=torch.tensor([[450.0, 550.0], [900.0, 1100.0]]),
        retain_source_terms=True,
    )

    assert model.stationary_s_qq_native.shape == (2, 3, 2)
    assert model.s_bb_native.shape == (2, 2)
    assert model.pressure_psd_pa2_hz.shape == (2, 2)
    assert model.band_pressure_squared_pa2.shape == (2, 2)
    assert model.spl.shape == model.spl_a.shape == (2, 2)
    assert model.ospl.shape == model.oaspl.shape == (2,)
    assert model.source_reception_times.shape == (12, 3, 2, 2)
    assert model.doppler_factor.shape == (12, 3, 2, 2)
    assert model.source_s_qq_native.shape == (2, 12, 3, 2, 2, 2)
    assert model.l_te.shape == (2, 12, 3, 2, 2, 2)
    assert model.source_s_bb_native.shape == (2, 12, 3, 2, 2)
    assert torch.all(model.pressure_psd_pa2_hz >= 0.0)
    assert torch.all(torch.isfinite(model.spl))
    torch.testing.assert_close(
        model.pressure_psd_pa2_hz,
        8.0 * torch.pi * model.s_bb_native,
    )
    omega_observer = (
        2.0 * torch.pi * model.psd_frequencies_hz[:, None, None, None, None, None]
    )
    omega_source = omega_observer * model.doppler_factor[None, :, :, :, :, None]
    chordwise_velocity = model.chordwise_velocity[None, None, :, None, None, :]
    convection_velocity = model.convection_velocity[None, None, :, None, None, :]
    k_x = omega_source / convection_velocity
    omega_wall = k_x * convection_velocity
    expected_phi_pp = chase_howe_wall_pressure_psd(
        omega_wall,
        model.displacement_thickness[None, None, :, None, None, :],
        model.wall_shear_stress_pa[None, None, :, None, None, :],
        chordwise_velocity,
    )
    expected_s_qq = spanwise_pressure_spectrum(
        expected_phi_pp,
        omega_wall,
        convection_velocity,
    )
    torch.testing.assert_close(model.source_s_qq_native, expected_s_qq)

    geometry = model._geometry.evaluate(
        observers,
        observer_duration=60.0 / 6000.0,
        n_observer_times=12,
    )
    local_r = geometry.unit_r_airfoil * geometry.distance_m[..., None]
    x = local_r[..., 0][None, :, :, :, :, None]
    span = local_r[..., 1][None, :, :, :, :, None]
    normal = local_r[..., 2][None, :, :, :, :, None]
    chord = model.section_chord[None, None, :, None, None, None]
    mach_x = chordwise_velocity / float(model.environment.a_inf)
    beta_squared = 1.0 - mach_x.square()
    sigma_squared = x.square() + beta_squared * (span.square() + normal.square())
    half_chord = 0.5 * chord
    kappa = (
        omega_observer
        / float(model.environment.a_inf)
        / beta_squared
        * (mach_x - x / torch.sqrt(sigma_squared))
    )
    mu = omega_source / float(model.environment.a_inf) * half_chord / beta_squared
    expected_l_te = roger_moreau_l_te(
        half_chord * k_x + torch.abs(mu) + mu * mach_x,
        half_chord * (k_x + kappa),
        half_chord * (torch.abs(k_x) + torch.abs(kappa)),
    )
    torch.testing.assert_close(model.l_te, expected_l_te)

    expected_surface_s_bb = corrected_strip_pressure_psd(
        omega_source,
        chord,
        normal,
        omega_source.new_tensor(float(model.environment.a_inf)),
        sigma_squared,
        model.section_width[None, None, :, None, None, None],
        torch.abs(model.l_te).square(),
        model.source_s_qq_native,
    )
    expected_source_s_bb = torch.sum(expected_surface_s_bb, dim=-1) / (
        model.doppler_factor[None, :, :, :, :].square()
    )
    torch.testing.assert_close(
        model.source_s_bb_native,
        expected_source_s_bb,
    )

    source_phase_weights = torch.reciprocal(model.doppler_factor)
    expected_phase_average = (
        torch.sum(
            model.source_s_bb_native * source_phase_weights[None, :, :, :, :],
            dim=1,
        )
        / torch.sum(source_phase_weights, dim=0)[None, :, :, :]
    )
    expected_s_bb = torch.sum(
        expected_phase_average,
        dim=(1, 2),
    ).transpose(0, 1)
    torch.testing.assert_close(model.s_bb_native, expected_s_bb)


def test_invalid_face_is_masked_and_optional_terms_are_cleared() -> None:
    propeller = _propeller()
    with pytest.warns(RuntimeWarning, match="excluded 3 invalid blade faces"):
        model = RogerMoreau(
            propeller,
            _bemt(propeller, invalid_upper=True),
        )
    assert not torch.any(model.surface_valid_mask[:, 0])
    assert torch.all(model.surface_valid_mask[:, 1])

    observer = torch.tensor([[2.0, 0.8, 0.6]])
    model.run(
        observer,
        psd_frequencies_hz=torch.tensor([800.0]),
        frequency_bands_hz=torch.tensor([[700.0, 900.0]]),
        retain_source_terms=True,
    )
    assert model.source_s_qq_native is not None
    assert torch.count_nonzero(model.source_s_qq_native[..., 0]) == 0

    model.run(
        observer,
        psd_frequencies_hz=torch.tensor([800.0]),
        frequency_bands_hz=torch.tensor([[700.0, 900.0]]),
        retain_source_terms=False,
    )
    single_face_s_bb = model.s_bb_native.clone()
    assert model.source_s_qq_native is None
    assert model.l_te is None
    assert model.source_s_bb_native is None
    assert model.doppler_factor is None

    two_face_model = RogerMoreau(propeller, _bemt(propeller))
    two_face_model.run(
        observer,
        psd_frequencies_hz=torch.tensor([800.0]),
        frequency_bands_hz=torch.tensor([[700.0, 900.0]]),
    )
    torch.testing.assert_close(
        two_face_model.s_bb_native,
        2.0 * single_face_s_bb,
    )


@pytest.mark.parametrize(
    ("column", "invalid_value"),
    [
        ("upper_transition_x_over_c", 0.9),
        ("upper_shape_factor", 2.7),
        ("upper_momentum_thickness", 0.0),
        ("upper_edge_velocity_ratio", -1.0),
        ("upper_skin_friction_coefficient", 1.0e-4),
        ("upper_displacement_thickness", np.nan),
    ],
)
def test_each_boundary_layer_validity_rule_masks_the_affected_face(
    column: str,
    invalid_value: float,
) -> None:
    propeller = _propeller()
    bemt = _bemt(propeller)
    bemt.solution.loc[0, column] = invalid_value

    with pytest.warns(RuntimeWarning, match="excluded 1 invalid blade faces"):
        model = RogerMoreau(propeller, bemt)

    assert model.n_sections == propeller.n_sections
    assert not bool(model.surface_valid_mask[0, 0])
    assert bool(model.surface_valid_mask[0, 1])


def test_fully_invalid_strip_is_retained_as_zero_for_diagnostics() -> None:
    propeller = _propeller()
    bemt = _bemt(propeller)
    bemt.solution.loc[0, "upper_transition_x_over_c"] = 1.0
    bemt.solution.loc[0, "lower_transition_x_over_c"] = 1.0

    with pytest.warns(RuntimeWarning, match="excluded 2 invalid blade faces"):
        model = RogerMoreau(propeller, bemt)

    assert model.section_indices.tolist() == [0, 1, 2]
    assert not torch.any(model.surface_valid_mask[0])
    model.run(
        [[2.0, 0.8, 0.6]],
        psd_frequencies_hz=[1000.0],
        frequency_bands_hz=[[900.0, 1100.0]],
        retain_source_terms=True,
    )
    assert torch.count_nonzero(model.source_s_qq_native[:, :, 0]) == 0
    assert torch.count_nonzero(model.source_s_bb_native[:, :, 0]) == 0


def test_analysis_confidence_threshold_applies_to_both_faces() -> None:
    propeller = _propeller()
    bemt = _bemt(propeller)
    bemt.solution.loc[0, "neuralfoil_analysis_confidence"] = 0.799
    bemt.solution.loc[1, "neuralfoil_analysis_confidence"] = 0.8

    with pytest.warns(RuntimeWarning, match="excluded 2 invalid blade faces"):
        model = RogerMoreau(propeller, bemt)

    assert not torch.any(model.surface_valid_mask[0])
    assert torch.all(model.surface_valid_mask[1])


def test_observer_batching_matches_full_run() -> None:
    propeller = _propeller()
    model = RogerMoreau(propeller, _bemt(propeller))
    observers = torch.tensor([[2.0, 0.8, 0.6], [-1.5, 1.2, 0.7], [0.5, -2.0, 0.9]])
    kwargs = {
        "psd_frequencies_hz": torch.tensor([500.0, 1000.0]),
        "frequency_bands_hz": torch.tensor([[450.0, 550.0]]),
        "retain_source_terms": True,
    }
    model.run(observers, **kwargs)
    full_s_bb = model.s_bb_native.clone()
    full_source = model.source_s_bb_native.clone()
    full_doppler = model.doppler_factor.clone()
    full_reception_times = model.source_reception_times.clone()

    model.run(observers, observer_batch_size=1, **kwargs)
    torch.testing.assert_close(model.s_bb_native, full_s_bb)
    torch.testing.assert_close(model.source_s_bb_native, full_source)
    torch.testing.assert_close(model.doppler_factor, full_doppler)
    torch.testing.assert_close(
        model.source_reception_times,
        full_reception_times,
    )


def test_far_field_distance_and_global_polar_angle_conventions() -> None:
    propeller = _propeller()
    model = RogerMoreau(propeller, _bemt(propeller))
    observers = torch.tensor([[100.0, 30.0, 20.0], [200.0, 60.0, 40.0]])
    model.run(
        observers,
        psd_frequencies_hz=torch.tensor([1000.0]),
        frequency_bands_hz=torch.tensor([[900.0, 1100.0]]),
        retain_source_terms=True,
    )

    distance_level_difference = 10.0 * torch.log10(
        model.s_bb_native[0, 0] / model.s_bb_native[1, 0]
    )
    torch.testing.assert_close(
        distance_level_difference,
        torch.tensor(6.0206),
        rtol=0.0,
        atol=0.03,
    )
    expected_polar_angle = torch.atan2(
        torch.sqrt(observers[:, 1].square() + observers[:, 2].square()),
        observers[:, 0],
    )
    mean_source_angle = model.source_observer_polar_angle_rad.mean(dim=(0, 1, 2))
    torch.testing.assert_close(
        mean_source_angle,
        expected_polar_angle,
        rtol=0.0,
        atol=2.0e-3,
    )


def test_independent_blade_power_sum_scales_linearly() -> None:
    one_blade_propeller = _propeller(n_blades=1)
    two_blade_propeller = _propeller(n_blades=2)
    one_blade = RogerMoreau(
        one_blade_propeller,
        _bemt(one_blade_propeller),
    )
    two_blade = RogerMoreau(
        two_blade_propeller,
        _bemt(two_blade_propeller),
    )
    run_kwargs = {
        "psd_frequencies_hz": [1000.0],
        "frequency_bands_hz": [[900.0, 1100.0]],
    }
    one_blade.run([[2.0, 0.0, 0.0]], **run_kwargs)
    two_blade.run([[2.0, 0.0, 0.0]], **run_kwargs)

    torch.testing.assert_close(
        two_blade.s_bb_native,
        2.0 * one_blade.s_bb_native,
    )


def test_all_invalid_faces_raise_clear_error() -> None:
    propeller = _propeller()
    bemt = _bemt(propeller, invalid_upper=True)
    bemt.solution["lower_transition_x_over_c"] = 1.0
    with pytest.warns(RuntimeWarning, match="excluded 6 invalid blade faces"):
        with pytest.raises(ValueError, match="at least one attached"):
            RogerMoreau(propeller, bemt)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_model_preserves_cuda_device_and_complex_dtype() -> None:
    propeller = _propeller("cuda")
    model = RogerMoreau(propeller, _bemt(propeller))
    model.run(
        [[2.0, 0.8, 0.6]],
        psd_frequencies_hz=[1000.0],
        frequency_bands_hz=[[900.0, 1100.0]],
        retain_source_terms=True,
    )

    assert model.spl.device.type == "cuda"
    assert model.source_s_qq_native.device.type == "cuda"
    assert model.l_te.device.type == "cuda"
    assert model.l_te.dtype == torch.complex64


@pytest.mark.parametrize(
    "bands",
    [
        torch.tensor([[900.0, 1100.0], [450.0, 550.0]]),
        torch.tensor([[450.0, 600.0], [550.0, 700.0]]),
        torch.tensor([[500.0, 500.0]]),
    ],
)
def test_frequency_band_validation(bands: torch.Tensor) -> None:
    propeller = _propeller()
    model = RogerMoreau(propeller, _bemt(propeller))
    with pytest.raises(ValueError):
        model.run(
            torch.tensor([[2.0, 0.8, 0.6]]),
            frequency_bands_hz=bands,
        )


def test_log_frequency_quadrature_integrates_one_hz_constant_spectrum() -> None:
    propeller = _propeller()
    model = RogerMoreau(propeller, _bemt(propeller))
    bands = torch.tensor([[1000.0, 1001.0]], dtype=propeller.dtype)
    _, angular_weights = model._band_quadrature(bands)

    torch.testing.assert_close(
        4.0 * torch.sum(angular_weights),
        torch.tensor(8.0 * np.pi, dtype=propeller.dtype),
        rtol=2.0e-6,
        atol=2.0e-6,
    )


def test_run_integrates_constant_spectrum_and_weights_a_at_nodes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    propeller = _propeller()
    model = RogerMoreau(propeller, _bemt(propeller))
    native_level = 2.25
    bands = torch.tensor(
        [[1000.0, 1001.0], [1800.0, 2400.0]],
        dtype=propeller.dtype,
    )

    def constant_spectrum(
        omega_observer: torch.Tensor,
        geometry: object,
        doppler: torch.Tensor,
        *,
        retain_source_terms: bool,
    ) -> SimpleNamespace:
        del doppler, retain_source_terms
        observer_count = int(geometry.observers.shape[0])
        return SimpleNamespace(
            s_bb_native=torch.full(
                (observer_count, omega_observer.numel()),
                native_level,
                dtype=propeller.dtype,
                device=propeller.device,
            ),
            source_s_qq_native=None,
            l_te=None,
            source_s_bb_native=None,
        )

    monkeypatch.setattr(model, "_evaluate_frequencies", constant_spectrum)
    model.run(
        [[2.0, 0.8, 0.6]],
        psd_frequencies_hz=[1000.0],
        frequency_bands_hz=bands,
    )

    quadrature_frequencies, angular_weights = model._band_quadrature(bands)
    expected_band_power = (
        4.0
        * native_level
        * torch.sum(
            angular_weights,
            dim=-1,
        )
    )
    a_weight_power = torch.pow(
        quadrature_frequencies.new_tensor(10.0),
        a_weighting_db(quadrature_frequencies) / 10.0,
    )
    expected_a_weighted_power = (
        4.0
        * native_level
        * torch.sum(
            angular_weights * a_weight_power,
            dim=-1,
        )
    )

    torch.testing.assert_close(
        model.band_pressure_squared_pa2[0],
        expected_band_power,
    )
    torch.testing.assert_close(
        model.band_a_weighted_pressure_squared_pa2[0],
        expected_a_weighted_power,
    )
    torch.testing.assert_close(
        model.band_pressure_squared_pa2[0, 0],
        torch.tensor(8.0 * np.pi * native_level, dtype=propeller.dtype),
        rtol=2.0e-6,
        atol=2.0e-6,
    )


def test_frequency_chunking_matches_individual_frequency_evaluations() -> None:
    propeller = _propeller()
    model = RogerMoreau(propeller, _bemt(propeller))
    observer = torch.tensor([[2.0, 0.8, 0.6]], dtype=propeller.dtype)
    geometry = model._geometry.evaluate(observer)
    doppler = model._doppler_factor(geometry)
    omega = (
        2.0
        * torch.pi
        * torch.linspace(
            300.0,
            3000.0,
            17,
            dtype=propeller.dtype,
        )
    )

    with torch.inference_mode():
        chunked = model._evaluate_frequencies(
            omega,
            geometry,
            doppler,
            retain_source_terms=True,
        )
        individual = [
            model._evaluate_frequencies(
                frequency[None],
                geometry,
                doppler,
                retain_source_terms=True,
            )
            for frequency in omega
        ]

    torch.testing.assert_close(
        chunked.s_bb_native,
        torch.cat([item.s_bb_native for item in individual], dim=1),
    )
    torch.testing.assert_close(
        chunked.source_s_qq_native,
        torch.cat([item.source_s_qq_native for item in individual], dim=0),
    )
    torch.testing.assert_close(
        chunked.l_te,
        torch.cat([item.l_te for item in individual], dim=0),
    )
    torch.testing.assert_close(
        chunked.source_s_bb_native,
        torch.cat([item.source_s_bb_native for item in individual], dim=0),
    )
