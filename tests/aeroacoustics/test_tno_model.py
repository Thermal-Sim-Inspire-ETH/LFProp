from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from FastBEMT import TNO, Environment, Propeller, Simulation
from FastBEMT.Aeroacoustics._tno import (
    boundary_layer_thickness,
    tno_blade_surface_spectrum,
)


def _propeller(n_blades: int = 2) -> Propeller:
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
    return Propeller(
        {
            "r": np.array([0.10, 0.16, 0.22]),
            "chord": np.array([0.050, 0.042, 0.034]),
            "twist": np.array([28.0, 21.0, 15.0]),
            "sweep": np.array([0.000, 0.002, 0.004]),
            "rake": np.array([0.000, 0.001, 0.002]),
            "airfoils": np.repeat(airfoil[None, :, :], section_count, axis=0),
            "n_blades": n_blades,
            "hub_radius": 0.05,
            "tip_radius": 0.27,
        },
        Environment(),
        Simulation(
            revolutions=2,
            timesteps_per_revolution=12,
            device="cpu",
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


def _bemt(propeller: Propeller) -> _SolvedBEMT:
    section_count = propeller.n_sections
    data: dict[str, np.ndarray] = {
        "angle_of_attack_deg": np.array([5.0, 4.0, 3.0]),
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
    return _SolvedBEMT(propeller, pd.DataFrame(data))


def test_boundary_layer_thickness_uses_compressible_drela_relation() -> None:
    momentum = torch.tensor([2.0e-4], dtype=torch.float64)
    displacement = torch.tensor([4.0e-4], dtype=torch.float64)
    shape = torch.tensor([2.0], dtype=torch.float64)
    edge_mach = torch.tensor([0.2], dtype=torch.float64)

    actual = boundary_layer_thickness(
        momentum,
        displacement,
        shape,
        edge_mach,
        validate=True,
    )
    h_k = (shape - 0.290 * edge_mach.square()) / (1.0 + 0.113 * edge_mach.square())
    expected = momentum * (3.15 + 1.72 / (h_k - 1.0)) + displacement
    torch.testing.assert_close(actual, expected)


def test_tno_kernel_matches_openfast_equation_golden_value() -> None:
    spectrum = tno_blade_surface_spectrum(
        torch.tensor([2.0 * torch.pi * 1000.0], dtype=torch.float64),
        torch.tensor([50.0], dtype=torch.float64),
        torch.tensor([[1.0, 1.0]], dtype=torch.float64),
        torch.tensor([[0.005, 0.005]], dtype=torch.float64),
        torch.tensor([[0.004, 0.004]], dtype=torch.float64),
        torch.tensor([[0.45, 0.30]], dtype=torch.float64),
        density=1.225,
        kinematic_viscosity=1.5e-5,
        sound_speed=343.0,
        quadrature_order=32,
        validate=True,
    )
    expected = torch.tensor(
        [[[7.558625510478798e-12, 5.039083673652532e-12]]],
        dtype=torch.float64,
    )
    torch.testing.assert_close(spectrum, expected, rtol=1.0e-6, atol=0.0)


def test_tno_outputs_components_retained_sources_and_batching() -> None:
    propeller = _propeller()
    model = TNO(propeller, _bemt(propeller), quadrature_order=16)
    observers = torch.tensor(
        [[2.0, 0.8, 0.6], [-1.5, 1.2, 0.7]],
        dtype=propeller.dtype,
    )
    kwargs = {
        "psd_frequencies_hz": [500.0, 1000.0],
        "frequency_bands_hz": [[450.0, 550.0], [900.0, 1100.0]],
        "retain_source_terms": True,
    }
    model.run(observers, **kwargs)

    assert model.stationary_surface_spectrum_native.shape == (2, 3, 2)
    assert model.observer_surface_spectrum_native.shape == (2, 2, 2)
    assert model.pressure_psd_pa2_hz.shape == (2, 2)
    assert model.band_surface_pressure_squared_pa2.shape == (2, 2, 2)
    assert model.spl.shape == (2, 2)
    assert model.ospl.shape == (2,)
    assert model.source_surface_spectrum_native.shape == (2, 12, 3, 2, 2, 2)
    assert model.directivity_factor.shape == (12, 3, 2, 2)
    torch.testing.assert_close(
        model.pressure_psd_pa2_hz,
        4.0 * torch.pi * model.observer_surface_spectrum_native.sum(dim=-1),
    )
    total_component_power = sum(model.component_power_ratio.values())
    torch.testing.assert_close(
        total_component_power,
        model.band_pressure_squared_pa2 / float(model.environment.p_ref) ** 2,
    )

    full_psd = model.pressure_psd_pa2_hz.clone()
    full_source = model.source_surface_spectrum_native.clone()
    model.run(observers, observer_batch_size=1, **kwargs)
    torch.testing.assert_close(model.pressure_psd_pa2_hz, full_psd)
    torch.testing.assert_close(model.source_surface_spectrum_native, full_source)


def test_tno_two_blades_double_one_blade_power_on_axis() -> None:
    one_propeller = _propeller(n_blades=1)
    two_propeller = _propeller(n_blades=2)
    one = TNO(one_propeller, _bemt(one_propeller), quadrature_order=12)
    two = TNO(two_propeller, _bemt(two_propeller), quadrature_order=12)
    kwargs = {
        "psd_frequencies_hz": [1000.0],
        "frequency_bands_hz": [[900.0, 1100.0]],
    }
    one.run([[2.0, 0.0, 0.0]], **kwargs)
    two.run([[2.0, 0.0, 0.0]], **kwargs)

    torch.testing.assert_close(
        two.pressure_psd_pa2_hz,
        2.0 * one.pressure_psd_pa2_hz,
        rtol=2.0e-5,
        atol=0.0,
    )
