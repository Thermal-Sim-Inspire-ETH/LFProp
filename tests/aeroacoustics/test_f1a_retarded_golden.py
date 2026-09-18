from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from FastBEMT import Environment, Propeller, Simulation
from FastBEMT.Aeroacoustics.F1A import F1A


class _SteadyBEMTStub:
    """Minimal deterministic steady-loading provider for F1A regression tests."""

    def resolve_operating_point(
        self,
        rpm: float | None,
        v_inf: float | None,
    ) -> tuple[float, float]:
        del rpm, v_inf
        return 6000.0, 12.0

    def solution_for(self, rpm: float, v_inf: float) -> pd.DataFrame:
        del rpm, v_inf
        return pd.DataFrame(
            {
                "section_thrust": [1.2, 1.5, 1.3, 0.8],
                "section_torque": [0.014, 0.019, 0.017, 0.011],
            }
        )


@pytest.fixture
def f1a() -> F1A:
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
    propeller = Propeller(
        geometry,
        Environment(),
        Simulation(
            revolutions=2,
            timesteps_per_revolution=8,
            device="cpu",
        ),
    )
    return F1A(propeller, _SteadyBEMTStub())


@pytest.fixture
def observers() -> torch.Tensor:
    return torch.tensor(
        [
            [1.7, 0.4, 0.2],
            [-0.8, 1.3, -0.4],
        ],
        dtype=torch.float32,
    )


def test_f1a_source_terms_and_reception_times_preserve_golden_values(
    f1a: F1A,
    observers: torch.Tensor,
) -> None:
    """Freeze F1A source physics while checking canonical retarded layout."""
    source_reception_times = f1a._calculate_source_reception_times(observers)
    source_p_m, source_p_d = f1a._calculate_source_pressures(observers)

    assert source_reception_times.shape == (16, 4, 2, 2)
    torch.testing.assert_close(
        torch.stack(
            (
                source_reception_times[0, 0, 0, 0],
                source_reception_times[7, 2, 1, 0],
                source_reception_times[15, 3, 0, 1],
            )
        ),
        torch.tensor(
            [0.0051419069, 0.0139525365, 0.0228381529],
            dtype=f1a.dtype,
        ),
        rtol=1.0e-6,
        atol=1.0e-9,
    )
    torch.testing.assert_close(
        torch.stack(
            (
                source_p_m[0, 0, 0, 0],
                source_p_m[0, 7, 1, 2],
                source_p_m[1, 15, 0, 3],
            )
        ),
        torch.tensor(
            [-0.0057647056, 0.0107336631, -0.0092543010],
            dtype=f1a.dtype,
        ),
        rtol=1.0e-6,
        atol=1.0e-9,
    )
    torch.testing.assert_close(
        torch.stack(
            (
                source_p_d[0, 0, 0, 0],
                source_p_d[0, 7, 1, 2],
                source_p_d[1, 15, 0, 3],
            )
        ),
        torch.tensor(
            [0.0164405145, 0.0125066601, 0.0031814959],
            dtype=f1a.dtype,
        ),
        rtol=1.0e-6,
        atol=1.0e-9,
    )


def test_f1a_linear_interpolation_preserves_golden_values() -> None:
    """Freeze F1A's reception-time interpolation and source-power summation."""
    f1a = object.__new__(F1A)
    f1a.device = torch.device("cpu")
    observer_first_reception_times = torch.tensor(
        [
            [
                [[0.0, 0.1], [0.2, 0.3]],
                [[1.0, 1.1], [1.2, 1.3]],
                [[2.0, 2.1], [2.2, 2.3]],
                [[3.0, 3.1], [3.2, 3.3]],
            ]
        ],
        dtype=torch.float32,
    )
    observer_first_values = torch.zeros((1, 4, 2, 2, 2), dtype=torch.float32)
    for time_index in range(4):
        for blade_index in range(2):
            for section_index in range(2):
                observer_first_values[0, time_index, blade_index, section_index, 0] = (
                    100 * time_index + 10 * blade_index + section_index
                )
                observer_first_values[0, time_index, blade_index, section_index, 1] = (
                    -50 * time_index + 5 * blade_index + 2 * section_index
                )
    source_reception_times = observer_first_reception_times.permute(
        1, 3, 2, 0
    ).contiguous()
    source_values = observer_first_values.permute(1, 3, 2, 0, 4).contiguous()

    interpolated = f1a._interpolate_sources(
        torch.tensor([[0.65], [1.55], [2.45]], dtype=torch.float32),
        source_reception_times,
        source_values,
    )

    torch.testing.assert_close(
        interpolated,
        torch.tensor(
            [[[222.0, -86.0], [582.0, -266.0], [942.0, -446.0]]],
            dtype=torch.float32,
        ),
        rtol=0.0,
        atol=1.0e-5,
    )


def test_f1a_end_to_end_pressure_preserves_golden_waveform(
    f1a: F1A,
    observers: torch.Tensor,
) -> None:
    """Freeze final observer-time F1A pressures before pipeline extraction."""
    f1a.run(
        observers,
        observer_duration=0.01,
        n_observer_times=8,
        retain_source_terms=True,
    )

    expected_p_m = torch.tensor(
        [
            [
                0.0005519788,
                0.0232437402,
                0.0004723379,
                -0.0242452659,
                0.0005519728,
                0.0232437551,
                0.0004723365,
                -0.0242452659,
            ],
            [
                0.2175948322,
                -0.1203254461,
                -0.2025094628,
                0.1625334471,
                0.2175948322,
                -0.1203254163,
                -0.2025093883,
                0.1625332832,
            ],
        ],
        dtype=f1a.dtype,
    )
    expected_p_d = torch.tensor(
        [
            [
                0.1135066226,
                0.1148158908,
                0.1201745048,
                0.1187586933,
                0.1135066226,
                0.1148158833,
                0.1201745048,
                0.1187586933,
            ],
            [
                -0.0825645626,
                -0.1254784912,
                -0.0577580258,
                -0.0436018147,
                -0.0825645626,
                -0.1254785061,
                -0.0577580184,
                -0.0436018370,
            ],
        ],
        dtype=f1a.dtype,
    )
    expected_p_tot = torch.tensor(
        [
            [
                -0.0027610213,
                0.0212400109,
                0.0038272217,
                -0.0223061889,
                -0.0027610213,
                0.0212400258,
                0.0038272217,
                -0.0223061889,
            ],
            [
                0.1980576664,
                -0.1827765405,
                -0.1972400993,
                0.1819590330,
                0.1980576664,
                -0.1827765256,
                -0.1972400099,
                0.1819588393,
            ],
        ],
        dtype=f1a.dtype,
    )
    torch.testing.assert_close(f1a.p_m, expected_p_m, rtol=1.0e-6, atol=1.0e-8)
    torch.testing.assert_close(f1a.p_d, expected_p_d, rtol=1.0e-6, atol=1.0e-8)
    torch.testing.assert_close(
        f1a.p_tot,
        expected_p_tot,
        rtol=1.0e-6,
        atol=3.0e-8,
    )
    torch.testing.assert_close(
        f1a.ospl,
        torch.tensor([50.8411827, 72.5721893], dtype=f1a.dtype),
        rtol=1.0e-6,
        atol=1.0e-6,
    )
    torch.testing.assert_close(
        f1a.oaspl,
        torch.tensor([40.5195961, 62.7873230], dtype=f1a.dtype),
        rtol=1.0e-6,
        atol=1.0e-6,
    )
    assert f1a.source_reception_times.shape == (16, 4, 2, 2)
    assert f1a.source_p_m.shape == (16, 4, 2, 2)
    assert f1a.source_p_d.shape == (16, 4, 2, 2)
    assert f1a.observer_rotations == 1
    assert f1a.observer_duration == pytest.approx(0.01)
    assert f1a.n_observer_times == 8
    assert f1a.sample_spacing == pytest.approx(0.00125)


def test_f1a_coverage_limited_multi_period_grid_and_batching(
    f1a: F1A,
    observers: torch.Tensor,
) -> None:
    """Keep F1A's multi-period policy and canonical observer batching."""
    f1a.run(
        observers,
        observer_duration=0.02,
        n_observer_times=16,
        retain_source_terms=True,
    )
    full_source_reception_times = f1a.source_reception_times.clone()
    full_source_p_m = f1a.source_p_m.clone()
    full_source_p_d = f1a.source_p_d.clone()
    full_observer_times = f1a.observer_times.clone()
    full_p_tot = f1a.p_tot.clone()

    f1a.run(
        observers,
        observer_duration=0.02,
        n_observer_times=16,
        observer_batch_size=1,
        retain_source_terms=True,
    )

    assert f1a.observer_rotations == 2
    assert f1a.observer_duration == pytest.approx(0.02)
    assert f1a.n_observer_times == 16
    assert f1a.source_reception_times.shape == (16, 4, 2, 2)
    torch.testing.assert_close(
        f1a.source_reception_times,
        full_source_reception_times,
    )
    torch.testing.assert_close(f1a.source_p_m, full_source_p_m)
    torch.testing.assert_close(f1a.source_p_d, full_source_p_d)
    torch.testing.assert_close(f1a.observer_times, full_observer_times)
    torch.testing.assert_close(f1a.p_tot, full_p_tot)
