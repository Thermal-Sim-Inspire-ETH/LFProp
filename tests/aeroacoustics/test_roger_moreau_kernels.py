"""Focused tests for the private Roger--Moreau tensor kernels."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from scipy import special

from FastBEMT.Aeroacoustics._roger_moreau import (
    chase_howe_wall_pressure_psd,
    corrected_strip_pressure_psd,
    fresnel_cs,
    native_sbb_band_power,
    native_sbb_to_one_sided_psd_hz,
    roger_moreau_l_te,
    spanwise_pressure_spectrum,
)


def _scipy_l_te(
    theta_a: np.ndarray,
    theta_b_phase: np.ndarray,
    theta_b_denominator: np.ndarray,
) -> np.ndarray:
    """Direct SciPy reference with the removable difference limit restored."""
    theta_a, theta_b_phase, theta_b_denominator = np.broadcast_arrays(
        theta_a,
        theta_b_phase,
        theta_b_denominator,
    )
    difference = theta_a - theta_b_phase
    scaled_root = (2.0 / math.sqrt(math.pi)) * np.sqrt(
        2j * theta_a.astype(np.complex128)
    )

    difference_term = np.empty(theta_a.shape, dtype=np.complex128)
    at_limit = difference == 0.0
    difference_term[at_limit] = scaled_root[at_limit]
    away_from_limit = ~at_limit
    difference_term[away_from_limit] = np.sqrt(
        theta_a[away_from_limit] / difference[away_from_limit] + 0j
    ) * special.erf(np.sqrt(2j * difference[away_from_limit].astype(np.complex128)))

    theta_a_term = special.erf(np.sqrt(2j * theta_a.astype(np.complex128)))
    return (
        np.exp(2j * theta_b_phase)
        / (1j * theta_b_denominator)
        * (np.exp(-2j * theta_b_phase) * difference_term - theta_a_term + 1.0)
    )


@pytest.mark.parametrize(
    ("dtype", "rtol", "atol"),
    [
        (torch.float32, 2.0e-5, 3.0e-7),
        (torch.float64, 3.0e-13, 3.0e-15),
    ],
)
def test_fresnel_cs_matches_scipy(
    dtype: torch.dtype,
    rtol: float,
    atol: float,
) -> None:
    """The real Cephes port agrees with SciPy through both branches."""
    branch = math.sqrt(2.5625)
    values_np = np.concatenate(
        (
            np.array(
                [
                    -100.0,
                    -branch * (1.0 + 1.0e-8),
                    -branch,
                    -branch * (1.0 - 1.0e-8),
                    -1.0e-12,
                    0.0,
                    1.0e-12,
                    branch * (1.0 - 1.0e-8),
                    branch,
                    branch * (1.0 + 1.0e-8),
                    100.0,
                ]
            ),
            np.linspace(-12.0, 12.0, 257),
        )
    )
    values = torch.tensor(values_np, dtype=dtype)

    actual_s, actual_c = fresnel_cs(values)
    expected_s, expected_c = special.fresnel(values_np)

    assert actual_s.dtype == dtype
    assert actual_c.dtype == dtype
    torch.testing.assert_close(
        actual_s,
        torch.tensor(expected_s, dtype=dtype),
        rtol=rtol,
        atol=atol,
    )
    torch.testing.assert_close(
        actual_c,
        torch.tensor(expected_c, dtype=dtype),
        rtol=rtol,
        atol=atol,
    )


@pytest.mark.parametrize(
    ("dtype", "rtol", "atol"),
    [
        (torch.float32, 8.0e-4, 2.0e-5),
        (torch.float64, 2.0e-11, 2.0e-12),
    ],
)
def test_l_te_matches_scipy_and_broadcasts(
    dtype: torch.dtype,
    rtol: float,
    atol: float,
) -> None:
    """Eq. 17 matches complex SciPy erf for signed phase values."""
    theta_a_np = np.array([1.0e-6, 0.03, 0.8, 3.0, 40.0])[:, None]
    theta_b_phase_np = np.array([-4.0, -0.2, 1.0e-5, 0.03, 0.9, 3.0, 60.0])[None, :]
    theta_b_denominator_np = np.array([4.5, 0.7, 0.2, 0.4, 1.4, 4.0, 61.0])[None, :]

    actual = roger_moreau_l_te(
        torch.tensor(theta_a_np, dtype=dtype),
        torch.tensor(theta_b_phase_np, dtype=dtype),
        torch.tensor(theta_b_denominator_np, dtype=dtype),
    )
    expected = _scipy_l_te(
        theta_a_np,
        theta_b_phase_np,
        theta_b_denominator_np,
    )
    complex_dtype = torch.complex64 if dtype == torch.float32 else torch.complex128

    assert actual.shape == (5, 7)
    assert actual.dtype == complex_dtype
    torch.testing.assert_close(
        actual,
        torch.tensor(expected, dtype=complex_dtype),
        rtol=rtol,
        atol=atol,
    )


def test_l_te_has_exact_removable_difference_limit() -> None:
    """The ``theta_a - theta_b == 0`` path is finite and analytic."""
    theta_a = torch.tensor(
        [1.0e-8, 1.0e-3, 1.0, 100.0],
        dtype=torch.float64,
    )
    denominator = theta_a + 0.25
    actual = roger_moreau_l_te(theta_a, theta_a, denominator)
    expected = _scipy_l_te(
        theta_a.numpy(),
        theta_a.numpy(),
        denominator.numpy(),
    )

    assert torch.all(torch.isfinite(actual))
    torch.testing.assert_close(
        actual,
        torch.tensor(expected, dtype=torch.complex128),
        rtol=2.0e-13,
        atol=2.0e-13,
    )


def test_l_te_preserves_zero_frequency_pole() -> None:
    """The corrected denominator is not epsilon-clamped at low frequency."""
    denominator = torch.tensor(
        [1.0e-5, 1.0e-7, 1.0e-9],
        dtype=torch.float64,
    )
    theta_a = 1.7 * denominator
    theta_b_phase = 0.8 * denominator

    response = roger_moreau_l_te(
        theta_a,
        theta_b_phase,
        denominator,
    )

    torch.testing.assert_close(
        denominator * response,
        torch.full_like(response, -1j),
        rtol=0.0,
        atol=2.0e-5,
    )


@pytest.mark.parametrize("bad_denominator", [0.0, -1.0])
def test_l_te_rejects_nonpositive_corrected_denominator(
    bad_denominator: float,
) -> None:
    """The outer denominator contract is enforced explicitly."""
    with pytest.raises(ValueError, match="strictly positive"):
        roger_moreau_l_te(
            torch.tensor(1.0),
            torch.tensor(0.5),
            torch.tensor(bad_denominator),
            validate=True,
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_chase_howe_wall_pressure_psd_formula_and_shapes(
    dtype: torch.dtype,
) -> None:
    """The Chase--Howe kernel is even in frequency and broadcasts."""
    omega = torch.tensor([-500.0, 0.0, 500.0], dtype=dtype)[:, None]
    displacement = torch.tensor([8.0e-4, 1.3e-3], dtype=dtype)[None, :]
    wall_shear = torch.tensor([2.0, 3.0], dtype=dtype)[None, :]
    velocity = torch.tensor([35.0, 50.0], dtype=dtype)[None, :]

    actual = chase_howe_wall_pressure_psd(
        omega,
        displacement,
        wall_shear,
        velocity,
    )
    reduced = torch.abs(omega) * displacement / velocity
    expected = (
        2.0
        * reduced.square()
        * wall_shear.square()
        * displacement
        / (velocity * (reduced.square() + 0.0144).pow(1.5))
    )

    assert actual.shape == (3, 2)
    assert actual.dtype == dtype
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual[0], actual[2])
    assert torch.count_nonzero(actual[1]) == 0


def test_spanwise_pressure_spectrum_formula_and_broadcasting() -> None:
    """Sqq includes the restored Corcos spanwise correlation length."""
    phi_pp = torch.tensor([[0.2, 0.5]], dtype=torch.float64)
    omega = torch.tensor([[10.0], [25.0], [80.0]], dtype=torch.float64)
    convection_velocity = torch.tensor(32.0, dtype=torch.float64)

    actual = spanwise_pressure_spectrum(
        phi_pp,
        omega,
        convection_velocity,
    )
    expected = 1.6 * convection_velocity / torch.abs(omega) * phi_pp / math.pi

    assert actual.shape == (3, 2)
    torch.testing.assert_close(actual, expected)


def test_spanwise_pressure_spectrum_rejects_zero_frequency() -> None:
    """Sqq is undefined at DC before taking the complete model limit."""
    with pytest.raises(ValueError, match="strictly positive"):
        spanwise_pressure_spectrum(
            torch.tensor(1.0),
            torch.tensor(0.0),
            torch.tensor(20.0),
            validate=True,
        )


def test_strip_sbb_keeps_native_eq4_normalization() -> None:
    """Eq. 4 and the later physical-PSD factor four stay separated."""
    omega = torch.tensor([300.0, 700.0], dtype=torch.float64)[:, None]
    chord = torch.tensor([0.08, 0.12, 0.17], dtype=torch.float64)[None, :]
    normal_distance = torch.tensor(4.0, dtype=torch.float64)
    sound_speed = torch.tensor(343.0, dtype=torch.float64)
    sigma_squared = torch.tensor(25.0, dtype=torch.float64)
    strip_width = torch.tensor(0.015, dtype=torch.float64)
    l_te_abs_squared = torch.tensor(0.7, dtype=torch.float64)
    sqq = torch.tensor(0.03, dtype=torch.float64)

    native_sbb = corrected_strip_pressure_psd(
        omega,
        chord,
        normal_distance,
        sound_speed,
        sigma_squared,
        strip_width,
        l_te_abs_squared,
        sqq,
    )
    expected_native = (
        1.0
        / (8.0 * math.pi)
        * (
            omega * chord * normal_distance / (2.0 * sound_speed * sigma_squared)
        ).square()
        * strip_width
        * l_te_abs_squared
        * sqq
    )

    assert native_sbb.shape == (2, 3)
    torch.testing.assert_close(native_sbb, expected_native)
    torch.testing.assert_close(
        native_sbb_to_one_sided_psd_hz(native_sbb),
        8.0 * math.pi * expected_native,
    )

    angular_bandwidth = torch.tensor(2.0 * math.pi, dtype=torch.float64)
    torch.testing.assert_close(
        native_sbb_band_power(native_sbb, angular_bandwidth),
        4.0 * expected_native * angular_bandwidth,
    )


def test_kernels_reject_mixed_dtypes_and_incompatible_shapes() -> None:
    """Inputs do not silently cross devices, dtypes, or shape contracts."""
    with pytest.raises(TypeError, match="same dtype"):
        chase_howe_wall_pressure_psd(
            torch.tensor(10.0, dtype=torch.float32),
            torch.tensor(0.01, dtype=torch.float64),
            torch.tensor(2.0, dtype=torch.float32),
            torch.tensor(30.0, dtype=torch.float32),
        )

    with pytest.raises(ValueError, match="broadcast-compatible"):
        roger_moreau_l_te(
            torch.ones((2, 3)),
            torch.ones((4,)),
            torch.ones((2, 3)),
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_l_te_cpu_cuda_float32_parity() -> None:
    """The production complex64 path is consistent across CPU and CUDA."""
    theta_a = torch.logspace(-5, 2, 512, dtype=torch.float32)
    theta_b_phase = torch.linspace(-3.0, 80.0, 512, dtype=torch.float32)
    theta_b_denominator = torch.abs(theta_b_phase) + theta_a + 0.1

    expected = roger_moreau_l_te(
        theta_a,
        theta_b_phase,
        theta_b_denominator,
    )
    actual = roger_moreau_l_te(
        theta_a.cuda(),
        theta_b_phase.cuda(),
        theta_b_denominator.cuda(),
    ).cpu()

    torch.testing.assert_close(actual, expected, rtol=7.0e-4, atol=2.0e-5)
