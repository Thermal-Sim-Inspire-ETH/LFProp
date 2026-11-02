"""Check meridian quadrature against analytic surface integrals."""

import numpy as np
import pytest

from LFProp.Analyze.acoustic_metrics import get_downward_hemisphere_acoustic_intensity
from LFProp.Analyze.observers import (
    axisymmetric_downward_hemisphere,
    fibonacci_downward_hemisphere,
)


def test_meridian_geometry_and_axisymmetric_surface_integral():
    radius = 1.88
    observers, weights = axisymmetric_downward_hemisphere(radius, 20)
    np.testing.assert_allclose(np.linalg.norm(observers, axis=1), radius)
    assert np.all(observers[:, 1] < 0)
    assert np.all(observers[:, 2] == 0)
    assert np.all(observers[:, 0] < 0)
    mu = observers[:, 0] / radius
    # Integral over x < 0: full azimuth, mu spans [-1, 0].
    # The odd term detects accidentally including the upstream hemisphere.
    pressure_squared = 2 + mu + 3 * mu**2 + 5 * mu**4
    actual = get_downward_hemisphere_acoustic_intensity(
        pressure_squared, radius, 1.25, 340, weights=weights
    )
    assert actual == pytest.approx((2 - 0.5 + 1 + 1) / (2 * 1.25 * 340))


def test_constant_field_preserves_original_normalization():
    _, weights = axisymmetric_downward_hemisphere(2, 20)
    weighted = get_downward_hemisphere_acoustic_intensity(
        np.full(20, 9.0), 2, 1.2, 343, weights=weights
    )
    original = get_downward_hemisphere_acoustic_intensity(
        np.full(200, 9.0), 2, 1.2, 343
    )
    assert weighted == pytest.approx(original)


@pytest.mark.parametrize("weights", [[1], [0.2, 0.2], [-1, 2], [np.nan, 1]])
def test_invalid_quadrature_weights(weights):
    with pytest.raises(ValueError, match="weights"):
        get_downward_hemisphere_acoustic_intensity([1, 2], 2, 1.2, 343, weights=weights)


def test_fibonacci_observers_cover_downstream_hemisphere():
    observers = fibonacci_downward_hemisphere(1.88, 200)
    assert np.all(observers[:, 0] < 0)
    np.testing.assert_allclose(np.linalg.norm(observers, axis=1), 1.88)
    assert observers[:, 1].min() < 0 < observers[:, 1].max()
    assert observers[:, 2].min() < 0 < observers[:, 2].max()
