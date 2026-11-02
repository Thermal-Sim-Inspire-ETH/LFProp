"""Spectral post-processing utilities for aeroacoustic pressure signals."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import torch
from numpy.typing import NDArray

ArrayLike = NDArray[np.floating] | Sequence[float]

__all__ = [
    "get_downward_hemisphere_acoustic_intensity",
    "get_oaspl_contour_area",
    "get_weighted_mean_oaspl",
    "a_weighting_db",
    "power_ratio_to_spl",
    "spl_spectrum_to_overall_level",
    "time_domain_to_spl_spectrum",
]


def _one_sided_rms_spectrum(
    pressure: torch.Tensor,
    sample_spacing: float,
    time_dim: int,
    frequency_bin_width: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return frequencies and one-sided RMS pressure amplitudes.

    Args:
        pressure: Time-domain acoustic pressure.
        sample_spacing: Time between samples in seconds.
        time_dim: Dimension containing time samples.
        frequency_bin_width: Maximum frequency-bin width in Hz. Signals with
            wider native bins are zero-padded; finer native resolution is kept.
    """
    pressure = torch.as_tensor(pressure)
    if not pressure.is_floating_point():
        pressure = pressure.to(torch.get_default_dtype())
    if pressure.ndim == 0:
        raise ValueError("pressure must have at least one dimension.")
    if not -pressure.ndim <= time_dim < pressure.ndim:
        raise ValueError("time_dim is outside the pressure dimensions.")
    time_dim = time_dim % pressure.ndim
    sample_count = int(pressure.shape[time_dim])
    fft_sample_count = sample_count
    sample_spacing = float(sample_spacing)
    if sample_count == 0:
        raise ValueError("pressure must contain at least one time sample.")
    if not math.isfinite(sample_spacing) or sample_spacing <= 0.0:
        raise ValueError("sample_spacing must be finite and positive.")

    if frequency_bin_width is not None:
        frequency_bin_width = float(frequency_bin_width)
        if not math.isfinite(frequency_bin_width) or frequency_bin_width <= 0.0:
            raise ValueError("frequency_bin_width must be finite and positive.")
        required_sample_count = math.ceil(1.0 / (frequency_bin_width * sample_spacing))
        if required_sample_count > sample_count:
            fft_sample_count = required_sample_count

    frequencies = torch.fft.rfftfreq(
        fft_sample_count,
        d=sample_spacing,
        dtype=pressure.dtype,
        device=pressure.device,
    )
    # Parseval normalization for a signal of ``sample_count`` physical samples
    # transformed with an optionally larger, zero-padded FFT. Dividing by the
    # FFT length would reduce integrated mean-square pressure as padding grows.
    normalization = math.sqrt(sample_count * fft_sample_count)
    rms_amplitude = (
        torch.abs(torch.fft.rfft(pressure, n=fft_sample_count, dim=time_dim))
        / normalization
    )

    one_sided_scale = torch.ones(
        frequencies.shape,
        dtype=pressure.dtype,
        device=pressure.device,
    )
    if fft_sample_count % 2 == 0:
        one_sided_scale[1:-1] = math.sqrt(2.0)
    else:
        one_sided_scale[1:] = math.sqrt(2.0)
    scale_shape = [1] * pressure.ndim
    scale_shape[time_dim] = frequencies.numel()
    rms_amplitude = rms_amplitude * one_sided_scale.reshape(scale_shape)
    return frequencies, rms_amplitude


def _rms_amplitude_to_spl(
    rms_amplitude: torch.Tensor,
    p_ref: float,
) -> torch.Tensor:
    """Convert RMS pressure amplitudes to SPL."""
    p_ref = float(p_ref)
    return 20.0 * torch.log10(rms_amplitude.clamp_min(1.0e-15) / p_ref)


def power_ratio_to_spl(
    power_ratio: torch.Tensor,
    *,
    floor: float | None = None,
) -> torch.Tensor:
    """Convert an acoustic pressure-squared ratio to SPL in dB."""
    power_ratio = torch.as_tensor(power_ratio)
    if not power_ratio.is_floating_point():
        power_ratio = power_ratio.to(torch.get_default_dtype())
    if floor is None:
        floor_value = torch.finfo(power_ratio.dtype).tiny
    else:
        floor_value = float(floor)
    return 10.0 * torch.log10(power_ratio.clamp_min(floor_value))


def time_domain_to_spl_spectrum(
    pressure: torch.Tensor,
    sample_spacing: float,
    p_ref: float = 20.0e-6,
    *,
    time_dim: int = -1,
    frequency_bin_width: float | None = 20.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert pressure histories to a one-sided RMS SPL spectrum.

    Args:
        pressure: Time-domain acoustic pressure in Pa.
        sample_spacing: Time between samples in seconds.
        p_ref: Reference acoustic pressure in Pa.
        time_dim: Dimension containing time samples.
        frequency_bin_width: Maximum frequency-bin width in Hz. Signals with
            wider native bins are zero-padded. Use ``None`` to retain the
            native FFT length. Default is 20 Hz.

    Returns:
        ``(frequencies, spl)`` where ``frequencies`` is one-dimensional and
        ``spl`` has the same dimensions as ``pressure`` except that the time
        dimension contains the non-negative FFT frequencies.
    """
    frequencies, rms_amplitude = _one_sided_rms_spectrum(
        pressure,
        sample_spacing,
        time_dim,
        frequency_bin_width=frequency_bin_width,
    )
    return frequencies, _rms_amplitude_to_spl(rms_amplitude, p_ref)


def a_weighting_db(frequencies: torch.Tensor) -> torch.Tensor:
    """Return the IEC A-weighting correction for frequencies in Hz."""
    frequencies = torch.as_tensor(frequencies)
    if not frequencies.is_floating_point():
        frequencies = frequencies.to(torch.get_default_dtype())

    frequency_squared = frequencies.square()
    frequency_1000_squared = frequencies.new_tensor(1000.0).square()

    def relative_response(frequency_squared_value: torch.Tensor) -> torch.Tensor:
        return (
            12194.0**2
            * frequency_squared_value.square()
            / (
                (frequency_squared_value + 20.6**2)
                * torch.sqrt(
                    (frequency_squared_value + 107.7**2)
                    * (frequency_squared_value + 737.9**2)
                )
                * (frequency_squared_value + 12194.0**2)
            )
        )

    response = relative_response(frequency_squared)
    response_1000 = relative_response(frequency_1000_squared)
    return 20.0 * torch.log10(response / response_1000)


def spl_spectrum_to_overall_level(
    spl: torch.Tensor,
    frequencies: torch.Tensor,
    *,
    weighted: bool = False,
    frequency_dim: int = -1,
) -> torch.Tensor:
    """Integrate an SPL spectrum into OSPL or A-weighted OASPL.

    Args:
        spl: Sound pressure level spectrum in dB.
        frequencies: One-dimensional frequency vector in Hz.
        weighted: Apply A-weighting when True.
        frequency_dim: Dimension of ``spl`` corresponding to ``frequencies``.

    Returns:
        Overall level in dB with the frequency dimension removed.
    """
    spl = torch.as_tensor(spl)
    if not spl.is_floating_point():
        spl = spl.to(torch.get_default_dtype())
    frequency_dim = frequency_dim % spl.ndim
    frequencies = torch.as_tensor(
        frequencies,
        dtype=spl.dtype,
        device=spl.device,
    )
    level_spectrum = spl
    if weighted:
        weighting_shape = [1] * spl.ndim
        weighting_shape[frequency_dim] = frequencies.numel()
        level_spectrum = spl + a_weighting_db(frequencies).reshape(weighting_shape)

    power_ratio = torch.pow(10.0, level_spectrum / 10.0)
    return power_ratio_to_spl(
        torch.sum(power_ratio, dim=frequency_dim),
    )


def get_downward_hemisphere_acoustic_intensity(
    mean_square_pressure: ArrayLike,
    radius: float,
    density: float,
    speed_of_sound: float,
    weights: ArrayLike | None = None,
) -> float:
    r"""Evaluate the downward-hemisphere contribution to acoustic intensity.

    With no weights, samples have equal area. Otherwise ``weights`` must be
    nonnegative normalized hemisphere quadrature weights matching the samples.
    The surface
    integral covers only the downstream ``x < 0`` hemisphere, while the normalization retains the
    requested full-sphere denominator ``4*pi*r^2*rho*c``.
    """

    pressure_squared = np.asarray(mean_square_pressure, dtype=float)
    radius = float(radius)
    density = float(density)
    speed_of_sound = float(speed_of_sound)
    if pressure_squared.ndim != 1 or pressure_squared.size == 0:
        raise ValueError("mean_square_pressure must be a non-empty vector.")
    if not np.all(np.isfinite(pressure_squared)) or np.any(pressure_squared < 0.0):
        raise ValueError("mean_square_pressure must be finite and non-negative.")
    for name, value in (
        ("radius", radius),
        ("density", density),
        ("speed_of_sound", speed_of_sound),
    ):
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and positive.")

    if weights is None:
        hemisphere_mean = float(np.mean(pressure_squared))
    else:
        quadrature_weights = np.asarray(weights, dtype=float)
        if (
            quadrature_weights.shape != pressure_squared.shape
            or not np.all(np.isfinite(quadrature_weights))
            or np.any(quadrature_weights < 0.0)
            or not np.isclose(np.sum(quadrature_weights), 1.0, rtol=1e-12, atol=1e-12)
        ):
            raise ValueError(
                "weights must match samples, be finite and nonnegative, and sum to one."
            )
        hemisphere_mean = float(np.dot(pressure_squared, quadrature_weights))
    surface_integral = 2.0 * np.pi * radius**2 * hemisphere_mean
    return surface_integral / (4.0 * np.pi * radius**2 * density * speed_of_sound)


def get_oaspl_contour_area(
    oaspl_grid: ArrayLike,
    target_level: float,
    size: float,
    weight_below: float,
) -> float:
    """Compute weighted area where OASPL >= target_level.

    The area is clipped to the data bounds and split at x = 0 with
    a separate weight for the x < 0 region.

    Args:
        oaspl_grid: Two-dimensional, mirrored OASPL map.
        target_level: OASPL level threshold.
        size: Size of the observer domain [-size, size] x [-size, size].
        weight_below: Weight factor for area below x = 0.

    Returns:
        Weighted contour area in the observer plane.
    """

    from matplotlib.figure import Figure
    from shapely.geometry import Polygon, box

    z_grid = np.asarray(oaspl_grid, dtype=float)
    if z_grid.ndim != 2:
        raise ValueError("oaspl_grid must be a two-dimensional array.")
    ny, nx = z_grid.shape

    # Create coordinate arrays matching z_grid shape.
    x_range_plot = np.linspace(-size, size, nx)
    y_range_plot = np.linspace(-size, size, ny)
    x_vals, y_vals = np.meshgrid(x_range_plot, y_range_plot)

    # Define bounding boxes for clipping.
    x_min, x_max = x_vals.min(), x_vals.max()
    y_min, y_max = y_vals.min(), y_vals.max()

    # Box for x < 0 and x >= 0 (box(minx, miny, maxx, maxy)).
    bottom_half_box = box(x_min, y_min, 0.0, y_max)
    top_half_box = box(0.0, y_min, x_max, y_max)

    # Extract filled contours; levels pick the region inside the target iso-line.
    max_val = max(z_grid.max(), target_level + 1)
    fig = Figure()
    ax = fig.subplots()
    contour_set = ax.contourf(x_vals, y_vals, z_grid, levels=[target_level, max_val])

    area_above = 0.0
    area_below = 0.0

    # Process geometry; contourf returns paths for the target level.
    for path in contour_set.get_paths():
        # Convert paths to Shapely polygons
        # Each path might have multiple 'polygons' (islands or holes)
        for coords in path.to_polygons():
            if len(coords) < 3:
                continue

            poly = Polygon(coords)
            if not poly.is_valid:
                poly = poly.buffer(0)

            # Clip the polygon to the split boxes.
            poly_below = poly.intersection(bottom_half_box)
            poly_above = poly.intersection(top_half_box)

            area_below += poly_below.area
            area_above += poly_above.area

    # Calculate final weighted metric.
    weighted_area = (area_below * weight_below) + area_above

    return weighted_area


def get_weighted_mean_oaspl(
    oaspl_grid: ArrayLike,
    size: float,
    weight_below: float,
) -> float:
    """Return the spatial mean OASPL, averaging acoustic energy over area."""

    levels_db = np.asarray(oaspl_grid, dtype=float)
    if levels_db.ndim != 2:
        raise ValueError("oaspl_grid must be a two-dimensional array.")
    if not np.all(np.isfinite(levels_db)):
        raise ValueError("oaspl_grid must contain only finite values.")

    ny, nx = levels_db.shape
    x = np.linspace(-size, size, nx)
    y = np.linspace(-size, size, ny)
    weights = np.where(y < 0.0, weight_below, 1.0)[:, np.newaxis]
    power_ratio = np.power(10.0, levels_db / 10.0)

    weighted_power = np.trapezoid(
        np.trapezoid(power_ratio * weights, x=x, axis=1),
        x=y,
    )
    weighted_area = np.trapezoid(
        np.trapezoid(np.broadcast_to(weights, levels_db.shape), x=x, axis=1),
        x=y,
    )
    return float(10.0 * np.log10(weighted_power / weighted_area))
