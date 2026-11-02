import math
import unittest

import torch

from LFProp.Analyze.acoustic_metrics import (
    spl_spectrum_to_overall_level,
    time_domain_to_spl_spectrum,
)


class AcousticMetricsTests(unittest.TestCase):
    def test_padded_spectrum_matches_explicit_padding_on_each_axis(self) -> None:
        generator = torch.Generator().manual_seed(7)
        for time_dim in (0, 1, -1):
            with self.subTest(time_dim=time_dim):
                pressure = torch.randn(7, 9, generator=generator, dtype=torch.float64)
                frequencies, spl = time_domain_to_spl_spectrum(
                    pressure, 0.01, time_dim=time_dim, frequency_bin_width=5.0
                )
                axis = time_dim % pressure.ndim
                count = pressure.shape[axis]
                padded_shape = list(pressure.shape)
                padded_shape[axis] = 20
                padded = pressure.new_zeros(padded_shape)
                padded.narrow(axis, 0, count).copy_(pressure)
                expected = torch.fft.rfft(padded, dim=axis).abs() / math.sqrt(
                    count * 20
                )
                scale = pressure.new_ones(11)
                scale[1:-1] = math.sqrt(2.0)
                shape = [1, 1]
                shape[axis] = 11
                expected *= scale.reshape(shape)
                expected = 20.0 * torch.log10(expected.clamp_min(1e-15) / 20e-6)
                torch.testing.assert_close(spl, expected)
                torch.testing.assert_close(frequencies, torch.arange(11).double() * 5)

    def test_invalid_spectral_inputs_raise_value_error(self) -> None:
        cases = [
            (torch.tensor(1.0), {}),
            (torch.empty(0), {}),
            (torch.ones(4), {"time_dim": 1}),
            (torch.ones(4), {"sample_spacing": 0.0}),
            (torch.ones(4), {"sample_spacing": float("nan")}),
            (torch.ones(4), {"frequency_bin_width": 0.0}),
            (torch.ones(4), {"frequency_bin_width": float("inf")}),
        ]
        for pressure, options in cases:
            with self.subTest(options=options, shape=pressure.shape):
                arguments = {"sample_spacing": 0.01, **options}
                with self.assertRaises(ValueError):
                    time_domain_to_spl_spectrum(pressure, **arguments)

    def test_zero_padding_preserves_overall_level(self) -> None:
        sample_count = 60
        sample_spacing = 1.0 / 6000.0
        time = torch.arange(sample_count, dtype=torch.float64) * sample_spacing
        pressure = 0.3 * torch.sin(2.0 * math.pi * 200.0 * time)

        native_frequencies, native_spl = time_domain_to_spl_spectrum(
            pressure,
            sample_spacing,
            frequency_bin_width=None,
        )
        padded_frequencies, padded_spl = time_domain_to_spl_spectrum(
            pressure,
            sample_spacing,
            frequency_bin_width=20.0,
        )

        native_level = spl_spectrum_to_overall_level(
            native_spl,
            native_frequencies,
        )
        padded_level = spl_spectrum_to_overall_level(
            padded_spl,
            padded_frequencies,
        )
        expected_level = 20.0 * math.log10((0.3 / math.sqrt(2.0)) / 20.0e-6)

        self.assertGreater(padded_frequencies.numel(), native_frequencies.numel())
        self.assertAlmostEqual(native_level.item(), expected_level, places=10)
        self.assertAlmostEqual(padded_level.item(), expected_level, places=10)


if __name__ == "__main__":
    unittest.main()
