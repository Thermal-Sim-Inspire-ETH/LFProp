import math
import unittest

import torch

from LFProp.Analyze.acoustic_metrics import (
    spl_spectrum_to_overall_level,
    time_domain_to_spl_spectrum,
)


class AcousticMetricsTests(unittest.TestCase):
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
