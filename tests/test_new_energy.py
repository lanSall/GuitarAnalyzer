"""Checks for the offline pre-pluck suppression experiment."""
import unittest

import torch

from guitar_hmi.inference_features import new_energy_spectrogram
from experiments.context_notes import ROOT
from Training.data import SAMPLE_RATE, STORE_SAMPLES
from Training.features import log_filterbank, spectrogram, N_FFT


class NewEnergyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_silent_background_preserves_original_features(self):
        x = torch.randn(2, STORE_SAMPLES)
        x[:, :4800] = 0
        bank = log_filterbank()
        torch.testing.assert_close(new_energy_spectrogram(x, bank, 4800), spectrogram(x, bank))

    def test_silence_is_finite_and_has_expected_shape(self):
        bank = log_filterbank()
        x = torch.zeros(1, STORE_SAMPLES)
        out = new_energy_spectrogram(x, bank, 4800)
        self.assertEqual(out.shape, spectrogram(x, bank).shape)
        self.assertTrue(torch.isfinite(out).all())

    def test_background_suppression_increases_new_tone_relative_strength(self):
        t = torch.arange(STORE_SAMPLES) / SAMPLE_RATE
        x = torch.sin(2 * torch.pi * 82.4 * t)
        x[4800:] += .25 * torch.sin(2 * torch.pi * 370 * t[4800:])
        bank = log_filterbank()
        bin_freqs = torch.fft.rfftfreq(N_FFT, 1 / SAMPLE_RATE)
        centers = bank @ bin_freqs
        bass, upper = (int((centers - f).abs().argmin()) for f in [82.4, 370])
        raw = spectrogram(x[None], bank)[0, 0].mean(dim=1)
        new = new_energy_spectrogram(x[None], bank, 4800)[0, 0].mean(dim=1)
        self.assertGreater(float(new[upper] - new[bass]), float(raw[upper] - raw[bass]))


if __name__ == '__main__':
    unittest.main()
