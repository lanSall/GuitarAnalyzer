"""Verify comparison alignment and metrics do not conceal pitch regressions."""
import unittest
from unittest.mock import patch

import numpy as np

from experiments.compare_pitch import aligned_window, comparison_counts, compare_replay
from Training.data import STORE_SAMPLES


class PitchComparisonTests(unittest.TestCase):
    def test_window_pads_boundaries_and_preserves_onset(self):
        audio = np.arange(6000, dtype=np.float32)
        window = aligned_window(audio, 0)
        self.assertEqual(len(window), STORE_SAMPLES)
        np.testing.assert_array_equal(window[:4800], 0)
        np.testing.assert_array_equal(window[4800:10800], audio)
        np.testing.assert_array_equal(window[10800:], 0)

    def test_counts_report_fixes_regressions_and_misses(self):
        records = [dict(truth=45, dsp=40, cnn=45, cnn_top3=[45]),
                   dict(truth=45, dsp=45, cnn=40, cnn_top3=[40, 45]),
                   dict(truth=45, dsp=None, cnn=None, cnn_top3=[])]
        result = comparison_counts(records)
        self.assertEqual(result["expected"], 3)
        self.assertEqual(result["paired"], 2)
        self.assertEqual(result["cnn_fixes_dsp"], 1)
        self.assertEqual(result["cnn_breaks_dsp"], 1)
        self.assertEqual(result["dsp_correct"], 1)
        self.assertEqual(result["cnn_correct"], 1)

    def test_cnn_uses_same_event_alignment_even_when_pitch_is_wrong(self):
        takes = [("test", np.zeros(48000, np.float32), 48000, [(5, 0), (4, 0)], None)]
        with patch("experiments.compare_pitch.replay_notes", return_value=[(.2, (5, 0)), (.6, (4, 0))]), \
             patch("experiments.compare_pitch.cnn_pitch", side_effect=[[(50, .9)], [(45, .9)]]):
            result = compare_replay(takes, object())
        self.assertEqual(result["counts"]["dsp_correct"], 2)
        self.assertEqual(result["counts"]["cnn_correct"], 0)
        self.assertEqual(result["counts"]["cnn_breaks_dsp"], 2)


if __name__ == "__main__":
    unittest.main()
