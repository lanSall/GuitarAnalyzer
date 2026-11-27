"""Local repeated-attack validation must not accept steady ringing or stale pitches."""
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments.attack_gate import attack_evidence, validate_repeat
from experiments.cnn_analyzer import CnnAnalyzer, ROOT
from guitar_hmi.sources import RingBuffer


class RepeatGateTests(unittest.TestCase):
    def test_offline_ablation_uses_same_repeat_rule_without_changing_candidates(self):
        from experiments.gate_study import rescore, rescore_local
        take = dict(records=[dict(expected=[6, 0])] * 3, diagnostics=[
            dict(stage="accepted", time=0, midi=40, string=6, fret=0, rise_db=10, local_rms_rise_db=10),
            dict(stage="rise_rejected", time=.3, midi=40, string=6, fret=0, rise_db=1, local_rms_rise_db=4),
            dict(stage="rise_rejected", time=.6, midi=45, string=5, fret=0, rise_db=1, local_rms_rise_db=4)])
        self.assertEqual(rescore(take, 6)["exact"], 1)
        self.assertEqual(rescore_local(take)["exact"], 2)
        self.assertEqual(rescore_local(take)["accepted"], 2)
        self.assertEqual(take["diagnostics"][1]["stage"], "rise_rejected")

    def test_continuing_tone_is_not_a_fresh_attack(self):
        sr = 48000
        t = np.arange(sr) / sr
        audio = .1 * np.sin(2 * np.pi * 82.4 * t)
        evidence = attack_evidence(audio, sr, .5)
        self.assertLess(evidence["local_rms_rise_db"], 3)
        self.assertFalse(validate_repeat(40, 40, .3, evidence["local_rms_rise_db"]))

    def test_attack_and_live_window_evidence_match(self):
        sr = 48000
        t = np.arange(sr) / sr
        audio = .05 * np.sin(2 * np.pi * 196 * t)
        audio[sr // 2:] *= 3
        full = attack_evidence(audio, sr, .5)
        frame = round(.016 * sr)
        short = audio[sr // 2 - 6 * frame:sr // 2 + 3 * frame]
        local = attack_evidence(short, sr, 6 * frame / sr)
        self.assertAlmostEqual(full["local_rms_rise_db"], local["local_rms_rise_db"])
        self.assertTrue(validate_repeat(55, 55, .3, local["local_rms_rise_db"]))

    def test_rejects_other_pitch_bounce_and_stale_notes(self):
        self.assertFalse(validate_repeat(55, 40, .3, 20))
        self.assertFalse(validate_repeat(40, 40, .04, 20))
        self.assertFalse(validate_repeat(40, 40, 1, 20))
        self.assertTrue(validate_repeat(40, 40, .3, 3))

    @unittest.skipUnless((ROOT / "models/string_model.pt").exists(), "requires local weights")
    def test_live_exception_needs_previous_pitch_and_local_attack(self):
        import torch
        torch.set_num_threads(1)
        analyzer = CnnAnalyzer(48000, local_repeat=True)
        analyzer.onsets.scan = lambda ring: []
        ring = RingBuffer(48000)
        t = np.arange(36000) / 48000
        signal = .1 * np.sin(2 * np.pi * 196 * t).astype(np.float32)
        signal[:24000] *= .2
        ring.write(signal)
        # The preceding pitch is fixed to the prediction of the same real CNN input.
        from experiments.compare_pitch import cnn_pitch, aligned_window
        midi = cnn_pitch(analyzer.predictor, aligned_window(signal, .5))[0][0]
        string = next(s for s, opened in {1:64, 2:59, 3:55, 4:50, 5:45, 6:40}.items()
                      if (s, midi - opened) in analyzer.predictor.board.positions)
        analyzer.tab.add(.2, {6-string: midi-{1:64,2:59,3:55,4:50,5:45,6:40}[string]}, {6-string: 1})
        analyzer.waiting = [24000]
        with patch("experiments.cnn_analyzer._level_db", return_value=10):
            frame = analyzer.process(ring)
        self.assertEqual(len(frame.events), 1)
        self.assertEqual(analyzer.counts["repeat_rescued"], 1)
        self.assertTrue(analyzer.diagnostics[-1]["repeat_validated"])


if __name__ == "__main__":
    unittest.main()
