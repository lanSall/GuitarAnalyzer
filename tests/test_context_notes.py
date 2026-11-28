"""Before/after contrast, no-note decoding and synthetic source isolation."""
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
from collections import Counter

import torch

from experiments.context_notes.model import ContextNet, context_features, ContextPredictor, FORMAT, SETTINGS
from experiments.context_notes.data import split_sources, ContextMixer
from Training.features import log_filterbank
from Training.data import STORE_SAMPLES
from Training.model import Fretboard


class ContextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_feature_channels_share_scale_and_respond_to_previous_audio(self):
        bank = log_filterbank()
        audio = torch.randn(1, STORE_SAMPLES)
        first = context_features(audio, bank)
        changed = audio.clone()
        changed[:, :4800] = 0
        second = context_features(changed, bank)
        self.assertEqual(first.shape[1], 3)
        self.assertEqual(first.shape[-1], 16)
        self.assertFalse(torch.equal(first[:, 0], second[:, 0]))
        self.assertTrue(torch.isfinite(context_features(torch.zeros_like(audio), bank)).all())
        self.assertTrue((first >= 0).all() and (first <= 1).all())
        with self.assertRaises(ValueError):
            context_features(audio[:, :100], bank)

    def test_no_attack_head_and_position_decoding(self):
        bank = log_filterbank()
        net = ContextNet(bank.shape[0], 1)
        for parameter in net.parameters():
            parameter.data.zero_()
        net.pitch_head.bias.data[1] = 10
        bundle = dict(format=FORMAT, settings=SETTINGS, positions=[[6, 0]],
                      state_dict=net.state_dict(), training_manifest=[])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.pt'
            torch.save(bundle, path)
            predictor = ContextPredictor(path)
            self.assertFalse(predictor.predict([])['new_note'])
            predictor.model.pitch_head.bias.data[:] = torch.tensor([10., 0.])
            found = predictor.predict([])
            self.assertEqual((found['midi'], found['string'], found['fret']), (40, 6, 0))

    def test_splits_exclude_derived_and_evaluation_clips(self):
        rows = [dict(session='old', string=6, fret=0), dict(session='held', string=6, fret=0),
                dict(session='ring_old', string=6, fret=0),
                dict(session='other', exercise='repeat_low_e', string=6, fret=0)]
        with patch('experiments.context_notes.data.load_rows', return_value=rows):
            train, val = split_sources(Path('.'), 'held')
        self.assertEqual(train, [rows[0]])
        self.assertEqual(val, [rows[1]])

    def test_mix_labels_match_available_positions_and_no_attack_masks_string(self):
        rows = [dict(string=6, fret=0), dict(string=1, fret=2)]
        board = Fretboard({(6, 0), (1, 2)})
        with patch('experiments.context_notes.data.load_clips', return_value=torch.randn(2, 100800)*.01):
            mixer = ContextMixer(rows, board)
        a, p, s = mixer.batch(64, torch.Generator().manual_seed(1))
        self.assertEqual(a.shape, (64, STORE_SAMPLES))
        self.assertTrue((s[p == 2] == -100).all())
        self.assertTrue((s[p == 0] == 5).all())
        self.assertTrue((s[p == 1] == 0).all())
        self.assertTrue((p == 2).any())
        self.assertTrue(torch.isfinite(a).all())

    def test_context_fallback_requires_ringing_and_uses_existing_string_probabilities(self):
        from experiments.context_notes.analyzer import ContextFallbackAnalyzer
        analyzer = object.__new__(ContextFallbackAnalyzer)
        analyzer.sr = 48000
        analyzer.tab = SimpleNamespace(notes=[SimpleNamespace(time=.5)])
        analyzer.strings = [SimpleNamespace(active=False)]
        analyzer.counts = Counter()
        analyzer.context = SimpleNamespace(predict=lambda clip: dict(new_note=True, midi=45,
            string=6, fret=5, pitch_score=.9))
        analyzer.predictor = SimpleNamespace(string_probs=lambda clip, midi: {5:.8, 6:.2})
        self.assertIsNone(analyzer._fallback_prediction([], None, 48000))
        analyzer.strings[0].active = True
        found = analyzer._fallback_prediction([], None, 48000)
        self.assertEqual((found['string'], found['fret']), (5, 0))
        self.assertIsNone(analyzer._fallback_prediction([], None, 3*48000))
        analyzer.context.predict = lambda clip: dict(new_note=False)
        self.assertIsNone(analyzer._fallback_prediction([], None, 48000))
        self.assertEqual(analyzer.counts['context_no_note'], 1)

    @unittest.skipUnless(Path('models/experiments/context_notes.pt').exists() and Path('models/string_model.pt').exists(),
                         'requires local experiment weights')
    def test_context_option_uses_separate_weights_and_keeps_repeat_mode(self):
        from guitar_hmi.analyzer_options import make_analyzer
        from experiments.context_notes.analyzer import ContextFallbackAnalyzer
        analyzer = make_analyzer('cnn_context', 48000)
        self.assertIsInstance(analyzer, ContextFallbackAnalyzer)
        self.assertTrue(analyzer.local_repeat)
        self.assertTrue(analyzer.picking_only)
        self.assertEqual(analyzer.mode, 'picking')
        self.assertEqual(analyzer.post, 12000)


if __name__ == '__main__':
    unittest.main()
