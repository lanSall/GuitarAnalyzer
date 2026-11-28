"""Independent support must not turn a weak ringing prediction into an attack."""
import copy
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from experiments.context_decisions.agreement import (PitchAgreementAnalyzer,
    matched_evidence, earlier_string_review)


class AgreementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.a = object.__new__(PitchAgreementAnalyzer)
        self.a.use_agreement = True
        self.a.use_early_strings = False
        self.a.counts = Counter()
        self.a.sr = 48000
        self.a.post = 12000
        self.a.predictor = SimpleNamespace(board=SimpleNamespace(pitch_ids={43:0}),
            string_probs=Mock(return_value={6:1.}))
        self.a._fallback_prediction = Mock(return_value=dict(new_note=True, midi=43,
            string=6, fret=3, pitch_score=.75))
        self.ring = SimpleNamespace(get_range=Mock(return_value=np.zeros(21600, np.float32)))
        self.base = dict(midi=50, string=4, fret=0, pitch_score=.9, rise_db=-1.,
            accepted=False, repeat_validated=False, context_rescued=False)
        self.evidence = dict(ranked=[dict(midi=43, score=2.),dict(midi=44, score=1.)])

    def review(self):
        with patch('experiments.context_decisions.agreement.matched_evidence', return_value=self.evidence), \
             patch('experiments.context_decisions.agreement._level_db', side_effect=[3.,2.]):
            return self.a._review_rejected([], self.ring, 48000, None, None, self.base)

    def test_rescue_requires_independent_pitch_agreement_and_keeps_input_immutable(self):
        original = copy.deepcopy(self.base)
        revised = self.review()
        self.assertEqual(self.base, original)
        self.assertEqual((revised['midi'], revised['string'], revised['fret']), (43,6,3))
        self.assertTrue(revised['accepted'] and revised['context_rescued'])
        self.assertEqual(self.a.counts['spectral_context_agreement'], 1)
        self.ring.get_range.assert_called_once_with(38400, 60000)
        self.evidence['ranked'][0]['midi'] = 42
        self.assertIsNone(self.review())

    def test_weak_context_ambiguous_spectrum_and_zero_energy_do_not_pass(self):
        self.a._fallback_prediction.return_value['pitch_score'] = .69
        self.assertIsNone(self.review())
        self.a._fallback_prediction.return_value['pitch_score'] = .75
        self.evidence['ranked'][0]['score'] = 1.1
        self.assertIsNone(self.review())
        for item in self.evidence['ranked']:
            item['score'] = 0.
        self.assertIsNone(self.review())

    def test_preserves_accepted_pitches_and_requires_the_existing_ringing_restrictions(self):
        self.base['accepted'] = True
        self.assertIsNone(self.review())
        self.a._fallback_prediction.assert_not_called()
        self.base['accepted'] = False
        self.a._fallback_prediction.return_value = None
        self.assertIsNone(self.review())
        self.a._fallback_prediction.return_value = dict(new_note=True,midi=80,pitch_score=.99)
        self.assertIsNone(self.review())
        self.ring.get_range.assert_not_called()

    def test_matching_spectra_support_a_new_note_over_a_different_ringing_note(self):
        sr = 48000
        t = np.arange(21600)/sr
        audio = (.03*np.sin(2*np.pi*246.94165*t)).astype(np.float32)
        local = np.maximum(t-.2,0)
        # Several partials keep the new pitch distinct from a single sine/overtone.
        audio += sum(.08/h*np.sin(2*np.pi*97.99886*h*local) * (t>=.2) for h in range(1,7))
        found = matched_evidence(audio)
        self.assertEqual(found['ranked'][0]['midi'], 43)
        self.assertGreater(found['ranked'][0]['score'], 1.3*found['ranked'][1]['score'])
        silent = matched_evidence(np.zeros(21600,np.float32))
        self.assertEqual(silent['ranked'][0]['score'], 0.)
        with self.assertRaisesRegex(ValueError, 'Need 170 ms'):
            matched_evidence(audio[:12000])

    def test_string_review_bypasses_unknown_unambiguous_and_strong_raw_choices(self):
        predictor = SimpleNamespace(board=SimpleNamespace(pitch_ids={40:0,50:1},
            allowed=torch.tensor([[False,False,False,False,False,True],
                                  [False,False,False,True,True,False]])),
            string_probs=Mock(return_value={4:.96,5:.04}))
        clip = np.zeros(16800,np.float32)
        self.assertIsNone(earlier_string_review(predictor,clip,39))
        self.assertIsNone(earlier_string_review(predictor,clip,40))
        predictor.string_probs.assert_not_called()
        self.assertIsNone(earlier_string_review(predictor,clip,50))

    @unittest.skipUnless(Path('models/string_model.pt').exists(), 'requires local weights')
    def test_early_view_masks_impossible_strings_and_rejects_uncertain_alternatives(self):
        from Training.predictor import StringPredictor
        predictor = StringPredictor(Path('models/string_model.pt'))
        clip = np.zeros(16800,np.float32)
        with patch.object(predictor,'string_probs',return_value={3:.89,4:.11}), \
             patch.object(predictor.model,'embed',return_value=torch.zeros(1,1)), \
             patch.object(predictor.model,'string_logits',return_value=torch.tensor([[1000.,0.,0.,3.,0.,0.]])):
            found = earlier_string_review(predictor,clip,55)
        self.assertEqual(found['string'],4)
        self.assertEqual(set(found['earlier']),{3,4})
        with patch.object(predictor,'string_probs',return_value={3:.89,4:.11}), \
             patch.object(predictor.model,'embed',return_value=torch.zeros(1,1)), \
             patch.object(predictor.model,'string_logits',return_value=torch.tensor([[1000.,0.,0.,.2,0.,0.]])):
            self.assertIsNone(earlier_string_review(predictor,clip,55))

    @unittest.skipUnless(Path('models/experiments/pluck_cnn_v1.pt').exists() and
                         Path('models/experiments/context_notes.pt').exists() and
                         Path('models/string_model.pt').exists(), 'requires local weights')
    def test_new_factory_is_separate_and_records_the_three_existing_weights_and_policy(self):
        from guitar_hmi.analyzer_options import make_analyzer,describe_analyzer
        selected = make_analyzer('cnn_plucks_v3',48000)
        previous = make_analyzer('cnn_plucks_v2',48000)
        self.assertIsInstance(selected,PitchAgreementAnalyzer)
        self.assertNotIsInstance(previous,PitchAgreementAnalyzer)
        self.assertEqual(selected.post,12000)
        self.assertEqual(selected.onsets.threshold,.7)
        new = describe_analyzer(selected,'cnn_plucks_v3')
        old = describe_analyzer(previous,'cnn_plucks_v2')
        self.assertEqual(new['model_files'], old['model_files'])
        self.assertEqual(new['configuration']['decision_policy'],'spectral-context-agreement-v1')
        self.assertEqual(new['configuration']['spectral_min_ratio'],1.3)
        self.assertEqual(new['configuration']['early_string_frames'],8)


if __name__ == '__main__':
    unittest.main()
