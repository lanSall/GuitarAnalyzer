"""Selective pitch review preserves established decisions and allowed positions."""
import copy
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from experiments.context_decisions.analyzer import SelectiveContextAnalyzer
from experiments.context_decisions.strings import attack_string_review


class DecisionTests(unittest.TestCase):
    @unittest.skipUnless(Path("models/experiments/pluck_cnn_v1.pt").exists()
                         and Path("models/experiments/context_notes.pt").exists()
                         and Path("models/string_model.pt").exists(), "requires local weights")
    def test_new_factory_is_opt_in_and_records_policy_and_three_unchanged_models(self):
        from guitar_hmi.analyzer_options import make_analyzer,describe_analyzer
        chosen = make_analyzer("cnn_plucks_v2",48000)
        original = make_analyzer("cnn_plucks",48000)
        self.assertIsInstance(chosen,SelectiveContextAnalyzer)
        self.assertNotIsInstance(original,SelectiveContextAnalyzer)
        self.assertTrue(chosen.refine_strings and chosen.picking_only)
        self.assertEqual(chosen.post,12000)
        record = describe_analyzer(chosen,"cnn_plucks_v2")
        self.assertEqual(len(record["model_files"]),3)
        self.assertEqual(record["configuration"]["context_min_rise_db"],3.)
        self.assertEqual(chosen.onsets.threshold,.7)
    def setUp(self):
        self.a = object.__new__(SelectiveContextAnalyzer)
        self.a.refine_strings = False
        self.a.counts = Counter()
        self.a._fallback_prediction = Mock(return_value=dict(new_note=True, midi=60,
            string=2, fret=1, pitch_score=.9))
        self.base = dict(midi=59, string=2, fret=0, pitch_score=.85,
            rise_db=-1., accepted=False, repeat_validated=False, context_rescued=False)

    def review(self, decision):
        with patch("experiments.context_decisions.analyzer._level_db", side_effect=[9., 5.]):
            return self.a._review_prediction([], None, 48000, None, None, decision)

    def test_ordinary_accepted_predictions_are_preserved_without_context_inference(self):
        choice = dict(self.base, accepted=True, rise_db=8.)
        self.assertIsNone(self.review(choice))
        self.a._fallback_prediction.assert_not_called()

    def test_context_corrects_an_exception_only_repeat_to_a_different_supported_pitch(self):
        choice = dict(self.base, accepted=True, repeat_validated=True)
        original = copy.deepcopy(choice)
        revised = self.review(choice)
        self.assertEqual(choice, original)
        self.assertEqual((revised["midi"], revised["string"], revised["fret"]), (60, 2, 1))
        self.assertTrue(revised["accepted"])
        self.assertFalse(revised["repeat_validated"])
        self.assertEqual(self.a.counts["repeat_pitch_corrected"], 1)

    def test_rejected_candidate_needs_both_strong_context_and_pitch_level_rise(self):
        self.assertTrue(self.review(self.base)["accepted"])
        self.assertEqual(self.a.counts["context_gate_rescued"], 1)
        self.a._fallback_prediction.return_value["pitch_score"] = .6
        self.assertIsNone(self.review(self.base))
        self.a._fallback_prediction.return_value["pitch_score"] = .9
        with patch("experiments.context_decisions.analyzer._level_db", side_effect=[6., 5.]):
            self.assertIsNone(self.a._review_prediction([], None, 48000, None, None, self.base))
        self.a._fallback_prediction.return_value = None
        self.assertIsNone(self.review(self.base))

    def test_matching_repeat_pitch_does_not_get_overridden(self):
        self.a._fallback_prediction.return_value["midi"] = 59
        self.assertIsNone(self.review(dict(self.base, accepted=True, repeat_validated=True)))

    def test_string_refinement_cannot_change_pitch_acceptance_or_time(self):
        self.a.refine_strings = True
        self.a.predictor = object()
        choice = dict(self.base, accepted=True, rise_db=7.)
        evidence = dict(string=3, raw={3:.45, 2:.55}, residual={3:.9, 2:.1})
        with patch("experiments.context_decisions.strings.attack_string_review", return_value=evidence):
            revised = self.review(choice)
        self.assertEqual(revised["midi"], choice["midi"])
        self.assertEqual(revised["accepted"], choice["accepted"])
        self.assertEqual((revised["string"], revised["fret"]), (3, 4))
        self.assertEqual(revised["reason"], "attack_string_corrected")

    def test_unknown_or_unambiguous_pitches_never_run_the_alternative_string_view(self):
        predictor = SimpleNamespace(board=SimpleNamespace(pitch_ids={40:0},
            allowed=torch.tensor([[False,False,False,False,False,True]])), string_probs=Mock())
        self.assertIsNone(attack_string_review(predictor, np.zeros(16800,np.float32), 39))
        self.assertIsNone(attack_string_review(predictor, np.zeros(16800,np.float32), 40))
        predictor.string_probs.assert_not_called()

    @unittest.skipUnless(Path("models/string_model.pt").exists(), "requires local shared weights")
    def test_second_string_view_preserves_strong_raw_predictions(self):
        from Training.predictor import StringPredictor
        predictor = StringPredictor(Path("models/string_model.pt"))
        # D3 permits open D and A fret5. Strong raw evidence must be preserved.
        with patch.object(predictor, "string_probs", return_value={4:.95,5:.05}), \
             patch("experiments.context_decisions.strings.new_energy_spectrogram") as features:
            self.assertIsNone(attack_string_review(predictor, np.zeros(16800,np.float32), 50))
        features.assert_not_called()

    @unittest.skipUnless(Path("models/string_model.pt").exists(), "requires local shared weights")
    def test_alternative_view_masks_impossible_positions_and_requires_strong_evidence(self):
        from Training.predictor import StringPredictor
        predictor = StringPredictor(Path("models/string_model.pt"))
        clip = np.zeros(16800, np.float32)
        with patch.object(predictor, "string_probs", return_value={3:.6,4:.4}), \
             patch.object(predictor.model, "embed", return_value=torch.zeros(1,1)), \
             patch.object(predictor.model, "string_logits", return_value=torch.tensor([[1000.,0.,0.,3.,0.,0.]])):
            reviewed = attack_string_review(predictor, clip, 55)
        self.assertEqual(reviewed["string"], 4)
        self.assertEqual(set(reviewed["residual"]), {3,4})
        with patch.object(predictor, "string_probs", return_value={3:.6,4:.4}), \
             patch.object(predictor.model, "embed", return_value=torch.zeros(1,1)), \
             patch.object(predictor.model, "string_logits", return_value=torch.tensor([[1000.,0.,0.,.1,0.,0.]])):
            self.assertIsNone(attack_string_review(predictor, clip, 55))


if __name__ == "__main__":
    unittest.main()
