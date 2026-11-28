"""Stable history can inform timbre without changing attack/pitch decisions."""
import copy
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

import numpy as np
import torch

from experiments.context_decisions.cancellation import cancel_ringing
from experiments.context_decisions.phase import RingingCancellationAnalyzer


class CancellationSignalTests(unittest.TestCase):
    def test_old_waveform_is_suppressed_without_fitting_away_a_new_attack(self):
        t = np.arange(21600)/48000-.2
        background = sum(.03/(i+1)*np.exp(-(i+1)*t)*np.sin(2*np.pi*f*t+.3*i)
                         for i,f in enumerate((98.,147.,247.))).astype(np.float32)
        target = (.04*np.sin(2*np.pi*196*t)*(t>=0)).astype(np.float32)
        original = background+target
        saved = original.copy()
        empty,evidence = cancel_ringing(background)
        found,new_evidence = cancel_ringing(original)
        np.testing.assert_array_equal(original,saved)
        np.testing.assert_array_equal(found[:9600],original[:9600])
        np.testing.assert_allclose(found-empty,target,atol=2e-8)
        self.assertEqual(evidence,new_evidence)
        self.assertGreater(evidence['explained_pre_energy'],.95)
        self.assertLess(float(np.mean(empty[9600:]**2)),float(np.mean(background[9600:]**2))*.1)

    def test_silence_boundaries_invalid_audio_and_strength(self):
        audio = np.zeros(21600,np.float32)
        cleaned,evidence = cancel_ringing(audio)
        np.testing.assert_array_equal(audio,cleaned)
        self.assertEqual(evidence['partials'],0)
        self.assertEqual(evidence['explained_pre_energy'],0.)
        for bad in (audio.reshape(2,-1),audio[:1000]):
            with self.assertRaisesRegex(ValueError,'170 ms'):
                cancel_ringing(bad)
        for strength in (-.1,1.1):
            with self.assertRaises(ValueError):
                cancel_ringing(audio,strength=strength)
        audio[-1] = np.nan
        with self.assertRaisesRegex(ValueError,'finite'):
            cancel_ringing(audio)


class CancellationPolicyTests(unittest.TestCase):
    def setUp(self):
        self.a = object.__new__(RingingCancellationAnalyzer)
        self.a.sr,self.a.post = 48000,12000
        self.a.counts = Counter()
        self.a.predictor = SimpleNamespace(board=SimpleNamespace(pitch_ids={50:0,40:1},
            allowed=torch.tensor([[False,False,False,True,True,False],
                                  [False,False,False,False,False,True]])),
            string_probs=Mock(side_effect=[{4:.4,5:.6},{4:.7,5:.3}]))
        self.ring = SimpleNamespace(get_range=Mock(return_value=np.zeros(21600,np.float32)))
        self.decision = dict(midi=50,string=5,fret=5,accepted=True,rise_db=2.,pitch_score=.9,
                             repeat_validated=False,context_rescued=False)
        self.evidence = dict(partials=3,explained_pre_energy=.98)

    def review(self):
        with patch('experiments.context_decisions.phase.cancel_ringing',
                   return_value=(np.zeros(21600,np.float32),self.evidence)):
            return self.a._review_string(np.zeros(16800,np.float32),self.ring,48000,self.decision)

    def test_only_string_and_fret_change_with_same_pitch_and_acceptance(self):
        original = copy.deepcopy(self.decision)
        revised = self.review()
        self.assertEqual(self.decision,original)
        self.assertEqual((revised['string'],revised['fret']),(4,0))
        for field in ('midi','accepted','pitch_score','rise_db','repeat_validated','context_rescued'):
            self.assertEqual(revised[field],original[field])
        self.ring.get_range.assert_called_once_with(38400,60000)
        self.assertEqual(revised['reason'],'phase_string_review')

    def test_rejected_unknown_and_unambiguous_notes_never_fit_background(self):
        for changes in (dict(accepted=False),dict(midi=39),dict(midi=40)):
            self.decision.update(changes)
            self.assertIsNone(self.review())
            self.decision['accepted'] = True
        self.a.predictor.string_probs.assert_not_called()
        self.ring.get_range.assert_not_called()

    def test_strong_raw_choices_and_previous_string_corrections_are_preserved(self):
        self.a.predictor.string_probs.side_effect = None
        self.a.predictor.string_probs.return_value = {4:.96,5:.04}
        self.assertIsNone(self.review())
        self.a.predictor.string_probs.return_value = {4:.6,5:.4}
        # V3 has already changed raw string4 to string5; cancellation must keep it.
        self.assertIsNone(self.review())
        self.ring.get_range.assert_not_called()

    def test_poor_or_nonfinite_history_fit_and_weak_alternatives_keep_previous_choice(self):
        for explained in (.94,float('nan')):
            self.evidence['explained_pre_energy'] = explained
            self.a.predictor.string_probs.side_effect = [{4:.4,5:.6}]
            self.assertIsNone(self.review())
        self.evidence['explained_pre_energy'] = .98
        self.a.predictor.string_probs.side_effect = [{4:.4,5:.6},{4:.54,5:.46}]
        self.assertIsNone(self.review())

    def test_fit_failure_keeps_previous_decision_without_disrupting_live_analysis(self):
        with patch('experiments.context_decisions.phase.cancel_ringing',side_effect=np.linalg.LinAlgError('fit failed')):
            self.assertIsNone(self.a._review_string([],self.ring,48000,self.decision))
        self.assertEqual(self.a.counts['phase_fit_unavailable'],1)

    @unittest.skipUnless(Path('models/string_model.pt').exists() and
                         Path('models/experiments/context_notes.pt').exists() and
                         Path('models/experiments/pluck_cnn_v1.pt').exists(),'requires local weights')
    def test_new_factory_keeps_v3_and_uses_only_the_same_three_weights(self):
        from guitar_hmi.analyzer_options import make_analyzer,describe_analyzer
        import torch
        allowed = {Path(p).resolve() for p in ('models/string_model.pt',
                    'models/experiments/context_notes.pt', 'models/experiments/pluck_cnn_v1.pt')}
        load = torch.load
        def only_active_weights(path, *args, **kwargs):
            self.assertIn(Path(path).resolve(), allowed, 'unpromoted checkpoint loaded')
            return load(path, *args, **kwargs)
        with patch('torch.load',side_effect=only_active_weights):
            chosen = make_analyzer('cnn_plucks_v4',48000)
        previous = make_analyzer('cnn_plucks_v3',48000)
        self.assertIsInstance(chosen,RingingCancellationAnalyzer)
        self.assertNotIsInstance(previous,RingingCancellationAnalyzer)
        self.assertEqual(chosen.post,12000)
        self.assertEqual(chosen.onsets.threshold,.7)
        new = describe_analyzer(chosen,'cnn_plucks_v4')
        old = describe_analyzer(previous,'cnn_plucks_v3')
        self.assertEqual(new['model_files'],old['model_files'])
        self.assertEqual(new['configuration']['decision_policy'],'ringing-cancellation-strings-v1')
        self.assertEqual(new['configuration']['phase_cancellation']['minimum_explained_pre_energy'],.95)
        self.assertTrue(new['configuration']['phase_cancellation']['preserve_prior_string_corrections'])


if __name__ == '__main__':
    unittest.main()
