"""Peak competition must be streaming, bounded, and preserve timing/real repeats."""
import unittest
from unittest.mock import Mock,patch
from pathlib import Path
import tempfile
import numpy as np
import torch
from experiments.attack_refinement.peaks import PeakSelector

def peak(sample,score):
    return dict(sample=sample,score=score)

class PeakCompetitionTests(unittest.TestCase):
    def test_stronger_later_peak_replaces_weak_prepluck(self):
        picker=PeakSelector(60,100)
        self.assertEqual(picker.update([peak(200,.61)],240),[])
        self.assertEqual(picker.update([peak(250,.9)],300),[])
        self.assertEqual(picker.update([],350),[peak(250,.9)])

    def test_stronger_earlier_peak_and_equal_score_tie_keep_earlier_time(self):
        for later_score in (.7,.9):
            picker=PeakSelector(60,100)
            self.assertEqual(picker.update([peak(200,.9),peak(250,later_score)],350),[peak(200,.9)])
            self.assertEqual(picker.update([],1000),[])

    def test_real_repeats_at_gap_boundary_survive(self):
        picker=PeakSelector(60,100)
        self.assertEqual(picker.update([peak(200,.9),peak(260,.9)],360),
                         [peak(200,.9),peak(260,.9)])

    def test_peaks_are_not_emitted_before_lookahead_or_again_when_idle(self):
        picker=PeakSelector(60,100)
        self.assertEqual(picker.update([peak(200,.9)],299),[])
        self.assertEqual(picker.update([],300),[peak(200,.9)])
        self.assertEqual(picker.update([],300),[])
        self.assertEqual(picker.pending,[])

    def test_processing_chunks_gives_same_peak_sequence(self):
        peaks=[peak(200,.61),peak(250,.9),peak(305,.8),peak(400,.95),peak(460,.7)]
        picker=PeakSelector(60,100)
        expected=picker.update(peaks,1000)
        picker=PeakSelector(60,100)
        found=[]
        for p in peaks:
            found+=picker.update([p],p['sample']+40)
        found+=picker.update([],1000)
        self.assertEqual(found,expected)

    def test_optional_centroid_uses_only_prior_competing_peaks(self):
        picker=PeakSelector(80,120,centroid=True)
        self.assertEqual(picker.update([peak(200,.6),peak(250,.9)],320),[])
        chosen=picker.update([],370)
        self.assertEqual(chosen,[peak(230,.9)])
        # A later weaker tail does not move an already selected attack later.
        self.assertEqual(picker.update([peak(300,.7)],500),[])

class StreamingPeakTests(unittest.TestCase):
    def test_stress_scenes_are_repeatable_and_preserve_source_clips(self):
        from experiments.attack_refinement.stress import scenes
        rows=[dict(string=6,fret=0),dict(string=3,fret=0)]
        clips=np.zeros((2,100800),np.float32)
        clips[:,4800:]=np.sin(np.arange(96000)[None,:]*np.array([[.01],[.02]]))*.1
        original=clips.copy()
        first=list(scenes(rows,clips,3,2711))
        second=list(scenes(rows,clips,3,2711))
        self.assertEqual(first[0][1],[])
        self.assertTrue(first[1][1])
        for (a,e),(b,f) in zip(first,second):
            np.testing.assert_array_equal(a,b)
            self.assertEqual(e,f)
            self.assertTrue(np.isfinite(a).all())
            self.assertTrue(all(.3*48000 <= event['sample'] < 2.55*48000 for event in e))
        np.testing.assert_array_equal(clips,original)

    def test_competition_matches_across_chunks_resets_and_does_not_mutate_audio(self):
        from experiments.attack_refinement.peaks import ConfidencePeakDetector
        from experiments.pluck_cnn.model import PluckNet,FORMAT,SETTINGS,SR
        from guitar_hmi.sources import RingBuffer
        torch.set_num_threads(1)
        torch.manual_seed(7)
        audio=np.random.default_rng(7).normal(0,.01,24000).astype(np.float32)
        original=audio.copy()
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'pluck.pt'
            torch.save(dict(format=FORMAT,settings=SETTINGS,state_dict=PluckNet().state_dict(),
                threshold=.01,gap_frames=12,training_manifest=[]),path)
            all_found=[]
            for block in (256,768,1200):
                detector=ConfidencePeakDetector(SR,path,.01,.08)
                ring=RingBuffer(SR)
                found=[]
                for i in range(0,len(audio),block):
                    ring.write(audio[i:i+block])
                    found+=detector.scan(ring)
                all_found.append(found)
                self.assertTrue(found)
                self.assertTrue(all(b-a >= round(.08*SR) for a,b in zip(found,found[1:])))
                self.assertTrue(all(e['reported_at']-e['time'] <= .12+block/SR+.001
                                    for e in detector.emitted))
                detector.scan(RingBuffer(SR))
                self.assertFalse(detector.selector.pending)
                self.assertFalse(detector.emitted)
                self.assertEqual(detector.predictor.gap_frames,12)
                # Reset onto a nonempty ring must not slice new peaks using the old count.
                first=RingBuffer(SR)
                first.write(audio[:12000])
                reused=detector.scan(first)
                fresh=ConfidencePeakDetector(SR,path,.01,.08)
                self.assertEqual(reused,fresh.scan(first))
            self.assertEqual(all_found[0],all_found[1])
            self.assertEqual(all_found[0],all_found[2])
        np.testing.assert_array_equal(audio,original)

    def test_pitch_only_window_keeps_full_features_for_string_embedding(self):
        from experiments.attack_refinement.analyzer import AttackRefinementAnalyzer
        analyzer=object.__new__(AttackRefinementAnalyzer)
        analyzer.frames=8
        analyzer.pitch_only=True
        analyzer.warm_pitch=False
        analyzer.pitch_min_score=0.
        analyzer.residual_pitch=False
        spec=torch.randn(1,1,80,16)
        analyzer.predictor=Mock()
        early_embedding=torch.ones(1,20)
        analyzer.predictor.model.embed.return_value=early_embedding
        full_embedding=torch.zeros(1,20)
        with patch('experiments.cnn_analyzer.CnnAnalyzer._input_spectrogram',return_value=spec):
            self.assertIs(analyzer._input_spectrogram(None),spec)
        analyzer._pitch_logits(None,full_embedding)
        self.assertEqual(analyzer.predictor.model.embed.call_args.args[0].shape[-1],8)
        analyzer.predictor.model.pitch_head.assert_called_once_with(early_embedding)
        self.assertEqual(spec.shape[-1],16)

    def test_startup_pitch_uses_full_embedding_until_a_note_has_been_accepted(self):
        from experiments.attack_refinement.analyzer import AttackRefinementAnalyzer
        analyzer=object.__new__(AttackRefinementAnalyzer)
        analyzer.frames=8
        analyzer.pitch_only=True
        analyzer.warm_pitch=True
        analyzer.tab=Mock(notes=[])
        analyzer.predictor=Mock()
        full=torch.zeros(1,20)
        analyzer._pitch_logits(None,full)
        analyzer.predictor.model.embed.assert_not_called()
        analyzer.predictor.model.pitch_head.assert_called_once_with(full)

    def test_low_detector_guard_preserves_strong_peaks_valid_repeats_and_pitch_rises(self):
        from collections import Counter
        from experiments.attack_refinement.analyzer import AttackRefinementAnalyzer
        for score,rise,repeat,rejected in ((.55,3.9,False,True),(.6,0,False,False),
                                           (.55,4.,False,False),(.55,0,True,False)):
            analyzer=object.__new__(AttackRefinementAnalyzer)
            analyzer.pitch_review=None
            analyzer.context_gate=None
            analyzer.weak_min_rise=4.
            analyzer.low_phase=False
            analyzer.ambiguous_score=None
            analyzer.counts=Counter()
            analyzer.onsets=Mock(emitted=[dict(time=1.,score=score)])
            analyzer.sr=48000
            decision=dict(accepted=True,rise_db=rise,repeat_validated=repeat)
            with patch('experiments.context_decisions.phase.RingingCancellationAnalyzer._review_prediction',return_value=None):
                changed=analyzer._review_prediction(None,None,48000,None,None,decision)
            self.assertEqual(changed is not None and not changed['accepted'],rejected)
