"""The pitch-specific research models have bounded lookahead and resumable training."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.attack_pitch.model import (features, filterbank, AttackPitchNet,
    LongAttackPitchNet, AttackPitchPredictor, SR, HOP, FUTURE, LONG_FUTURE,
    LONG_FORMAT, LONG_SETTINGS)
from experiments.attack_pitch.data import PitchMixer, SAMPLES, FRAMES


class AttackPitchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_both_models_cannot_see_audio_beyond_their_declared_future(self):
        bank = filterbank()
        self.assertTrue(torch.isfinite(features(torch.zeros(1,HOP),bank)).all())
        torch.manual_seed(4)
        audio = torch.randn(1,24000)*.01
        frame = 35
        for cls, future in [(AttackPitchNet,FUTURE),(LongAttackPitchNet,LONG_FUTURE)]:
            with self.subTest(model=cls.__name__):
                model = cls(30).eval()
                changed = audio.clone()
                boundary = (frame+1+future)*HOP
                changed[:,boundary:] = torch.randn_like(changed[:,boundary:])
                with torch.inference_mode():
                    a,b = model(features(audio,bank)),model(features(changed,bank))
                self.assertEqual(a.shape,(1,31,100))
                self.assertTrue(torch.allclose(a[...,:frame+1],b[...,:frame+1],atol=1e-7))

    def test_pitch_targets_match_the_mixed_note_and_allow_negative_examples(self):
        rows = [dict(string=6,fret=0),dict(string=3,fret=0)]
        clips = torch.zeros(2,100800)
        t = torch.arange(96000)/SR
        clips[0,4800:] = torch.sin(2*torch.pi*82.4*t)*torch.exp(-t*2)
        clips[1,4800:] = torch.sin(2*torch.pi*196*t)*torch.exp(-t*2)
        with patch('experiments.pluck_cnn.data.load_clips',return_value=clips):
            mixer = PitchMixer(rows,[40,55])
        audio,target,events = mixer.batch(32,torch.Generator().manual_seed(3))
        self.assertEqual(audio.shape,(32,SAMPLES))
        self.assertEqual(target.shape,(32,FRAMES))
        self.assertTrue(torch.isfinite(audio).all())
        self.assertTrue(any(not e for e in events))
        for b, attacks in enumerate(events):
            for time,midi in attacks:
                self.assertEqual(int(target[b,round(time*SR/HOP)-1]),1 if midi==40 else 2)
            if not attacks:
                self.assertEqual(int(target[b].sum()),0)

    def test_long_predictor_refuses_incompatible_bundle_or_insufficient_future(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'model.pt'
            saved = dict(format=LONG_FORMAT,settings=LONG_SETTINGS,
                state_dict=LongAttackPitchNet(2).state_dict(),pitches=[40,55],threshold=.8)
            torch.save(saved,path)
            predictor = AttackPitchPredictor(path)
            with self.assertRaisesRegex(ValueError,'Not enough future audio'):
                predictor.predict(np.zeros(12000,np.float32))
            found = predictor.predict(np.zeros(21600,np.float32))
            self.assertIn(found['midi'],[40,55])
            saved['settings'] = dict(LONG_SETTINGS,future=0)
            torch.save(saved,path)
            with self.assertRaisesRegex(ValueError,'Incompatible'):
                AttackPitchPredictor(path)

    def test_completed_epoch_resume_matches_the_uninterrupted_long_model(self):
        from experiments.attack_pitch import train
        class FakeMixer:
            def __init__(self,rows,pitches):
                pass
            def batch(self,n,generator):
                return torch.randn(n,SAMPLES,generator=generator)*.01,torch.zeros(n,FRAMES,dtype=torch.long),[[] for _ in range(n)]
        rows = ([dict(session='train',string=6,fret=0,sha256='train')],
                [dict(session='held',string=6,fret=0,sha256='held')])
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(train,'split_sources',return_value=rows), \
             patch.object(train,'training_manifest',side_effect=lambda rows:rows), \
             patch.object(train,'PitchMixer',FakeMixer), contextlib.redirect_stdout(io.StringIO()):
            full,partial = Path(directory)/'full.pt',Path(directory)/'partial.pt'
            def arguments(path,resume=None):
                args = ['train','--long-context','--epochs','2','--steps','1','--batch-size','2','--threads','1','--out',str(path)]
                return args+(['--resume',str(resume)] if resume else [])
            with patch.object(sys,'argv',arguments(full)):
                train.main()
            save = train.atomic_save
            def interrupt(state,path):
                save(state,path)
                raise KeyboardInterrupt('after saved epoch')
            with patch.object(sys,'argv',arguments(partial)),patch.object(train,'atomic_save',side_effect=interrupt):
                with self.assertRaises(KeyboardInterrupt):
                    train.main()
            checkpoint = partial.with_suffix('.checkpoint.pt')
            with patch.object(sys,'argv',arguments(partial,checkpoint)):
                train.main()
            a,b = (torch.load(p,weights_only=True) for p in [full.with_suffix('.checkpoint.pt'),checkpoint])
            self.assertEqual(a['history'],b['history'])
            self.assertTrue(torch.equal(a['generator'],b['generator']))
            for key in a['state_dict']:
                self.assertTrue(torch.equal(a['state_dict'][key],b['state_dict'][key]),key)


if __name__ == '__main__':
    unittest.main()
