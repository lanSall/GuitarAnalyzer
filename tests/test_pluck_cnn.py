"""Bounded-context continuous detection, stream equivalence and source isolation."""
import tempfile
import unittest
import contextlib
import io
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from experiments.pluck_cnn.model import (PluckNet, PluckPredictor, features, filterbank,
    FORMAT, SETTINGS, SR, HOP, FUTURE, peak_frames)
from experiments.pluck_cnn.detector import CnnPluckDetector
from experiments.pluck_cnn.data import SequenceMixer, split_sources, SAMPLES, FRAMES
from guitar_hmi.sources import RingBuffer


class PluckCnnTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def _bundle(self, path):
        torch.manual_seed(4)
        model = PluckNet()
        torch.save(dict(format=FORMAT, settings=SETTINGS, state_dict=model.state_dict(),
            threshold=.01, gap_frames=12, training_manifest=[]), path)

    def test_feature_shapes_silence_and_gain_components(self):
        bank=filterbank()
        empty=features(torch.zeros(2,HOP),bank)
        self.assertEqual(empty.shape,(2,3,48,1))
        self.assertTrue(torch.isfinite(empty).all())
        x=torch.randn(1,24000)*.03
        a,b=features(x,bank),features(x*.1,bank)
        self.assertEqual(a.shape,(1,3,48,100))
        # Ignore startup's partially zero-padded windows, where the numerical floor can dominate.
        self.assertTrue(torch.allclose(a[:,1,:,12:],b[:,1,:,12:],atol=1e-5))
        self.assertTrue(torch.allclose(a[:,2,:,12:],b[:,2,:,12:],atol=1e-5))
        self.assertGreater(float((a[:,0]-b[:,0]).mean()),.15)

    def test_network_cannot_see_beyond_declared_future(self):
        torch.manual_seed(4)
        model=PluckNet().eval();bank=filterbank()
        audio=torch.randn(1,24000)*.01
        changed=audio.clone()
        frame=35
        changed[:,(frame+1+FUTURE)*HOP:]=torch.randn_like(changed[:,(frame+1+FUTURE)*HOP:])
        with torch.inference_mode():
            a,b=model(features(audio,bank)),model(features(changed,bank))
        self.assertTrue(torch.allclose(a[:,:frame+1],b[:,:frame+1],atol=1e-7))

    def test_stream_matches_full_sequence_without_dsp_triggers(self):
        rng=np.random.default_rng(4)
        audio=(rng.normal(0,.01,48000)).astype(np.float32)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"model.pt";self._bundle(path)
            predictor=PluckPredictor(path)
            complete=predictor.probabilities(torch.from_numpy(audio).reshape(1,-1))[0].numpy()
            expected=[(i+1)*HOP for i in peak_frames(complete[:-FUTURE],.01)]
            for block in [256,768,1200]:
                ring=RingBuffer(SR);det=CnnPluckDetector(SR,path);emitted=[];scores=[]
                with patch("guitar_hmi.analysis.FluxOnsetDetector.scan",side_effect=AssertionError("DSP prerequisite")):
                    for i in range(0,len(audio),block):
                        ring.write(audio[i:i+block]);emitted+=det.scan(ring)
                np.testing.assert_allclose([p for _,p in det.scores],complete[:-FUTURE],atol=1e-6)
                self.assertEqual(emitted,expected)
                self.assertEqual(det.scan(ring),[])
                self.assertTrue(all(e['reported_at']-e['time'] <= (FUTURE+1)*HOP/SR+block/SR+.001 for e in det.emitted))

    def test_peak_picker_separates_repeats_and_rejects_a_steady_tail(self):
        p=np.zeros(80);p[10]=.9;p[15]=.8;p[25]=.9;p[40:50]=.4
        self.assertEqual(peak_frames(p,.5,12),[10,25])
        self.assertEqual(peak_frames(np.full(80,.8),.5),[])

    def test_synthetic_targets_have_known_times_and_include_negative_sequences(self):
        rows=[dict(string=6,fret=0),dict(string=3,fret=0)]
        clips=torch.zeros(2,100800)
        time=torch.arange(96000)/SR
        clips[:,4800:]=torch.sin(2*torch.pi*110*time)*torch.exp(-time*2)
        with patch("experiments.pluck_cnn.data.load_clips",return_value=clips):
            mixer=SequenceMixer(rows)
        audio,labels,events=mixer.batch(32,torch.Generator().manual_seed(3))
        self.assertEqual(audio.shape,(32,SAMPLES));self.assertEqual(labels.shape,(32,FRAMES))
        self.assertTrue(torch.isfinite(audio).all())
        self.assertTrue(any(not e for e in events))
        self.assertTrue(any(len(e)>2 for e in events))
        for b,attacks in enumerate(events):
            for t in attacks:
                self.assertGreater(float(labels[b,round(t*SR/HOP)-1]),.95)
            if not attacks:self.assertEqual(float(labels[b].sum()),0)

    def test_original_sources_only_and_whole_session_holdout(self):
        rows=[dict(session="old",string=6,fret=0),dict(session="held",string=6,fret=0),
              dict(session="ring_new",string=6,fret=0),dict(session="new",exercise="open",string=6,fret=0)]
        with patch("experiments.context_notes.data.load_rows",return_value=rows):
            train,val=split_sources(Path("dataset"),"held")
        self.assertEqual(train,[rows[0]]);self.assertEqual(val,[rows[1]])

    def test_ring_reset_clears_old_scores_and_overruns_resynchronize(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'model.pt';self._bundle(path)
            det=CnnPluckDetector(SR,path)
            ring=RingBuffer(SR)
            ring.write(np.zeros(12000,np.float32));det.scan(ring)
            self.assertTrue(det.scores)
            det.scan(RingBuffer(SR))
            self.assertFalse(det.scores)
            small=RingBuffer(SR,seconds=.1)
            small.write(np.zeros(48000,np.float32))
            self.assertEqual(det.scan(small),[])
            self.assertEqual(det.overruns,1)

    @unittest.skipUnless(Path('models/experiments/pluck_cnn_v1.pt').exists(), 'requires local prototype')
    def test_opt_in_factory_records_all_three_weights_and_never_calls_flux(self):
        from guitar_hmi.analyzer_options import make_analyzer,describe_analyzer
        analyzer=make_analyzer('cnn_plucks',SR)
        self.assertIsInstance(analyzer.onsets,CnnPluckDetector)
        self.assertTrue(analyzer.picking_only)
        self.assertEqual(analyzer.onsets.threshold,.7)
        self.assertEqual(len(describe_analyzer(analyzer,'cnn_plucks')['model_files']),3)
        ring=RingBuffer(SR)
        with patch('guitar_hmi.analysis.FluxOnsetDetector.scan',side_effect=AssertionError('DSP trigger')):
            for _ in range(20):
                ring.write(np.zeros(768,np.float32));analyzer.process(ring)
        self.assertEqual(analyzer.tab.notes,[])

    def test_epoch_checkpoint_resume_matches_uninterrupted_training(self):
        from experiments.pluck_cnn import train
        class FakeMixer:
            def __init__(self,rows):pass
            def batch(self,n,generator):
                return torch.randn(n,SAMPLES,generator=generator)*.01,torch.zeros(n,FRAMES),[[] for _ in range(n)]
        rows=([dict(session='old')],[dict(session='held')])
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(train,'split_sources',return_value=rows), \
             patch.object(train,'training_manifest',side_effect=lambda rows:rows), \
             patch.object(train,'SequenceMixer',FakeMixer), contextlib.redirect_stdout(io.StringIO()):
            full=Path(directory)/'full.pt';partial=Path(directory)/'partial.pt'
            def args(path,resume=None):
                values=['train','--epochs','2','--steps','1','--batch-size','2','--threads','1','--out',str(path)]
                return values+(['--resume',str(resume)] if resume else [])
            with patch.object(sys,'argv',args(full)):train.main()
            original_save=train.atomic_save
            def interrupt_after_epoch(state,path):
                original_save(state,path)
                raise KeyboardInterrupt('simulated interruption after completed epoch')
            with patch.object(sys,'argv',args(partial)),patch.object(train,'atomic_save',side_effect=interrupt_after_epoch):
                with self.assertRaises(KeyboardInterrupt):train.main()
            self.assertFalse(partial.exists())
            checkpoint=partial.with_suffix('.checkpoint.pt')
            with patch.object(sys,'argv',args(partial,checkpoint)):train.main()
            a=torch.load(full.with_suffix('.checkpoint.pt'),weights_only=True)
            b=torch.load(checkpoint,weights_only=True)
            self.assertEqual(b['epoch'],2)
            for key in a['state_dict']:self.assertTrue(torch.equal(a['state_dict'][key],b['state_dict'][key]))
            self.assertTrue(torch.equal(a['generator'],b['generator']))


if __name__=="__main__":
    unittest.main()
