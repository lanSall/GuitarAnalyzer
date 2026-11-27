"""Source-only research head: exact resume and encoder identity protection."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from experiments.string_timbre.model import TimbrePredictor,FORMAT,SETTINGS


class TimbreResearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    @unittest.skipUnless(Path('models/string_model.pt').exists(),'requires encoder identity')
    def test_predictor_refuses_a_head_trained_with_a_different_encoder(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'model.pt'
            torch.save(dict(format=FORMAT,settings=SETTINGS,encoder_sha256='wrong'),path)
            with self.assertRaisesRegex(ValueError,'original shared encoder'):
                TimbrePredictor(path)

    @unittest.skipUnless(Path('models/string_model.pt').exists(),'requires encoder identity')
    def test_completed_epoch_resume_is_exact_with_cached_features_and_dropout(self):
        from experiments.string_timbre import train
        from model import Fretboard
        board = Fretboard({(4,0),(5,5)})
        rng = torch.Generator().manual_seed(5)
        def values():
            views = torch.zeros(16,3,6)
            views[:,:,3] = .6
            views[:,:,4] = .4
            return dict(features=torch.randn(16,8,generator=rng),views=views,midi=torch.full((16,),50),
                        target=torch.tensor([3,4]*8))
        cache = dict(sets=[values(),values()])
        rows = ([dict(sha256='train')],[dict(sha256='held')])
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(train,'FeatureEncoder',return_value=SimpleNamespace(predictor=SimpleNamespace(board=board))), \
             patch.object(train,'split_sources',return_value=rows), \
             patch.object(train,'training_manifest',side_effect=lambda rows:rows), \
             patch.object(train,'make_cache',return_value=cache),contextlib.redirect_stdout(io.StringIO()):
            cache_path = Path(directory)/'cache.pt'
            cache_path.write_bytes(b'fixed cache identity')
            full,partial = Path(directory)/'full.pt',Path(directory)/'partial.pt'
            def arguments(path,resume=None):
                args = ['train','--epochs','2','--batch-size','4','--threads','1','--out',str(path),'--cache',str(cache_path)]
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
                self.assertTrue(torch.equal(a['state_dict'][key],b['state_dict'][key]))


if __name__ == '__main__':
    unittest.main()
