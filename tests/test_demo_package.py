"""A demo includes only declared assets and verifies copied data without edits."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import soundfile as sf

from guitar_hmi.annotations import save_labels
from guitar_hmi.file_io import file_hash
from tools.build_demo import WEIGHTS, DEMO_AUDIO, DEMO_LABELS, build, verify


class DemoPackageTests(unittest.TestCase):
    def test_deterministic_private_bundle_and_tamper_detection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)/'project'
            root.mkdir()
            (root/'launcher.py').write_text('# source\n',encoding='utf-8')
            (root/'.env').write_text('secret',encoding='utf-8')
            (root/'.venv').mkdir()
            (root/'.venv/private.py').write_text('private',encoding='utf-8')
            for name in WEIGHTS:
                path = root/name
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_bytes(name.encode())
            unrelated = root/'models/unrelated.pt'
            unrelated.write_bytes(b'do not include')
            wave = root/'review_recordings/take/audio.wav'
            wave.parent.mkdir(parents=True)
            sf.write(wave,np.zeros(1000,np.float32),48000)
            save_labels(wave,[],verified=True,no_notes=True)
            before = {p:file_hash(p) for p in (wave,wave.with_name('annotations.json'),*(root/n for n in WEIGHTS))}
            first, second = Path(directory)/'one.zip', Path(directory)/'two.zip'
            build(root,wave,first); build(root,wave,second)
            self.assertEqual(file_hash(first),file_hash(second))
            manifest = verify(first)
            self.assertFalse(manifest['example_is_independent_test'])
            self.assertIn(DEMO_LABELS,manifest['files'])
            self.assertEqual(set(n for n in manifest['files'] if n.startswith('models/')),set(WEIGHTS))
            self.assertNotIn('.env',manifest['files'])
            self.assertFalse(any('.venv' in n for n in manifest['files']))
            self.assertEqual(before,{p:file_hash(p) for p in before})
            tampered = Path(directory)/'tampered.zip'
            with zipfile.ZipFile(first) as original,zipfile.ZipFile(tampered,'w') as changed:
                for name in original.namelist():
                    changed.writestr(name,b'changed' if name==DEMO_AUDIO else original.read(name))
            with self.assertRaisesRegex(ValueError,'integrity'):
                verify(tampered)

    def test_holdout_cannot_be_packaged_as_a_demonstration(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            wave = root/'audio.wav'
            sf.write(wave,np.zeros(1000,np.float32),48000)
            save_labels(wave,[],verified=True,no_notes=True,partition='holdout')
            with self.assertRaisesRegex(ValueError,'Development'):
                build(root,wave,root/'demo.zip')

    def test_output_created_by_another_builder_is_never_removed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            wave = root/'audio.wav'
            sf.write(wave,np.zeros(1000,np.float32),48000)
            save_labels(wave,[],verified=True,no_notes=True)
            for name in WEIGHTS:
                path = root/name
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_bytes(b'weight')
            output = root/'demo.zip'
            def concurrent_creation(*args,**kwargs):
                output.write_bytes(b'another builders archive')
                raise FileExistsError('another builder won')
            with patch('tools.build_demo.zipfile.ZipFile',side_effect=concurrent_creation):
                with self.assertRaises(FileExistsError):
                    build(root,wave,output)
            self.assertEqual(output.read_bytes(),b'another builders archive')
