"""Separate processes cannot silently replace labels from the same base revision."""
import json
import multiprocessing
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from guitar_hmi.annotations import (LabelConflictError, audio_identity, label_revision,
    load_labels_with_revision, save_labels)
from guitar_hmi.annotation_recovery import RecoveryDraft
from guitar_hmi.file_io import atomic_write_bytes, file_hash


def competing_save(path, revision, start, ready, results, fret):
    ready.put(True)
    start.wait(10)
    try:
        save_labels(path, [dict(sample=100, string=6, fret=fret, uncertain=False)],
                    expected_revision=revision)
        results.put('saved')
    except LabelConflictError:
        results.put('conflict')


class LabelProtectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.wave = Path(self.temp.name)/'audio.wav'
        sf.write(self.wave, np.zeros(1000, np.float32), 48000)

    def test_absent_and_stale_revisions_are_guarded(self):
        payload = save_labels(self.wave, [], expected_revision=None)
        original = self.wave.with_name('annotations.json').read_bytes()
        self.assertEqual(load_labels_with_revision(self.wave)[1], label_revision(payload))
        with self.assertRaises(LabelConflictError):
            save_labels(self.wave, [], expected_revision=None)
        self.assertEqual(self.wave.with_name('annotations.json').read_bytes(), original)

    def test_two_processes_from_one_revision_have_exactly_one_winner(self):
        payload = save_labels(self.wave, [])
        context = multiprocessing.get_context('spawn')
        start, ready, results = context.Event(), context.Queue(), context.Queue()
        processes = [context.Process(target=competing_save,
            args=(str(self.wave), label_revision(payload), start, ready, results, fret)) for fret in (1,2)]
        try:
            for process in processes:
                process.start()
            for _ in processes:
                self.assertTrue(ready.get(timeout=20))
            start.set()
            outcomes = [results.get(timeout=20) for _ in processes]
            self.assertEqual(sorted(outcomes), ['conflict','saved'])
            for process in processes:
                process.join(20)
                self.assertEqual(process.exitcode, 0)
        finally:
            for process in processes:
                if process.is_alive():
                    process.terminate()
                    process.join()
            ready.close(); results.close()
        self.assertIn(load_labels_with_revision(self.wave)[0]['events'][0]['fret'], (1,2))

    def test_replacement_failure_preserves_file_and_removes_own_unique_temporary(self):
        path = self.wave.with_name('annotations.json')
        path.write_bytes(b'original')
        unrelated = path.with_name('.annotations.json.someone-else.tmp')
        unrelated.write_bytes(b'other')
        with patch('guitar_hmi.file_io.os.replace', side_effect=OSError('disk full')):
            with self.assertRaises(OSError):
                atomic_write_bytes(path, b'new')
        self.assertEqual(path.read_bytes(), b'original')
        self.assertEqual(list(path.parent.glob('*.tmp')), [unrelated])

    def test_drafts_are_audio_bound_independent_and_never_main_labels(self):
        identity = audio_identity(self.wave)
        first, second = [RecoveryDraft(self.wave, identity, None) for _ in range(2)]
        state = dict(events=[], suggestion_runs=[], no_notes=True, verified=True, partition='development')
        first.save(state); second.save(state)
        self.assertNotEqual(first.path, second.path)
        self.assertEqual(len(first.available()),1)
        first.discard()
        self.assertTrue(second.path.exists())
        self.assertFalse(self.wave.with_name('annotations.json').exists())
        sf.write(self.wave, np.ones(1000,np.float32),48000)
        self.assertEqual(RecoveryDraft(self.wave, audio_identity(self.wave), None).available(), [])
