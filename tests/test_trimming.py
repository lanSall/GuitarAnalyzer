"""Cropping preserves the source, exact samples and aligned, reviewable labels."""
import copy
import json
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from functools import partial
from pathlib import Path
import tempfile
import unittest
from tests.qt_support import QtTestCase
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from guitar_hmi.annotation_editor import AnnotationEditor
from guitar_hmi.annotations import audio_identity, load_labels, save_labels
from guitar_hmi.review_files import save_snapshot
from guitar_hmi.trimming import save_trimmed_review


def event(sample, uncertain=False):
    return dict(sample=sample, string=None if uncertain else 6,
                fret=None if uncertain else 3, uncertain=uncertain)


class TrimFileTests(QtTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.reviews = self.root/'reviews'
        self.audio = np.linspace(-1.25, 1.25, 48000, dtype=np.float32)
        self.audio[12000:12100] = 1e-6
        self.source = save_snapshot(self.audio, 48000,
            dict(test_notes='G pattern', last_playback={'completed': True}), self.root/'source', name='Test')
        self.events = [event(1000), event(12000), event(18000, True), event(24000), event(40000)]
        self.events[2]['suggestion'] = {'sample': 18010, 'profile': 'test'}
        self.runs = [{'profile': 'test', 'source_samples': 48000}]
        save_labels(self.source, self.events, suggestion_runs=self.runs)
        self.original = {p.name:p.read_bytes() for p in self.source.parent.iterdir()}

    def tearDown(self):
        self.temp.cleanup()

    def trim(self, start=12000, end=24000, **kwargs):
        return save_trimmed_review(self.source, start, end, self.events,
            expected_hash=audio_identity(self.source)['waveform_sha256'],
            directory=self.reviews, suggestion_runs=self.runs, **kwargs)

    def assert_source_unchanged(self):
        self.assertEqual({p.name:p.read_bytes() for p in self.source.parent.iterdir()}, self.original)

    def test_lossless_half_open_crop_rebases_current_labels_and_preserves_original(self):
        events_before = copy.deepcopy(self.events)
        path = self.trim()
        audio, sr = sf.read(path, dtype='float32')
        np.testing.assert_array_equal(audio, self.audio[12000:24000])
        self.assertEqual(sr, 48000)
        self.assertEqual(sf.info(path).subtype, 'FLOAT')
        labels = load_labels(path)
        self.assertEqual([e['sample'] for e in labels['events']], [0, 6000])
        self.assertFalse(labels['events'][0]['uncertain'])
        self.assertIsNone(labels['events'][1]['string'])
        self.assertEqual(labels['events'][1]['suggestion']['sample'], 18010)
        self.assertEqual(labels['suggestion_runs'], self.runs)
        self.assertEqual(labels['status'], 'draft')
        self.assertFalse(labels['reviewed_all'])
        metadata = json.loads(path.with_name('review.json').read_text())
        self.assertEqual(metadata['test_notes'], 'G pattern')
        self.assertIsNone(metadata['last_playback'])
        self.assertEqual(metadata['trim_source'], labels['trim_source'])
        self.assertEqual(metadata['trim_source']['start_sample'], 12000)
        self.assertEqual(metadata['trim_source']['end_sample'], 24000)
        self.assertEqual(metadata['trim_source']['path'], str(self.source.resolve()))
        self.assertEqual(metadata['segments'][0]['end_sample'], 12000)
        self.assertEqual(self.events, events_before)
        self.assert_source_unchanged()

    def test_invalid_empty_full_and_outside_ranges_do_not_create_copies(self):
        for start,end in ((0,0),(100,90),(-1,100),(0,48001),(0,48000),(0.5,100),(True,100)):
            with self.subTest(start=start,end=end), self.assertRaises(ValueError):
                self.trim(start,end)
        self.assertFalse(self.reviews.exists())
        self.assert_source_unchanged()

    def test_changed_source_is_rejected_before_export(self):
        expected = audio_identity(self.source)['waveform_sha256']
        sf.write(self.source, np.ones(48000,np.float32), 48000, subtype='FLOAT')
        with self.assertRaisesRegex(ValueError, 'source WAV changed'):
            save_trimmed_review(self.source,100,200,self.events,expected_hash=expected,directory=self.reviews)
        self.assertFalse(self.reviews.exists())

    def test_failed_label_write_leaves_no_partial_take(self):
        with patch('guitar_hmi.trimming.save_labels', side_effect=OSError('disk full')):
            with self.assertRaisesRegex(OSError, 'disk full'):
                self.trim()
        self.assertEqual(list(self.reviews.iterdir()), [])
        self.assert_source_unchanged()

    def test_empty_crop_is_a_draft_not_automatically_verified_as_no_notes(self):
        path = self.trim(25000,30000)
        labels = load_labels(path)
        self.assertEqual(labels['events'], [])
        self.assertFalse(labels['no_notes'])
        self.assertEqual(labels['status'], 'draft')
        with self.assertRaises(ValueError):
            save_labels(path, [], verified=True)

    def test_analyzed_lineage_survives_repeated_trims_and_plain_label_saves(self):
        self.source.with_name('analysis.json').write_text('{}')
        self.original['analysis.json'] = b'{}'
        with self.assertRaisesRegex(ValueError,'holdout'):
            self.trim(partition='holdout')
        path = self.trim()
        labels = load_labels(path)
        second = save_trimmed_review(path,100,11000,labels['events'],
            expected_hash=audio_identity(path)['waveform_sha256'],directory=self.reviews)
        save_labels(second, load_labels(second)['events'])
        labels = load_labels(second)
        self.assertTrue(labels['trim_source']['development_used'])
        self.assertEqual(labels['trim_source']['parent_trim']['path'],str(self.source.resolve()))
        with self.assertRaisesRegex(ValueError,'development'):
            save_labels(second, labels['events'], partition='holdout')
        self.assert_source_unchanged()

    def test_unanalyzed_holdout_keeps_its_partition_and_no_notes_can_be_retained(self):
        path = save_trimmed_review(self.source,100,200,[],expected_hash=audio_identity(self.source)['waveform_sha256'],
            directory=self.reviews,partition='holdout',no_notes=True)
        labels = load_labels(path)
        self.assertEqual(labels['partition'],'holdout')
        self.assertTrue(labels['no_notes'])
        self.assertFalse(labels['trim_source']['development_used'])
        self.assert_source_unchanged()


class TrimEditorTests(QtTestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.reviews = self.root/'reviews'
        self.source = save_snapshot(np.zeros(48000,np.float32),48000,{},self.root/'source')
        self.events = [event(1000), event(12000), event(18000,True),event(30000)]
        save_labels(self.source,self.events)
        self.original = {p.name:p.read_bytes() for p in self.source.parent.iterdir()}
        self.w = AnnotationEditor(self.source,auto_suggest=False)
        self.export = patch('guitar_hmi.annotation_editor.save_trimmed_review',
            side_effect=partial(save_trimmed_review,directory=self.reviews))
        self.exporter = self.export.start()

    def tearDown(self):
        self.w._suggest_worker = None
        self.w.dirty = False
        self.w.close()
        self.export.stop()
        self.temp.cleanup()

    def test_controls_cursor_and_draggable_region_agree_without_editing_labels(self):
        w=self.w
        self.assertTrue(w.trim_panel.isHidden())
        w.trim_btn.setChecked(True)
        self.assertTrue(w.trim_region.isVisible())
        w.time.setValue(.25)
        w.trim_start_btn.click()
        w.trim_end.setValue(.5)
        self.assertEqual(w._trim_bounds(),(12000,24000))
        np.testing.assert_allclose(w.trim_region.getRegion(),(.25,.5))
        self.assertTrue(w.trim_save_btn.isEnabled())
        self.assertIn('2 plucks kept',w.status.text())
        w.trim_region.setRegion((.125,.75))
        self.assertEqual(w._trim_bounds(),(6000,36000))
        w.trim_start.setValue(.9)
        w.trim_end.setValue(.2)
        self.assertFalse(w.trim_save_btn.isEnabled())
        w.trim_reset_btn.click()
        self.assertEqual(w._trim_bounds(),(0,48000))
        self.assertFalse(w.trim_save_btn.isEnabled())
        self.assertEqual(w.events,self.events)
        self.assertFalse(w.dirty)

    def test_enter_in_trim_time_commits_boundary_without_confirming_a_label(self):
        w=self.w
        w.show();w.activateWindow();self.app.processEvents()
        w._select_row(2)
        w.trim_btn.setChecked(True)
        w.trim_start.setFocus();w.trim_start.selectAll()
        QTest.keyClicks(w.trim_start,'0.25')
        QTest.keyClick(w.trim_start,Qt.Key_Return)
        self.app.processEvents()
        self.assertEqual(w._trim_bounds()[0],12000)
        self.assertEqual(w.table.currentRow(),2)
        self.assertTrue(w.events[2]['uncertain'])
        self.assertFalse(w.dirty)

    def test_cancel_default_and_export_failure_leave_current_recording_untouched(self):
        w=self.w
        w._set_trim_range(12000,24000)
        with patch('guitar_hmi.annotation_editor.QMessageBox.question',return_value=QMessageBox.Cancel) as question:
            self.assertFalse(w._save_trimmed_copy())
        self.assertEqual(question.call_args.args[-1],QMessageBox.Cancel)
        self.exporter.assert_not_called()
        with patch('guitar_hmi.annotation_editor.QMessageBox.question',return_value=QMessageBox.Save), \
             patch('guitar_hmi.annotation_editor.QMessageBox.warning'), \
             patch('guitar_hmi.annotation_editor.save_trimmed_review',side_effect=OSError('disk full')):
            self.assertFalse(w._save_trimmed_copy())
        self.assertEqual(w.audio_path,self.source)
        self.assertEqual(w.events,self.events)
        self.assertEqual({p.name:p.read_bytes() for p in self.source.parent.iterdir() if p.is_file()},self.original)

    def test_saved_copy_becomes_current_with_fresh_history_and_resaves_in_place(self):
        w=self.w
        w._select_row(2)
        w._set_trim_range(12000,24000)
        # Include the current in-memory edits, not only labels already on disk.
        w.events[1]['fret']=4
        w._record_edit()
        observed=[]
        w.trimmed_copy_saved.connect(observed.append)
        with patch('guitar_hmi.annotation_editor.QMessageBox.question',return_value=QMessageBox.Save):
            self.assertTrue(w._save_trimmed_copy())
        self.assertEqual(observed,[str(w.audio_path)])
        self.assertNotEqual(w.audio_path,self.source)
        self.assertEqual(len(w.audio),12000)
        self.assertEqual([e['sample'] for e in w.events],[0,6000])
        self.assertEqual(w.events[0]['fret'],4)
        self.assertEqual(w.table.currentRow(),1)
        self.assertEqual(w.time.value(),.125)
        self.assertAlmostEqual(w.time.maximum(),11999/48000,places=6)
        self.assertEqual(w.tab_preview.events,w.events)
        self.assertEqual(len(w._marks),4)
        self.assertFalse(w.verified.isChecked())
        self.assertFalse(w.dirty)
        self.assertFalse(w.undo_btn.isEnabled())
        self.assertEqual(w._trim_bounds(),(0,12000))
        self.assertTrue(w.trim_panel.isHidden())
        self.assertFalse(w._auto_listen_timer.isActive())
        self.assertTrue(w._save())
        self.assertTrue(w._save())
        self.assertEqual(len(list(self.reviews.glob('*/audio.wav'))),1)
        self.assertEqual(load_labels(w.audio_path)['trim_source'],w.trim_source)
        self.assertEqual({p.name:p.read_bytes() for p in self.source.parent.iterdir() if p.is_file()},self.original)

    def test_detection_busy_disables_trim_and_cannot_change_its_audio(self):
        w=self.w
        w._set_trim_range(12000,24000)
        w._suggest_worker=Mock()
        w._suggest_controls(True)
        self.assertFalse(w.trim_btn.isEnabled())
        self.assertFalse(w.trim_panel.isEnabled())
        self.assertFalse(w._save_trimmed_copy())
        self.exporter.assert_not_called()
        w._suggest_worker=None
        w._suggest_controls(False)
        self.assertTrue(w.trim_btn.isEnabled())
        self.assertTrue(w.trim_save_btn.isEnabled())


if __name__=='__main__':
    unittest.main()
