"""Review files stay lossless, separate, replayable and linked to the right run."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import hashlib
import json
import tempfile
import time
import unittest
from tests.qt_support import QtTestCase
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
from PySide6.QtWidgets import QApplication, QMessageBox

from guitar_hmi.analysis import DspAnalyzer
from guitar_hmi.review import ReviewWindow
from guitar_hmi.review_files import REVIEW_DIR, read_audio, save_snapshot, trash_recording
from guitar_hmi.sources import AudioSource, MemorySource
from guitar_hmi.ui import MainWindow
from guitar_hmi.annotations import load_labels, save_labels


class ReviewFileTests(QtTestCase):
    def test_trash_targets_the_complete_owned_folder(self):
        with tempfile.TemporaryDirectory() as directory:
            path=save_snapshot(np.zeros(480,np.float32),48000,{},directory)
            save_labels(path,[dict(sample=1,string=6,fret=0,uncertain=False)],verified=True)
            with patch('PySide6.QtCore.QFile') as qt_file:
                qt_file.return_value.moveToTrash.return_value=True
                self.assertEqual(trash_recording(path,directory),path.parent.resolve())
                qt_file.assert_called_once_with(str(path.parent.resolve()))
                qt_file.return_value.moveToTrash.assert_called_once_with()

    def test_trash_rejects_external_root_nested_and_changed_targets(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)/'reviews';root.mkdir()
            external=save_snapshot(np.zeros(480,np.float32),48000,{},Path(directory)/'external')
            nested=save_snapshot(np.zeros(480,np.float32),48000,{},root/'nested')
            sf.write(root/'audio.wav',np.zeros(480,np.float32),48000,subtype='FLOAT')
            with patch('PySide6.QtCore.QFile') as qt_file:
                for path in (external,nested,root/'audio.wav'):
                    with self.subTest(path=path), self.assertRaises(ValueError):
                        trash_recording(path,root)
                changed=save_snapshot(np.zeros(480,np.float32),48000,{},root)
                sf.write(changed,np.ones(480,np.float32),48000,subtype='FLOAT')
                with self.assertRaisesRegex(ValueError,'changed on disk'):
                    trash_recording(changed,root)
                qt_file.assert_not_called()
            self.assertTrue(all(p.exists() for p in (external,nested,changed,root/'audio.wav')))

    def test_trash_failure_leaves_recording_and_labels_intact(self):
        with tempfile.TemporaryDirectory() as directory:
            path=save_snapshot(np.zeros(480,np.float32),48000,{},directory)
            save_labels(path,[dict(sample=1,string=6,fret=0,uncertain=False)],verified=True)
            original={p:p.read_bytes() for p in path.parent.iterdir()}
            with patch('PySide6.QtCore.QFile') as qt_file:
                qt_file.return_value.moveToTrash.return_value=False
                qt_file.return_value.errorString.return_value='Access denied'
                with self.assertRaisesRegex(OSError,'Access denied'):
                    trash_recording(path,directory)
            self.assertEqual({p:p.read_bytes() for p in path.parent.iterdir()},original)

    def test_resave_updates_metadata_without_rewriting_audio_or_labels(self):
        audio=np.array([0.,1e-7,-.12,1.3],np.float32)
        with tempfile.TemporaryDirectory() as directory:
            path=save_snapshot(audio,48000,{'test_notes':'before'},directory,'take')
            save_labels(path,[dict(sample=1,string=6,fret=0,uncertain=False)],verified=True)
            original=path.read_bytes()
            modified=path.stat().st_mtime_ns
            labels=path.with_name('annotations.json').read_bytes()
            before=json.loads(path.with_name('review.json').read_text())
            updated=save_snapshot(audio,48000,{'test_notes':'after','last_playback':{'completed':True}},
                                  directory,'renamed take',existing_path=path)
            self.assertEqual(updated,path.resolve())
            self.assertEqual(len(list(Path(directory).glob('*/audio.wav'))),1)
            self.assertEqual(path.read_bytes(),original)
            self.assertEqual(path.stat().st_mtime_ns,modified)
            self.assertEqual(path.with_name('annotations.json').read_bytes(),labels)
            self.assertEqual(load_labels(path,require_verified=True)['events'][0]['sample'],1)
            after=json.loads(path.with_name('review.json').read_text())
            self.assertEqual(after['created_at'],before['created_at'])
            self.assertEqual(after['test_notes'],'after')
            self.assertEqual(after['name'],'renamed take')
            self.assertTrue(after['last_playback']['completed'])

    def test_changed_audio_creates_new_recording_and_keeps_original_labels_valid(self):
        with tempfile.TemporaryDirectory() as directory:
            audio=np.array([0.,.01,.02],np.float32)
            path=save_snapshot(audio,48000,{},directory)
            save_labels(path,[dict(sample=1,string=6,fret=0,uncertain=False)],verified=True)
            original=path.read_bytes()
            changed=save_snapshot(np.r_[audio,.03],48000,{},directory,existing_path=path)
            self.assertNotEqual(path,changed)
            self.assertEqual(path.read_bytes(),original)
            self.assertIsNone(load_labels(changed))
            self.assertEqual(len(load_labels(path,require_verified=True)['events']),1)

    def test_failed_metadata_replace_keeps_previous_audio_metadata_and_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            audio=np.zeros(480,np.float32)
            path=save_snapshot(audio,48000,{'test_notes':'original'},directory)
            save_labels(path,[dict(sample=0,string=6,fret=0,uncertain=False)],verified=True)
            originals={p:p.read_bytes() for p in path.parent.iterdir()}
            with patch.object(Path,'replace',side_effect=OSError('disk full')):
                with self.assertRaises(OSError):
                    save_snapshot(audio,48000,{'test_notes':'changed'},directory,existing_path=path)
            self.assertEqual({p:p.read_bytes() for p in path.parent.iterdir()},originals)

    def test_external_target_or_modified_saved_waveform_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            audio=np.zeros(480,np.float32)
            path=save_snapshot(audio,48000,{},root/'external')
            with self.assertRaisesRegex(ValueError,'existing saved review'):
                save_snapshot(audio,48000,{},root/'reviews',existing_path=path)
            before=path.with_name('review.json').read_bytes()
            sf.write(path,np.ones(480,np.float32)*.01,48000,subtype='FLOAT')
            changed=path.read_bytes()
            with self.assertRaisesRegex(ValueError,'changed on disk'):
                save_snapshot(audio,48000,{},root/'external',existing_path=path)
            self.assertEqual(path.read_bytes(),changed)
            self.assertEqual(path.with_name('review.json').read_bytes(),before)

    def test_float_samples_survive_save_and_reopen_without_normalization(self):
        audio = np.array([0, 1e-7, -1e-7, .12, -1.2, 1.3], np.float32)
        with tempfile.TemporaryDirectory() as directory:
            first = save_snapshot(audio, 48000, {"test_notes": "soft G missed"}, directory, "../soft G")
            second = save_snapshot(audio, 48000, {}, directory, "../soft G")
            self.assertNotEqual(first, second)
            self.assertEqual(first.parent.parent, Path(directory))
            self.assertEqual(sf.info(first).subtype, "FLOAT")
            loaded, origin, previous = read_audio(first, 48000)
            np.testing.assert_array_equal(loaded, audio)
            self.assertEqual(previous["test_notes"], "soft G missed")
            self.assertEqual(previous["samples"], len(audio))
            self.assertEqual(previous["waveform_sha256"], hashlib.sha256(first.read_bytes()).hexdigest())
            self.assertEqual(origin["original_channels"], 1)
            self.assertIn("not_training", previous["purpose"])
            # A sidecar belonging to another waveform must never supply its notes.
            sf.write(first, audio * .5, 48000, subtype="FLOAT")
            self.assertIsNone(read_audio(first, 48000)[2])

    def test_first_channel_and_resampling_are_explicit(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stereo.wav"
            sf.write(path, np.column_stack([np.full(2400, .01), np.full(2400, .8)]), 24000, subtype="FLOAT")
            audio, origin, previous = read_audio(path, 48000)
            self.assertEqual(len(audio), 4800)
            self.assertLess(np.max(np.abs(audio)), .02)
            self.assertEqual(origin["selected_channel"], 1)
            self.assertEqual(origin["resampled_to"], 48000)
            self.assertEqual(origin["original_sample_rate"], 24000)
            self.assertIsNone(previous)

    def test_invalid_audio_and_bad_sidecar(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "audio.wav"
            with self.assertRaises(ValueError):
                save_snapshot([], 48000, {}, directory)
            sf.write(path, [float("nan")], 48000, subtype="FLOAT")
            with self.assertRaisesRegex(ValueError, "invalid audio"):
                read_audio(path, 48000)
            sf.write(path, np.zeros(480, np.float32), 48000, subtype="FLOAT")
            with patch("guitar_hmi.review_files.MAX_SECONDS", .001):
                with self.assertRaisesRegex(ValueError, "10 minutes"):
                    read_audio(path, 48000)
            (path.parent / "review.json").write_text("[]", encoding="utf-8")
            self.assertIsNone(read_audio(path, 48000)[2])


class FakeInput(AudioSource):
    label = "Fake review input"
    channel = 1

    def __init__(self):
        super().__init__(48000)
        self._stream = None
        self.on_block = None

    def start(self):
        self._stream = True

    def stop(self):
        self._stream = None


class ReviewWorkflowTests(QtTestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        # Windows runners may spell TEMP using an 8.3 alias (e.g. RUNNER~1).
        # Compare canonical paths consistently with the application's reopen/resave path.
        self.saved = Path(self.temp.name).resolve() / "separate_reviews"
        self.input = FakeInput()
        self.w = ReviewWindow(self.input, lambda: DspAnalyzer(48000))
        self.save_patch = patch("guitar_hmi.review.save_snapshot", partial(save_snapshot, directory=self.saved))
        self.save_patch.start()

    def tearDown(self):
        with patch.object(self.w, "_confirm_discard", return_value=True):
            self.w.close()
        self.save_patch.stop()
        self.temp.cleanup()

    def _capture(self):
        self.w._record()
        self.input.on_block(np.array([.00001, -.00002, 1.2], np.float32))
        self.w._pause_recording()

    def test_delete_is_disabled_for_empty_or_recording_tape(self):
        w=self.w
        self.assertFalse(w.delete_btn.isEnabled())
        w._record()
        self.input.on_block(np.zeros(480,np.float32))
        self.assertFalse(w.delete_btn.isEnabled())
        with patch('guitar_hmi.review.QMessageBox.question') as question:
            self.assertFalse(w._delete_tape())
            question.assert_not_called()
        w._pause_recording()
        self.assertTrue(w.delete_btn.isEnabled())

    def test_cancel_delete_preserves_saved_tape_and_defaults_to_cancel(self):
        self._capture();w=self.w;w._save_waveform()
        path=w.last_saved;original=path.read_bytes()
        w.test_notes.setText('Unsaved notes')
        with patch('guitar_hmi.review.QMessageBox.question',return_value=QMessageBox.Cancel) as question, \
             patch('guitar_hmi.review.trash_recording') as trash:
            self.assertFalse(w._delete_tape())
            self.assertEqual(question.call_args.args[-1],QMessageBox.Cancel)
            trash.assert_not_called()
        self.assertEqual(w.tape_samples,3)
        self.assertEqual(path.read_bytes(),original)
        self.assertEqual(w.last_saved,path)
        self.assertTrue(w._dirty)

    def test_confirmed_delete_moves_whole_folder_and_clears_without_resaving(self):
        self._capture();w=self.w;w._save_waveform()
        path=w.last_saved
        save_labels(path,[dict(sample=1,string=6,fret=0,uncertain=False)],verified=True)
        with patch.object(MemorySource,'start'):
            w._play()
        w.timer.stop()
        source=w.play_source
        w.test_notes.setText('Unsaved change to discard')
        trash_destination=Path(self.temp.name)/'fake_recycle_bin'
        def move(path,directory):
            self.assertEqual(directory,self.saved)
            path.parent.rename(trash_destination)
        with patch('guitar_hmi.review.QMessageBox.question',return_value=QMessageBox.Yes), \
             patch('guitar_hmi.review.REVIEW_DIR',self.saved), \
             patch('guitar_hmi.review.trash_recording',side_effect=move), \
             patch.object(source,'stop') as stop, \
             patch.object(w,'_confirm_discard',side_effect=AssertionError('must not ask to save deleted tape')):
            self.assertTrue(w._delete_tape())
            stop.assert_called_once()
        self.assertFalse(path.exists())
        self.assertEqual(len(load_labels(trash_destination/'audio.wav',require_verified=True)['events']),1)
        self.assertEqual(w.tape_samples,0)
        self.assertIsNone(w.last_saved)
        self.assertIsNone(w.play_source)
        self.assertIsNone(w._play_run)
        self.assertFalse(w._dirty)
        self.assertEqual(w.waveform.samples,0)
        self.assertFalse(w.delete_btn.isEnabled())
        self.assertFalse(w._save_waveform())

    def test_failed_delete_keeps_current_tape_and_saved_reference(self):
        self._capture();w=self.w;w._save_waveform()
        path=w.last_saved;original=path.read_bytes()
        with patch('guitar_hmi.review.QMessageBox.question',return_value=QMessageBox.Yes), \
             patch('guitar_hmi.review.trash_recording',side_effect=OSError('file locked')), \
             patch('guitar_hmi.review.QMessageBox.warning') as warning:
            self.assertFalse(w._delete_tape())
            warning.assert_called_once()
        self.assertEqual(w.tape_samples,3)
        self.assertEqual(w.last_saved,path)
        self.assertEqual(path.read_bytes(),original)
        self.assertTrue(w.delete_btn.isEnabled())

    def test_unsaved_tape_delete_discards_buffer_only(self):
        self._capture();w=self.w
        with patch('guitar_hmi.review.QMessageBox.question',return_value=QMessageBox.Yes), \
             patch('guitar_hmi.review.trash_recording') as trash:
            self.assertTrue(w._delete_tape())
            trash.assert_not_called()
        self.assertEqual(w.tape_samples,0)
        self.assertFalse(w._dirty)

    def test_delete_imported_audio_never_removes_external_original(self):
        path=Path(self.temp.name)/'original.wav'
        sf.write(path,np.zeros(480,np.float32),48000,subtype='FLOAT')
        original=path.read_bytes()
        self.w.load_audio_file(path)
        with patch('guitar_hmi.review.QMessageBox.question',return_value=QMessageBox.Yes), \
             patch('guitar_hmi.review.trash_recording') as trash:
            self.assertTrue(self.w._delete_tape())
            trash.assert_not_called()
        self.assertEqual(path.read_bytes(),original)
        self.assertEqual(self.w.tape_samples,0)

    def test_record_save_label_then_save_updates_the_same_recording(self):
        self._capture()
        w=self.w
        self.assertTrue(w._save_waveform())
        original_path=w.last_saved
        original_audio=original_path.read_bytes()
        def label_take(editor):
            editor._replace([dict(sample=1,string=6,fret=0,uncertain=False)])
            editor.verified.setChecked(True)
            self.assertTrue(editor._save())
            return 0
        with patch('guitar_hmi.annotation_editor.AnnotationEditor.exec',new=label_take):
            w._label_plucks()
        labels=original_path.with_name('annotations.json').read_bytes()
        w.test_notes.setText('Finished checking plucks')
        self.assertTrue(w._save_waveform())
        self.assertTrue(w._save_waveform())
        self.assertEqual(w.last_saved,original_path)
        self.assertEqual(len(list(self.saved.glob('*/audio.wav'))),1)
        self.assertEqual(original_path.read_bytes(),original_audio)
        self.assertEqual(original_path.with_name('annotations.json').read_bytes(),labels)
        self.assertEqual(load_labels(original_path,require_verified=True)['events'][0]['sample'],1)

    def test_reopened_review_keeps_saved_model_results_and_capture_provenance(self):
        self._capture()
        w=self.w
        with patch.object(MemorySource,'start'):
            w._play()
        w.timer.stop()
        w.analyzer.tab.add(0.,{0:0},{})
        w.play_source.pos=w.tape_samples
        w._play_run['completed']=True
        self.assertTrue(w._save_waveform())
        path=w.last_saved
        before=json.loads(path.with_name('review.json').read_text())
        with patch('guitar_hmi.review.REVIEW_DIR',self.saved):
            self.assertTrue(w.load_audio_file(path))
        self.assertIsNone(w._play_run)
        w.test_notes.setText('Edited after reopening')
        self.assertTrue(w._save_waveform())
        after=json.loads(path.with_name('review.json').read_text())
        self.assertEqual(w.last_saved,path)
        self.assertEqual(after['last_playback'],before['last_playback'])
        self.assertEqual(after['segments'],before['segments'])
        self.assertEqual(after['segments'][0]['kind'],'live')
        self.assertEqual(after['test_notes'],'Edited after reopening')
        self.assertEqual(len(list(self.saved.glob('*/audio.wav'))),1)
        w._record()
        self.assertIsNone(w._review_metadata()['last_playback'])

    def test_external_import_is_copied_once_and_original_never_updated(self):
        path=Path(self.temp.name)/'external.wav'
        sf.write(path,np.zeros(480,np.float32),48000,subtype='FLOAT')
        original=path.read_bytes()
        self.assertTrue(self.w.load_audio_file(path))
        self.assertIsNone(self.w.last_saved)
        self.assertTrue(self.w._save_waveform())
        saved=self.w.last_saved
        self.w.test_notes.setText('New notes')
        self.assertTrue(self.w._save_waveform())
        self.assertEqual(self.w.last_saved,saved)
        self.assertEqual(path.read_bytes(),original)
        self.assertEqual(len(list(self.saved.glob('*/audio.wav'))),1)

    def test_capture_pause_append_and_save_exact_audio_separately(self):
        w = self.w
        self.assertFalse(w.save_btn.isEnabled())
        w.start()
        self.assertIsNone(self.input._stream)
        self._capture()
        # A block arriving during pause must not enter the saved waveform.
        self.input.on_block(np.ones(200, np.float32))
        w._record()
        self.assertFalse(w.save_btn.isEnabled())
        self.input.on_block(np.array([.004], np.float32))
        w._pause_recording()
        w.take_name.setText("soft test")
        w.test_notes.setText("Low E then quiet G, missed G")
        self.assertTrue(w._save_waveform())
        path = w.last_saved
        self.assertEqual(path.parent.parent, self.saved)
        np.testing.assert_array_equal(sf.read(path, dtype="float32")[0], w._tape())
        metadata = json.loads((path.parent / "review.json").read_text(encoding="utf-8"))
        self.assertEqual(metadata["test_notes"], "Low E then quiet G, missed G")
        self.assertEqual([(s["start_sample"], s["end_sample"]) for s in metadata["segments"]], [(0, 3), (3, 4)])
        self.assertIsNone(metadata["last_playback"])
        self.assertFalse(w._dirty)
        self.assertEqual(REVIEW_DIR.name, "review_recordings")
        self.assertNotIn("dataset", REVIEW_DIR.parts)

    def test_replay_saves_predictions_and_original_audio_then_invalidates_on_append(self):
        w = self.w
        self._capture()
        w.speed.setValue(25)
        w.speakers.setChecked(False)
        with patch.object(MemorySource, "start"):
            w._play()
        w.timer.stop()
        w.analyzer.tab.add(.01, {0: 2, 5: 0}, {})
        w.play_source.pos = w.tape_samples
        w.play_source.finished = True
        with patch.object(MainWindow, "_tick"):
            w._tick()
        self.assertTrue(w._save_waveform())
        meta = json.loads((w.last_saved.parent / "review.json").read_text(encoding="utf-8"))
        run = meta["last_playback"]
        self.assertTrue(run["completed"])
        self.assertEqual(run["speed"], .25)
        self.assertFalse(run["predictions_are_ground_truth"])
        self.assertEqual(run["predicted_notes"][0]["positions"], [{"string": 6, "fret": 2}, {"string": 1, "fret": 0}])
        self.assertEqual(sf.info(w.last_saved).frames, 3)  # No slow-motion expansion or tail silence.
        w._record()
        self.input.on_block(np.array([.01], np.float32))
        w._pause_recording()
        self.assertIsNone(w._review_metadata()["last_playback"])

    def test_import_reopen_cancel_clear_and_failed_load_preserve_tape(self):
        w = self.w
        original = save_snapshot(np.ones(200, np.float32)*.01, 48000,
            {"test_notes": "high E soft"}, self.saved, "old review")
        with patch.object(self.input, "start", side_effect=AssertionError("must not open input")):
            w.load_audio_file(original)
            w.start()
        self.assertEqual(w.test_notes.text(), "high E soft")
        self.assertEqual(w.take_name.text(), "old review")
        w.test_notes.setText("unsaved note")
        with patch("guitar_hmi.review.QMessageBox.question", return_value=QMessageBox.Cancel):
            w._clear()
        self.assertEqual(w.tape_samples, 200)
        self.assertEqual(w.test_notes.text(), "unsaved note")
        with self.assertRaises((OSError, RuntimeError)):
            w.load_audio_file(Path(self.temp.name) / "missing.wav")
        self.assertEqual(w.tape_samples, 200)
        with patch("guitar_hmi.review.QMessageBox.question", return_value=QMessageBox.Save):
            w._clear()
        self.assertEqual(w.tape_samples, 0)
        self.assertTrue(any("unsaved note" in p.read_text(encoding="utf-8") for p in self.saved.glob("*/review.json")))
        self.assertIsNone(self.input._stream)

    def test_save_failure_retains_unsaved_audio(self):
        self._capture()
        with patch("guitar_hmi.review.save_snapshot", side_effect=OSError("disk full")), \
             patch("guitar_hmi.review.QMessageBox.warning"):
            self.assertFalse(self.w._save_waveform())
        self.assertEqual(self.w.tape_samples, 3)
        self.assertTrue(self.w._dirty)

    def test_label_editor_saves_a_separate_copy_and_capture_invalidates_it(self):
        self._capture()
        with patch("guitar_hmi.annotation_editor.AnnotationEditor.exec", return_value=0):
            self.w._label_plucks()
        path = self.w.last_saved
        self.assertTrue(path.exists())
        self.assertEqual(path.parent.parent, self.saved)
        self.w._record()
        self.assertIsNone(self.w.last_saved)

    def test_existing_local_review_opens_its_labels_without_another_copy(self):
        self._capture()
        self.w._save_waveform()
        path = self.w.last_saved
        with patch("guitar_hmi.review.REVIEW_DIR", self.saved):
            self.w.load_audio_file(path)
        self.assertEqual(self.w.last_saved, path.resolve())
        with patch("guitar_hmi.annotation_editor.AnnotationEditor.exec", return_value=0), \
             patch.object(self.w, "_save_waveform", side_effect=AssertionError("must reuse the saved review")):
            self.w._label_plucks()

    def test_trimmed_labeler_take_is_adopted_and_later_saves_update_the_copy(self):
        from guitar_hmi.trimming import save_trimmed_review
        self._capture()
        w=self.w
        w._save_waveform()
        original=w.last_saved
        events=[dict(sample=i,string=6,fret=3,uncertain=False) for i in (0,1,2)]
        save_labels(original,events,verified=True)
        original_audio=original.read_bytes()
        original_labels=original.with_name('annotations.json').read_bytes()
        w.test_notes.setText('Updated notes before trimming')
        self.assertTrue(w._dirty)
        def trim_take(editor):
            editor._set_trim_range(1,3)
            self.assertTrue(editor._save_trimmed_copy())
            editor.dirty=False
            return 0
        with patch('guitar_hmi.review.REVIEW_DIR',self.saved), \
             patch('guitar_hmi.annotation_editor.AnnotationEditor.exec',new=trim_take), \
             patch('guitar_hmi.annotation_editor.QMessageBox.question',return_value=QMessageBox.Save), \
             patch('guitar_hmi.annotation_editor.save_trimmed_review',
                   side_effect=partial(save_trimmed_review,directory=self.saved)):
            w._label_plucks()
        self.assertNotEqual(w.last_saved,original)
        self.assertEqual(w.tape_samples,2)
        self.assertEqual(w.test_notes.text(),'Updated notes before trimming')
        self.assertIsNone(w._saved_playback)
        self.assertEqual([e['sample'] for e in load_labels(w.last_saved)['events']],[0,1])
        self.assertEqual(load_labels(w.last_saved)['status'],'draft')
        self.assertTrue(w._save_waveform())
        self.assertTrue(w._save_waveform())
        self.assertEqual(len(list(self.saved.glob('*/audio.wav'))),2)
        self.assertEqual(original.read_bytes(),original_audio)
        self.assertEqual(original.with_name('annotations.json').read_bytes(),original_labels)
        self.assertIn('trim_source',json.loads(w.last_saved.with_name('review.json').read_text()))

    def test_label_editor_uses_the_selected_continuous_model_for_position_suggestions(self):
        self._capture()
        for profile in ("cnn_plucks_v2", "cnn_plucks_v3", "cnn_plucks_v4", "cnn_plucks_v5", "cnn_plucks_v6"):
            self.w.analyzer.review_settings = {"kind":profile}
            with patch("guitar_hmi.annotation_editor.AnnotationEditor") as editor:
                self.w._label_plucks()
                self.assertEqual(editor.call_args.kwargs["suggestion_profile"],profile)
                editor.return_value.exec.assert_called_once()

    def test_noncontinuous_review_uses_main_v6_for_pluck_suggestions(self):
        self._capture()
        self.w.analyzer.review_settings={'kind':'dsp'}
        with patch('guitar_hmi.annotation_editor.AnnotationEditor') as editor:
            self.w._label_plucks()
        self.assertEqual(editor.call_args.kwargs['suggestion_profile'],'cnn_plucks_v6')

    def test_launcher_routes_to_one_review_tool(self):
        import launcher
        from types import SimpleNamespace
        fake = SimpleNamespace(_input_args=lambda: ["--source", "live", "--channel", "1"],
            _model_args=lambda: ["--analyzer", "cnn_context"], _run=lambda *args: None)
        with patch.object(fake, "_run") as run:
            launcher.Launcher.review(fake)
            self.assertEqual(run.call_args.args[1], "run_review.py")
            self.assertEqual(run.call_args.args[2], ["--channel", "1", "--analyzer", "cnn_context"])
            with patch("launcher.QFileDialog.getOpenFileName", return_value=("saved.wav", "")):
                launcher.Launcher.play_file(fake)
            self.assertEqual(run.call_args.args[1], "run_review.py")
            self.assertIn("saved.wav", run.call_args.args[2])


class MemoryReviewTests(QtTestCase):
    def test_quarter_speed_provides_full_analysis_tail_and_pause_does_not_advance(self):
        data = np.array([.1, -.2, .3], np.float32)
        source = MemorySource(data, 1000, speed=.25, speakers=False)
        source.start()
        try:
            source.pause(True)
            time.sleep(.025)  # Let any in-flight write finish before measuring the pause.
            before = source.ring.total
            time.sleep(.04)
            self.assertEqual(source.ring.total, before)
            source.pause(False)
            source._thread.join(timeout=4)
            self.assertTrue(source.finished)
            self.assertGreaterEqual(source.ring.total, len(data) + 600)
            np.testing.assert_array_equal(source.ring.get_range(0, len(data)), data)
            self.assertEqual(source.pos, len(data))
        finally:
            source.stop()


if __name__ == "__main__":
    unittest.main()
