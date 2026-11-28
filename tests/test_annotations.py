"""Manual label integrity, timestamp scoring and review editor lifecycle."""
import hashlib
import json
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import tempfile
import unittest
from tests.qt_support import QtTestCase
import io
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
from PySide6.QtWidgets import QApplication, QMessageBox

from guitar_hmi.annotations import audio_identity, load_labels, match_times, save_labels
from guitar_hmi.annotation_editor import AnnotationEditor
from experiments.evaluate_annotations import rates, score_labels


class AnnotationTests(QtTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name)/"audio.wav"
        sf.write(self.path, np.zeros(48000, np.float32), 48000, subtype="FLOAT")
        self.event = dict(sample=4800, string=6, fret=0, uncertain=False)

    def tearDown(self):
        self.temp.cleanup()

    def test_draft_requires_confirmation_and_audio_hash_match(self):
        before = hashlib.sha256(self.path.read_bytes()).hexdigest()
        save_labels(self.path, [self.event])
        with self.assertRaisesRegex(ValueError, "draft"):
            load_labels(self.path, require_verified=True)
        save_labels(self.path, [self.event], verified=True)
        saved = load_labels(self.path, require_verified=True)
        self.assertEqual(saved["events"], [self.event])
        self.assertEqual(hashlib.sha256(self.path.read_bytes()).hexdigest(), before)
        sf.write(self.path, np.ones(48000, np.float32)*.01, 48000, subtype="FLOAT")
        with self.assertRaisesRegex(ValueError, "do not match"):
            load_labels(self.path)
        with self.assertRaisesRegex(ValueError, "changed while"):
            save_labels(self.path, [self.event], expected_hash=before)

    def test_uncertain_and_empty_labels_cannot_be_verified_accidentally(self):
        with self.assertRaisesRegex(ValueError, "uncertain"):
            save_labels(self.path, [dict(self.event, uncertain=True)], verified=True)
        with self.assertRaisesRegex(ValueError, "no notes"):
            save_labels(self.path, [], verified=True)
        saved = save_labels(self.path, [], verified=True, no_notes=True)
        self.assertTrue(saved["no_notes"])
        with self.assertRaisesRegex(ValueError, "no-note"):
            save_labels(self.path, [self.event], verified=True, no_notes=True)

    def test_invalid_coordinates_and_duplicate_times_are_rejected(self):
        for changes in [dict(sample=-1), dict(sample=48000), dict(string=0),
                        dict(fret=20), dict(sample=True), dict(uncertain="no")]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                save_labels(self.path, [dict(self.event, **changes)])
        with self.assertRaisesRegex(ValueError, "distinct"):
            save_labels(self.path, [self.event, dict(self.event, string=5)])

    def test_analyzed_recordings_cannot_be_declared_untouched_holdout(self):
        save_labels(self.path, [self.event], verified=True, partition="holdout")
        (self.path.parent/"analysis.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "already informed"):
            load_labels(self.path)
        with self.assertRaisesRegex(ValueError, "already informed"):
            save_labels(self.path, [self.event], partition="holdout")

    def test_matches_by_time_even_when_a_later_prediction_has_the_right_pitch(self):
        labels = dict(sample_rate=48000, events=[self.event, dict(self.event, sample=24000, string=2)])
        predictions = [dict(time_s=.11, positions=[dict(string=2, fret=0)]),
                       dict(time_s=.51, positions=[dict(string=6, fret=0)])]
        scored = score_labels(labels, predictions)
        self.assertEqual(scored["counts"]["timing_matched"], 2)
        self.assertEqual(scored["counts"]["position_correct"], 0)
        self.assertEqual(scored["counts"]["matched_wrong_pitch"], 2)
        self.assertEqual(scored["records"][0]["predicted"]["time_s"], .11)

    def test_tolerance_misses_extras_and_wrong_string_are_separate(self):
        labels = dict(sample_rate=48000, events=[dict(self.event, string=3)])  # open G3
        scored = score_labels(labels, [dict(time_s=.11, positions=[dict(string=4, fret=5)]),
                                      dict(time_s=.4, positions=[dict(string=6, fret=0)])])
        self.assertEqual(scored["counts"]["correct_pitch_wrong_position"], 1)
        self.assertEqual(scored["counts"]["extra"], 1)
        missed = score_labels(labels, [dict(time_s=.2, positions=[dict(string=3, fret=0)])])
        self.assertEqual(missed["counts"]["missed"], 1)
        self.assertEqual(missed["counts"]["extra"], 1)
        self.assertEqual(match_times([.1], [.15], .05)[0], [(0, 0)])

    def test_matcher_maximizes_matches_before_minimizing_error(self):
        pairs, extras = match_times([.1, .18], [.055, .14], .05)
        self.assertEqual(pairs, [(0, 0), (1, 1)])
        self.assertEqual(extras, [])
        self.assertEqual(match_times([], [.1]), ([], [0]))
        self.assertEqual(match_times([.1], []), ([(0, None)], []))

    def test_no_note_take_can_measure_false_predictions(self):
        scored = score_labels(dict(sample_rate=48000, events=[]),
            [dict(time_s=.3, positions=[dict(string=6, fret=0)])])
        measured = rates(scored["counts"], 10)
        self.assertEqual(measured["extra_per_minute"], 6)
        self.assertIsNone(measured["onset_recall"])

    def test_benchmark_requires_verified_labels_and_preserves_existing_reports(self):
        from experiments.evaluate_annotations import main
        root = Path(self.temp.name)
        report = root/"baseline.json"
        argv = ["evaluate_annotations", "--dir", str(root), "--profiles", "dsp", "--report", str(report)]
        save_labels(self.path, [self.event])
        with patch.object(sys, "argv", argv), patch("sys.stderr", new_callable=io.StringIO), self.assertRaises(SystemExit) as error:
            main()
        self.assertEqual(error.exception.code, 2)
        self.assertFalse(report.exists())
        save_labels(self.path, [], verified=True, no_notes=True)
        held = root/"held"
        held.mkdir()
        held_audio = held/"audio.wav"
        sf.write(held_audio, np.zeros(4800, np.float32), 48000, subtype="FLOAT")
        save_labels(held_audio, [], verified=True, no_notes=True, partition="holdout")
        with patch.object(sys, "argv", argv), patch("sys.stdout", new_callable=io.StringIO):
            main()
        payload = json.loads(report.read_text())
        counts = payload["profiles"]["dsp"]["counts"]
        self.assertEqual(counts["expected"], 0)
        self.assertEqual(counts["extra"], 0)
        self.assertEqual(len(payload["profiles"]["dsp"]["takes"]), 1)
        self.assertEqual(len(payload["skipped_other_partition"]), 1)
        before = report.read_bytes()
        with patch.object(sys, "argv", argv), patch("sys.stderr", new_callable=io.StringIO), self.assertRaises(SystemExit):
            main()
        self.assertEqual(report.read_bytes(), before)


class EditorTests(QtTestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name)/"audio.wav"
        sf.write(self.path, np.zeros(48000, np.float32), 48000, subtype="FLOAT")
        self.w = AnnotationEditor(self.path, "test pattern", auto_suggest=False)
        self.w.string.setCurrentIndex(self.w.string.findData(6))

    def tearDown(self):
        self.w.dirty = False
        self.w.close()
        self.temp.cleanup()

    def test_add_update_save_reopen_and_edit_invalidates_verification(self):
        w = self.w
        self.assertEqual(w.events, [])  # No predicted/prompted notes become ground truth.
        w.time.setValue(.123456)
        w.string.setCurrentIndex(w.string.findData(6))
        w._add()
        self.assertEqual(w.events[0]["sample"], round(.123456*48000))
        w.verified.setChecked(True)
        self.assertTrue(w._save())
        self.assertEqual(load_labels(self.path)["status"], "verified")
        w.table.selectRow(0)
        w.fret.setValue(2)
        w._update()
        self.assertFalse(w.verified.isChecked())
        self.assertTrue(w._save())
        reopened = AnnotationEditor(self.path, auto_suggest=False)
        self.assertEqual(reopened.events[0]["fret"], 2)
        self.assertFalse(reopened.verified.isChecked())
        reopened.close()

    def test_escape_and_window_close_protect_unsaved_labels(self):
        self.w.show()
        self.w.time.setValue(.1)
        self.w._add()
        with patch("guitar_hmi.annotation_editor.QMessageBox.question", return_value=QMessageBox.Cancel):
            self.w.reject()
            self.assertTrue(self.w.isVisible())
            self.w.close()
            self.assertTrue(self.w.isVisible())
        with patch("guitar_hmi.annotation_editor.QMessageBox.question", return_value=QMessageBox.Save):
            self.w.reject()
        self.assertFalse(self.w.isVisible())
        self.assertEqual(load_labels(self.path)["status"], "draft")

    def test_failed_save_retains_work_and_playback_uses_selected_audio(self):
        self.w.time.setValue(.4)
        self.w._add()
        with patch("guitar_hmi.annotation_editor.save_labels", side_effect=OSError("disk full")), \
             patch("guitar_hmi.annotation_editor.QMessageBox.warning"):
            self.assertFalse(self.w._save())
        self.assertTrue(self.w.dirty)
        with patch("guitar_hmi.annotation_editor.AudioPreview") as play:
            play.return_value.finished = False
            self.w._listen()
            segment, sr = play.call_args.args
            self.assertEqual(len(segment), round(.6*48000))
            self.assertEqual(sr, 48000)
        self.w._stop_preview()

    def test_adjustable_preview_plays_exact_samples_and_clips_at_file_edges(self):
        w = self.w
        w.audio = np.arange(48000, dtype=np.float32) / 48000
        for cursor, before, after, lo, hi in [(.4, .2, .3, 9600, 33600),
                (.05, .2, .1, 0, 7200), (.95, .1, 2, 40800, 48000)]:
            with self.subTest(cursor=cursor):
                w.time.setValue(cursor)
                w.listen_before.setValue(before)
                w.listen_after.setValue(after)
                with patch("guitar_hmi.annotation_editor.AudioPreview") as play:
                    play.return_value.finished = False
                    w._listen()
                np.testing.assert_array_equal(play.call_args.args[0], w.audio[lo:hi])
                self.assertEqual(w.listen_region.getRegion(), (lo/48000, hi/48000))
                self.assertIn(f"{(hi-lo)/48000:.3f} s total", w.listen_range.text())
        w._stop_preview()

    def test_empty_preview_is_disabled_and_settings_do_not_change_labels(self):
        w = self.w
        w.time.setValue(.2)
        w._add()
        w.verified.setChecked(True)
        w._save()
        labels = (self.path.parent/"annotations.json").read_bytes()
        audio = self.path.read_bytes()
        w.listen_before.setValue(0)
        w.listen_after.setValue(0)
        self.assertFalse(w.listen_btn.isEnabled())
        with patch("guitar_hmi.annotation_editor.AudioPreview") as play:
            w._listen()
            play.assert_not_called()
        self.assertFalse(w.dirty)
        self.assertTrue(w.verified.isChecked())
        self.assertEqual((self.path.parent/"annotations.json").read_bytes(), labels)
        self.assertEqual(self.path.read_bytes(), audio)


if __name__ == "__main__":
    unittest.main()
