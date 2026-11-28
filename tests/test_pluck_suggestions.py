"""Raw proposal coverage, human confirmation, async safety and saved provenance."""
import copy
import json
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import tempfile
import threading
import time
import unittest
from tests.qt_support import QtTestCase
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import soundfile as sf
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QPointF, Qt

from guitar_hmi.annotation_editor import AnnotationEditor
from guitar_hmi.annotations import load_labels, save_labels
from guitar_hmi.pluck_suggestions import merge_suggestions, suggest_plucks


def proposal(sample=9600, string=6, fret=3):
    return dict(sample=sample, string=string, fret=fret, uncertain=True,
                suggestion=dict(run_id="test-run", sample=sample, string=string, fret=fret, attack_score=.9))


def result(events=None):
    return dict(events=[proposal()] if events is None else events,
                run=dict(id="test-run", analyzer=dict(kind="cnn_plucks", model_files=[])))


class SuggestionTests(QtTestCase):
    def test_raw_candidates_include_rejected_notes_and_flush_final_attacks(self):
        audio = np.arange(48000, dtype=np.float32) / 48000
        original = audio.copy()
        onset = SimpleNamespace(emitted=[])
        class Analyzer:
            onsets = onset
            tab = SimpleNamespace(notes=[])
            def process(self, ring):
                if ring.total >= 48000 + 12000 and not self.onsets.emitted:
                    self.onsets.emitted.extend([dict(time=t, score=.8) for t in (.2, .5, .99, 1.1)])
                    self.tab.notes.extend([SimpleNamespace(time=.2, frets={0:3}),
                                           SimpleNamespace(time=.99, frets={3:0})])
        with patch("guitar_hmi.pluck_suggestions.make_analyzer", return_value=Analyzer()) as factory, \
             patch("guitar_hmi.pluck_suggestions.describe_analyzer", return_value={"kind":"cnn_plucks"}):
            progress = []
            found = suggest_plucks(audio, 48000, progress.append)
        factory.assert_called_once_with("cnn_plucks_v6", 48000, chords="dsp")
        self.assertEqual([e["sample"] for e in found["events"]], [9600, 24000, 47520])
        self.assertEqual([e["string"] for e in found["events"]], [6, None, 3])
        self.assertTrue(all(e["uncertain"] for e in found["events"]))
        self.assertEqual(progress[-1], 100)
        np.testing.assert_array_equal(audio, original)

    def test_merge_keeps_manual_edits_and_reruns_do_not_duplicate(self):
        existing = [dict(sample=10000, string=1, fret=2, uncertain=False)]
        original = copy.deepcopy(existing)
        proposed = [proposal(9600), proposal(24000)]
        merged, added = merge_suggestions(existing, proposed, 48000)
        self.assertEqual(existing, original)
        self.assertEqual(merged[0], original[0])
        self.assertEqual(added, 1)
        again, added = merge_suggestions(merged, proposed, 48000)
        self.assertEqual(again, merged)
        self.assertEqual(added, 0)

    def test_cancel_does_not_even_load_a_model(self):
        with patch("guitar_hmi.pluck_suggestions.make_analyzer") as factory:
            self.assertIsNone(suggest_plucks(np.zeros(480), 48000, cancelled=lambda:True))
        factory.assert_not_called()

    def test_suggestions_use_the_selected_profile_without_changing_detection_times(self):
        analyzer = SimpleNamespace(onsets=SimpleNamespace(emitted=[]),tab=SimpleNamespace(notes=[]),
                                   process=lambda ring: None)
        for profile in ("cnn_plucks_v2", "cnn_plucks_v3", "cnn_plucks_v4", "cnn_plucks_v5", "cnn_plucks_v6"):
            with self.subTest(profile=profile), \
                 patch("guitar_hmi.pluck_suggestions.make_analyzer",return_value=analyzer) as factory, \
                 patch("guitar_hmi.pluck_suggestions.describe_analyzer",return_value={"kind":profile}):
                output = suggest_plucks(np.zeros(480,np.float32),48000,profile=profile)
                factory.assert_called_once_with(profile,48000,chords="dsp")
                self.assertEqual(output["run"]["analyzer"]["kind"],profile)
                self.assertEqual(output["events"],[])


class SuggestionEditorTests(QtTestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name)/"audio.wav"
        sf.write(self.path, np.zeros(48000, np.float32), 48000, subtype="FLOAT")
        self.original = self.path.read_bytes()
        self.w = AnnotationEditor(self.path, auto_suggest=False)

    def wait_worker(self):
        deadline = time.monotonic() + 5
        while self.w._suggest_worker is not None and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(.002)
        self.app.processEvents()
        self.assertIsNone(self.w._suggest_worker, "worker did not finish")

    def tearDown(self):
        if self.w._suggest_worker is not None:
            self.w._suggest_worker.requestInterruption()
            self.wait_worker()
        self.w.dirty = False
        self.w.close()
        self.temp.cleanup()

    def test_suggestions_stay_draft_until_each_is_confirmed_and_preserve_origins(self):
        w = self.w
        w._suggestions_ready(result([proposal(), proposal(24000, None, None)]))
        self.assertFalse((self.path.parent/"annotations.json").exists())
        self.assertEqual(self.path.read_bytes(), self.original)
        self.assertIn("2 need review", w.review_count.text())
        self.assertTrue(w._save())
        saved = load_labels(self.path)
        self.assertEqual(saved["annotation_method"], "model_assisted_waveform_and_listening")
        self.assertEqual(saved["suggestion_runs"][0]["id"], "test-run")
        self.assertEqual(saved["status"], "draft")
        w.verified.setChecked(True)
        with patch("guitar_hmi.annotation_editor.QMessageBox.warning"):
            self.assertFalse(w._save())
        w.table.selectRow(0)
        w.time.setValue(.21)
        w._confirm()
        self.assertEqual(w.table.currentRow(), 1)
        self.assertFalse(w.events[0]["uncertain"])
        self.assertEqual(w.events[0]["suggestion"]["sample"], 9600)
        self.assertEqual(w.events[0]["sample"], 10080)
        self.assertEqual(w.fret.value(), -1)
        with patch("guitar_hmi.annotation_editor.QMessageBox.warning"):
            w._confirm()
        self.assertTrue(w.events[1]["uncertain"])
        w.string.setCurrentIndex(w.string.findData(2))
        w.fret.setValue(0)
        w._confirm()
        self.assertIn("0 need review", w.review_count.text())
        w.verified.setChecked(True)
        self.assertTrue(w._save())
        self.assertEqual(load_labels(self.path, require_verified=True)["events"][1]["string"], 2)
        self.assertEqual(self.path.read_bytes(), self.original)

    def test_unknown_positions_are_only_allowed_for_uncertain_drafts(self):
        unknown = proposal(string=None, fret=None)
        save_labels(self.path, [unknown])
        self.assertIsNone(load_labels(self.path)["events"][0]["string"])
        with self.assertRaisesRegex(ValueError, "string"):
            save_labels(self.path, [dict(unknown, uncertain=False)])
        with self.assertRaises(ValueError):
            save_labels(self.path, [unknown], verified=True)

    def test_detecting_again_keeps_existing_labels_and_their_edits(self):
        w = self.w
        w.events = [dict(sample=9800, string=1, fret=2, uncertain=False)]
        w._refresh()
        w.verified.setChecked(True)
        w._suggestions_ready(result())
        self.assertEqual(w.events, [dict(sample=9800, string=1, fret=2, uncertain=False)])
        self.assertFalse(w.verified.isChecked())
        self.assertTrue(w.dirty)
        self.assertEqual(len(w.suggestion_runs), 1)

    def test_empty_detection_never_declares_no_notes_or_verifies(self):
        self.w._suggestions_ready(result([]))
        self.assertEqual(self.w.events, [])
        self.assertFalse(self.w.no_notes.isChecked())
        self.assertFalse(self.w.verified.isChecked())
        self.assertTrue(self.w._save())
        self.assertEqual(load_labels(self.path)["annotation_method"], "model_assisted_waveform_and_listening")

    def test_removing_a_suggestion_keeps_selected_row_and_controls_in_sync(self):
        w = self.w
        w._suggestions_ready(result([proposal(), proposal(24000, 2, 0)]))
        w.table.selectRow(0)
        w._remove()
        self.assertEqual(w.events[0]["sample"], 24000)
        w.table.selectRow(0)
        self.assertEqual(w.time.value(), .5)
        self.assertEqual(w.string.currentData(), 2)
        self.assertEqual(w.fret.value(), 0)
        w._confirm()
        self.assertEqual(w.events[0]["sample"], 24000)
        self.assertEqual(w.events[0]["string"], 2)

    def test_overview_marker_selects_the_label_and_closeup_refines_its_time(self):
        w = self.w
        w._suggestions_ready(result([proposal(), proposal(24000, 2, 0)]))
        w.show(); self.app.processEvents()
        point = w.overview.plotItem.vb.mapViewToScene(QPointF(.5, 0))
        w._click(SimpleNamespace(button=lambda:Qt.LeftButton, scenePos=lambda:point), w.overview)
        self.assertEqual(w.table.currentRow(), 1)
        self.assertEqual(w.string.currentData(), 2)
        point = w.detail.plotItem.vb.mapViewToScene(QPointF(.51, 0))
        w._click(SimpleNamespace(button=lambda:Qt.LeftButton, scenePos=lambda:point), w.detail)
        self.assertAlmostEqual(w.time.value(), .51, places=5)
        w._confirm()
        self.assertEqual(w.events[1]["sample"], round(.51*48000))

    def test_background_job_finishes_and_a_failure_preserves_labels(self):
        with patch("guitar_hmi.annotation_editor.suggest_plucks", return_value=result()):
            self.w._suggest()
            self.assertFalse(self.w.save_btn.isEnabled())
            self.wait_worker()
        self.assertTrue(self.w.save_btn.isEnabled())
        self.assertEqual(len(self.w.events), 1)
        before = copy.deepcopy(self.w.events)
        self.w.verified.setChecked(True)
        with patch("guitar_hmi.annotation_editor.suggest_plucks", side_effect=ValueError("missing weights")), \
             patch("guitar_hmi.annotation_editor.QMessageBox.warning") as warning:
            self.w._suggest()
            self.wait_worker()
        warning.assert_called_once()
        self.assertEqual(self.w.events, before)
        self.assertTrue(self.w.verified.isChecked())

    def test_close_cancels_running_detection_without_applying_partial_results(self):
        entered = threading.Event()
        def pending(audio, sr, progress, cancelled, profile="cnn_plucks"):
            entered.set()
            while not cancelled():
                time.sleep(.002)
            return None
        with patch("guitar_hmi.annotation_editor.suggest_plucks", side_effect=pending):
            self.w.show()
            self.w._suggest()
            self.assertTrue(entered.wait(2))
            self.w.reject()
            self.wait_worker()
        self.assertEqual(self.w.events, [])
        self.assertFalse(self.w.dirty)
        self.assertFalse(self.w.isVisible())

    def test_only_fresh_unlabeled_windows_autodetect_once(self):
        self.w._auto_suggest = True
        with patch.object(self.w, "_suggest") as detect:
            self.w.show()
            self.app.processEvents()
            self.w.hide()
            self.w.show()
            self.app.processEvents()
        detect.assert_called_once()
        self.w.hide()
        save_labels(self.path, [dict(sample=9600, string=6, fret=3, uncertain=False)], verified=True)
        before = (self.path.parent/"annotations.json").read_bytes()
        reopened = AnnotationEditor(self.path)
        with patch.object(reopened, "_suggest") as detect:
            reopened.show()
            self.app.processEvents()
        detect.assert_not_called()
        self.assertTrue(reopened.verified.isChecked())
        reopened.close()
        self.assertEqual((self.path.parent/"annotations.json").read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
