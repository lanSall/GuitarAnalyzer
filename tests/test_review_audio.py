"""Review files stay lossless, separate, replayable and linked to the right run."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import hashlib
import json
import tempfile
import time
import unittest
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
from PySide6.QtWidgets import QApplication, QMessageBox

from guitar_hmi.analysis import DspAnalyzer
from guitar_hmi.review import ReviewWindow
from guitar_hmi.review_files import REVIEW_DIR, read_audio, save_snapshot
from guitar_hmi.sources import AudioSource, MemorySource
from guitar_hmi.ui import MainWindow


class ReviewFileTests(unittest.TestCase):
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


class ReviewWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.saved = Path(self.temp.name) / "separate_reviews"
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

    def test_label_editor_uses_the_selected_continuous_model_for_position_suggestions(self):
        self._capture()
        for profile in ("cnn_plucks_v2", "cnn_plucks_v3", "cnn_plucks_v4"):
            self.w.analyzer.review_settings = {"kind":profile}
            with patch("guitar_hmi.annotation_editor.AnnotationEditor") as editor:
                self.w._label_plucks()
                self.assertEqual(editor.call_args.kwargs["suggestion_profile"],profile)
                editor.return_value.exec.assert_called_once()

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


class MemoryReviewTests(unittest.TestCase):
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
