"""Sequence capture, labels, controls and separation from training clips."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import json
import tempfile
import unittest
from tests.qt_support import QtTestCase
from pathlib import Path

import numpy as np
import soundfile as sf
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt

from guitar_hmi.exercise_recorder import ExerciseCapture, ExerciseRecorder, build_exercise_plan
from guitar_hmi.recorder import RecorderWindow
from guitar_hmi.sources import AudioSource, PromptedSimSource


class ExerciseRecorderTests(QtTestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_validation_plan_and_chord_shapes(self):
        plan = build_exercise_plan("validation", ["open_strings"], 2, 1)
        self.assertEqual([p.take for p in plan], list(range(1, 9)))
        self.assertEqual([p.condition for p in plan[:4]],
                         ["normal_slow", "soft_slow", "normal_fast", "soft_fast"])
        self.assertEqual([p.interval for p in plan[:4]], [1, 1, .25, .25])
        chords = build_exercise_plan("chords", ["cowboy"], 1, .8)
        self.assertEqual(chords[0].items, ["C", "G", "Am", "F"])
        self.assertTrue(chords[0].chords)

    def test_simulator_can_follow_fast_cues_without_random_delay(self):
        source = PromptedSimSource(48000, seed=0)
        source.request({0: 0}, delay_s=0)
        self.assertEqual(source._play_at, source.ring.total)
        audio = source._next_block(source.ring.total)
        self.assertGreater(float(np.max(np.abs(audio))), 0)

    def test_streaming_capture_keeps_all_samples_and_flags_overrun(self):
        source = AudioSource(48000)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "take.wav"
            capture = ExerciseCapture(source, path)
            values = np.linspace(-.01, .01, 1000, dtype=np.float32)
            source.ring.write(values[:300])
            capture.drain()
            source.ring.write(values[300:])
            capture.close()
            audio, sr = sf.read(path, dtype="float32")
            np.testing.assert_array_equal(audio, values)
            self.assertEqual(sr, 48000)
            self.assertFalse(capture.overrun)
            capture = ExerciseCapture(source, Path(directory) / "overflow.wav")
            source.ring.write(np.zeros(source.ring.size + 1, np.float32))
            capture.close()
            self.assertTrue(capture.overrun)

    def test_gui_keep_redo_skip_and_metadata_without_pitch_gate(self):
        source = AudioSource(48000)
        with tempfile.TemporaryDirectory() as directory:
            panel = ExerciseRecorder(source, directory)
            panel.regimen.setCurrentIndex(panel.regimen.findData("validation"))
            for i in range(1, panel.exercises.count()):
                panel.exercises.item(i).setCheckState(Qt.Unchecked)
            panel.start_session()
            panel.record_take()
            source.ring.write(np.ones(1000, np.float32) * .0001)
            panel.finish_take()
            self.assertTrue(panel.keep_button.isEnabled())
            panel.keep_take()
            path = panel.saved_paths[0]
            meta = json.loads(path.with_suffix(".json").read_text())
            self.assertEqual(meta["condition"], "normal_slow")
            self.assertEqual(meta["notes"][0], [6, 0])
            self.assertEqual(meta["purpose"], "evaluation")
            self.assertFalse((Path(directory) / "labels.csv").exists())
            panel.record_take()
            partial = panel.capture.path
            source.ring.write(np.zeros(10, np.float32))
            panel.finish_take()
            panel.redo_take()
            self.assertFalse(partial.exists())
            self.assertEqual(panel.index, 1)
            panel.skip_take()
            self.assertEqual(panel.index, 2)
            panel.end_session()
            self.assertEqual(len(panel.saved_paths), 1)
            panel.close()

    def test_chord_json_is_compatible_and_unconfirmed_audio_is_preserved(self):
        source = AudioSource(48000)
        with tempfile.TemporaryDirectory() as directory:
            panel = ExerciseRecorder(source, directory)
            panel.regimen.setCurrentIndex(panel.regimen.findData("chords"))
            panel.start_session()
            panel.record_take()
            source.ring.write(np.zeros(300, np.float32))
            panel.finish_take()
            panel.keep_take()
            meta = json.loads(panel.saved_paths[0].with_suffix(".json").read_text())
            self.assertEqual(meta["chords"], ["C", "G", "Am", "F"])
            self.assertEqual(len(meta["shapes"]), 4)
            self.assertNotIn("notes", meta)
            panel.record_take()
            partial = panel.capture.path
            source.ring.write(np.zeros(100, np.float32))
            panel.end_session()
            self.assertTrue(partial.exists())
            self.assertFalse(partial.with_suffix(".json").exists())
            panel.close()

    def test_one_shared_source_cannot_record_both_tabs(self):
        source = AudioSource(48000)
        with tempfile.TemporaryDirectory() as directory:
            window = RecorderWindow(source, directory)
            panel = window.exercise_recorder
            panel.start_session()
            self.assertFalse(window.tabs.isTabEnabled(0))
            panel.end_session()
            self.assertTrue(window.tabs.isTabEnabled(0))
            window._start_session()
            self.assertFalse(window.tabs.isTabEnabled(1))
            window._end_session()
            self.assertTrue(window.tabs.isTabEnabled(1))
            window.close()


if __name__ == "__main__":
    unittest.main()
