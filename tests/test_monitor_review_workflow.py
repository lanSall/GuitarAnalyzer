"""Inspection and listening must preserve input audio and the running analyzer."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import unittest
from tests.qt_support import QtTestCase
from unittest.mock import patch

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from guitar_hmi.analysis import DspAnalyzer
from guitar_hmi.recording_waveform import RecordingWaveform
from guitar_hmi.review import ReviewWindow
from guitar_hmi.sources import MemorySource
from guitar_hmi.ui import MainWindow
from tests.test_annotation_playback import FakeStream
from tests.test_review_audio import FakeInput


class InspectionTests(QtTestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.source = FakeInput()
        self.w = MainWindow(self.source, DspAnalyzer(48000), sheet=False)

    def tearDown(self):
        self.w.close()

    def test_held_scroll_still_processes_audio_without_duplicate_history(self):
        w = self.w
        self.source.ring.write(np.zeros(4800, np.float32))
        w._tick()
        w.follow.setChecked(False)
        w.timeline.setXRange(-2, 6, padding=0)
        original_range = w.timeline.viewRange()[0]
        self.source.ring.write(np.zeros(4800, np.float32))
        w._tick()
        self.assertAlmostEqual(w.hist_t[-1], .2)
        self.assertEqual(w.timeline.viewRange()[0], original_range)
        length = len(w.hist_t)
        w._tick()
        self.assertEqual(len(w.hist_t), length)
        w.follow.setChecked(True)
        self.assertAlmostEqual(w.timeline.viewRange()[0][1], .2)

    def test_old_predictions_remain_inspectable_and_revisions_update_table(self):
        w = self.w
        note = w.analyzer.tab.add(1., {0: 2}, {})
        w.analyzer.tab.add(100., {5: 0}, {})
        w.timeline.setXRange(94, 102, padding=0)
        w._update_detections()
        w._inspect_detection(0)
        self.assertIn(note, w.tab_items)
        self.assertFalse(w.follow.isChecked())
        self.assertEqual(w.detected.item(0, 1).text(), "F#2")
        self.assertEqual(w.detected.item(0, 2).text(), "6")
        w.analyzer.tab.update(note, {1: 0})
        w._update_detections()
        self.assertEqual(w.detected.item(0, 1).text(), "A2")
        self.assertEqual(w.detected.item(0, 2).text(), "5")

    def test_black_signal_plots_and_usable_view_toggles(self):
        w = self.w
        self.assertEqual(w.timeline.backgroundBrush().color().name(), "#000000")
        self.assertEqual(w.spectrum.backgroundBrush().color().name(), "#000000")
        w.pane_actions[0].trigger()
        self.assertTrue(w.fretboard.isHidden())
        w._reset_layout()
        self.assertFalse(w.fretboard.isHidden())

    def test_waveform_chunk_boundaries_preserve_peaks_and_original_amplitude(self):
        wave = RecordingWaveform(1000)
        audio = np.array([0, 1.2, -.4, .1, .3, -.8, .4, .2, .7, -.1, .9], np.float32)
        wave.append(audio[:3])
        wave.append(audio[3:8])
        wave.append(audio[8:])
        wave.refresh()
        np.testing.assert_allclose(wave.curve.yData, [-.4, 1.2, -.8, .7, .9, .9])
        audio[:] = 0
        wave.refresh()
        self.assertEqual(wave.samples, 11)
        self.assertAlmostEqual(max(wave.curve.yData), 1.2)
        wave.reset()
        wave.refresh()
        self.assertEqual(wave.samples, 0)
        self.assertEqual(len(wave.curve.yData or []), 0)
        wave.close()


class ReviewInspectionTests(QtTestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.input = FakeInput()
        self.w = ReviewWindow(self.input, lambda: DspAnalyzer(48000))
        self.stream_patch = patch("guitar_hmi.audio_preview.sd.OutputStream", side_effect=FakeStream)
        self.stream_patch.start()

    def tearDown(self):
        with patch.object(self.w, "_confirm_discard", return_value=True):
            self.w.close()
        self.stream_patch.stop()

    def capture(self):
        self.w._record()
        self.input.on_block(np.arange(48000, dtype=np.float32)/48000)
        self.w._pause_recording()

    def test_incremental_waveform_does_not_duplicate_paused_audio(self):
        self.capture()
        w = self.w
        original = w._tape()
        w._sync_waveform(force=True)
        w._sync_waveform(force=True)
        self.assertEqual(w.waveform.samples, len(original))
        w._record()
        self.input.on_block(np.zeros(11, np.float32))
        w._pause_recording()
        self.assertEqual(w.waveform.samples, len(original)+11)
        np.testing.assert_array_equal(w._tape()[:len(original)], original)

    def test_listening_suspends_and_resumes_same_model_context(self):
        self.capture()
        w = self.w
        with patch.object(MemorySource, "start"):
            w._play()
        w.timer.stop()
        source, analyzer, run = w.play_source, w.analyzer, w._play_run
        source.pos = 12345
        source.ring.write(np.arange(480, dtype=np.float32)/480)
        original_total = source.ring.total
        original_tape = w._tape().copy()
        w._set_cursor(.4)
        w._listen_section()
        self.assertTrue(source._paused)
        self.assertTrue(w._playback_suspended)
        stream = w._preview.stream
        stream.pump(4800, 10.2)
        stream.time = 10.25
        w._preview_tick()
        self.assertAlmostEqual(w.waveform.playhead.value(), .3)
        self.assertAlmostEqual(w.listen_cursor.value(), .4)
        self.assertEqual(source.ring.total, original_total)
        self.assertIs(w.analyzer, analyzer)
        self.assertIs(w._play_run, run)
        with patch.object(source, "start") as start:
            w._pause_playback()
            start.assert_called_once()
        self.assertTrue(stream.closed)
        self.assertIs(w.play_source, source)
        self.assertEqual(source.pos, 12345)
        np.testing.assert_array_equal(w._tape(), original_tape)

    def test_preview_cursor_changes_stop_repeat_and_leave_predictions_unchanged(self):
        self.capture()
        w = self.w
        w.analyzer.tab.add(.2, {0: 3}, {})
        w.loop_section.setChecked(True)
        w._listen_section()
        stream = w._preview.stream
        stream.options['finished_callback']()
        w._preview_tick()
        self.assertIsNot(w._preview.stream, stream)
        self.assertTrue(stream.closed)
        w.listen_cursor.setValue(.3)
        self.assertIsNone(w._preview)
        self.assertFalse(w.preview_timer.isActive())
        self.assertEqual(len(w.analyzer.tab.notes), 1)

    def test_speed_change_preserves_source_context_and_records_original_sample_position(self):
        self.capture()
        w = self.w
        with patch.object(MemorySource, "start"):
            w._play()
        w.timer.stop()
        source, analyzer = w.play_source, w.analyzer
        source.pos = 7890
        source.ring.write(np.zeros(480, np.float32))
        with patch.object(source, "start") as start:
            w.speed.setValue(50)
            start.assert_called_once()
        self.assertIs(w.play_source, source)
        self.assertIs(w.analyzer, analyzer)
        self.assertEqual(source.ring.total, 480)
        self.assertEqual(source.speed, .5)
        changes = w._review_metadata()['last_playback']['playback_changes']
        self.assertEqual(changes[-1]['at_sample'], 7890)
        self.assertEqual(changes[-1]['speed'], .5)

    def test_shortcuts_allow_spaces_letters_and_numbers_in_recording_notes(self):
        w = self.w
        w.show()
        w.activateWindow()
        self.app.processEvents()
        w.test_notes.setFocus()
        self.app.processEvents()
        text = "soft G plucks r p v l j k 123"
        QTest.keyClicks(w.test_notes, text)
        self.assertEqual(w.test_notes.text(), text)
        self.assertFalse(w.capturing)
        w.fretboard.setFocus()
        self.app.processEvents()
        QTest.keyClick(w.fretboard, Qt.Key_R)
        self.assertTrue(w.capturing)
        QTest.keyClick(w.fretboard, Qt.Key_Space)
        self.assertFalse(w.capturing)

    def test_empty_space_does_not_start_microphone_and_detection_navigation_moves_cursor(self):
        w = self.w
        w._space_action()
        self.assertIsNone(self.input._stream)
        self.capture()
        w.analyzer.tab.add(.2, {0: 3}, {})
        w.analyzer.tab.add(.7, {3: 0}, {})
        w._jump_detection(1)
        self.assertAlmostEqual(w.listen_cursor.value(), .2)
        w._jump_detection(1)
        self.assertAlmostEqual(w.listen_cursor.value(), .7)
        w._jump_detection(-1)
        self.assertAlmostEqual(w.listen_cursor.value(), .2)
