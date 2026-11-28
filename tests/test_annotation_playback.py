"""Playback clock synchronization, range boundaries and label preservation."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import tempfile
import unittest
from tests.qt_support import QtTestCase
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import sounddevice as sd
import soundfile as sf
from PySide6.QtWidgets import QApplication

from guitar_hmi.audio_preview import AudioPreview
from guitar_hmi.annotation_editor import AnnotationEditor


class FakeStream:
    def __init__(self, **options):
        self.options = options
        self.time = 10.
        self.aborted = self.closed = self.started = False

    def start(self):
        self.started = True

    def abort(self):
        self.aborted = True

    def close(self):
        self.closed = True

    def pump(self, frames, dac_time):
        output = np.empty((frames, 1), dtype=np.float32)
        try:
            self.options["callback"](output, frames,
                SimpleNamespace(outputBufferDacTime=dac_time), None)
        except sd.CallbackStop:
            pass
        return output[:, 0]


class AudioClockTests(QtTestCase):
    def test_slow_playback_uses_the_original_device_rate_and_maps_to_source_samples(self):
        for speed in (.25,.5,.75,1.,1.25,2.):
            with self.subTest(speed=speed), patch("guitar_hmi.audio_preview.sd.OutputStream",side_effect=FakeStream):
                audio = np.arange(1000,dtype=np.float32)/1000
                original = audio.copy()
                preview = AudioPreview(audio,1000,speed=speed)
                preview.start();stream=preview.stream
                self.assertEqual(stream.options["samplerate"],1000)
                data=stream.pump(400,10.2)
                np.testing.assert_allclose(data,(np.arange(400)*speed)/1000,atol=1e-7)
                stream.time=10.4
                self.assertEqual(preview.position_samples(),round(200*speed))
                np.testing.assert_array_equal(audio,original)
                preview.close()

    def test_slow_clip_end_and_invalid_speed(self):
        with patch("guitar_hmi.audio_preview.sd.OutputStream",side_effect=FakeStream):
            preview=AudioPreview(np.array([.1,.2,.3],np.float32),1000,speed=.5)
            preview.start();stream=preview.stream
            np.testing.assert_allclose(stream.pump(8,10.2),[.1,.15,.2,.25,.3,.3,0,0],atol=1e-7)
            stream.time=11.
            self.assertEqual(preview.position_samples(),3)
            stream.options['finished_callback']()
            self.assertEqual(preview.position_samples(),3)
            preview.close()
        for speed in (0.,.1,2.1,float('nan')):
            with self.subTest(speed=speed),self.assertRaises(ValueError):
                AudioPreview(np.zeros(3,np.float32),1000,speed=speed)

    def test_output_clock_includes_startup_latency_and_queued_buffers(self):
        audio = np.arange(250, dtype=np.float32)/250
        with patch("guitar_hmi.audio_preview.sd.OutputStream", side_effect=FakeStream):
            preview = AudioPreview(audio, 1000)
            preview.start()
        stream = preview.stream
        self.assertEqual(preview.position_samples(), 0)
        first = stream.pump(100, 10.2)
        second = stream.pump(100, 10.3)
        np.testing.assert_array_equal(np.r_[first, second], audio[:200])
        for clock, expected in [(10.05, 0), (10.2, 0), (10.25, 50), (10.35, 150)]:
            stream.time = clock
            self.assertEqual(preview.position_samples(), expected)
        last = stream.pump(100, 10.4)
        np.testing.assert_array_equal(last[:50], audio[200:])
        np.testing.assert_array_equal(last[50:], 0)
        stream.time = 11.
        self.assertEqual(preview.position_samples(), 250)
        self.assertFalse(preview.finished)  # Queued samples alone do not end playback.
        stream.options["finished_callback"]()
        self.assertTrue(preview.finished)
        preview.close()
        self.assertTrue(stream.aborted and stream.closed)

    def test_output_gap_freezes_at_last_audible_sample_without_jumping_ahead(self):
        with patch("guitar_hmi.audio_preview.sd.OutputStream", side_effect=FakeStream):
            preview = AudioPreview(np.zeros(1000, np.float32), 1000)
            preview.start()
        stream = preview.stream
        stream.pump(100, 10.2)
        stream.pump(100, 10.5)  # Simulate a device gap before the second buffer.
        for clock, expected in [(10.25, 50), (10.35, 100), (10.45, 100), (10.55, 150)]:
            stream.time = clock
            self.assertEqual(preview.position_samples(), expected)
        preview.close()


class PlaybackBarTests(QtTestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name)/"audio.wav"
        sf.write(self.path, np.arange(48000, dtype=np.float32)/48000, 48000, subtype="FLOAT")
        self.w = AnnotationEditor(self.path, auto_suggest=False)
        self.w.string.setCurrentIndex(self.w.string.findData(6))
        self.w.time.setValue(.4)
        self.w._add()
        self.w.verified.setChecked(True)
        self.assertTrue(self.w._save())
        self.original = {p:p.read_bytes() for p in (self.path,self.path.with_name("annotations.json"))}
        self.backend = patch("guitar_hmi.audio_preview.sd.OutputStream", side_effect=FakeStream)
        self.backend.start()

    def tearDown(self):
        self.w.dirty = False
        self.w.close()
        self.backend.stop()
        self.temp.cleanup()

    def test_bar_tracks_output_but_never_moves_the_attack_or_changes_labels(self):
        w = self.w
        w._listen()
        stream = w._preview.stream
        stream.pump(4800, 10.2)
        stream.pump(4800, 10.3)
        stream.time = 10.35
        w._update_preview()
        self.assertTrue(w._preview_timer.isActive())
        self.assertEqual(w.listen_btn.text(), "Stop listening")
        for line in w.playheads:
            self.assertAlmostEqual(line.value(), .4)  # .25 range start + .15 heard.
            self.assertTrue(line.isVisible())
        self.assertAlmostEqual(w.time.value(), .4)
        stream.time = 10.37
        w._update_preview()
        self.assertAlmostEqual(w.playheads[1].value(), .42)
        self.assertAlmostEqual(w.cursors[1].value(), .4)
        self.assertEqual(w.events[0]["sample"], 19200)
        self.assertFalse(w.dirty)
        self.assertTrue(w.verified.isChecked())
        self.assertTrue(all(p.read_bytes()==before for p,before in self.original.items()))

    def test_half_speed_bar_and_range_duration_remain_in_recording_time(self):
        w=self.w
        w.listen_speed.setCurrentIndex(w.listen_speed.findData(.5))
        self.assertIn('1.200 s playback',w.listen_range.text())
        w._listen();stream=w._preview.stream
        stream.pump(24000,10.2)
        stream.time=10.6
        w._update_preview()
        self.assertAlmostEqual(w.playheads[1].value(),.45)  # .25 start + .4*.5 heard.
        self.assertAlmostEqual(w.time.value(),.4)
        self.assertFalse(w.dirty)
        self.assertTrue(w.verified.isChecked())
        self.assertTrue(all(p.read_bytes()==before for p,before in self.original.items()))

    def test_speed_change_stops_playback_without_changing_labels(self):
        w=self.w;w._listen();stream=w._preview.stream
        w.listen_speed.setCurrentIndex(w.listen_speed.findData(.25))
        self.assertTrue(stream.closed)
        self.assertFalse(w._previewing)
        self.assertFalse(w._preview_timer.isActive())
        self.assertFalse(w.dirty)
        self.assertTrue(all(p.read_bytes()==before for p,before in self.original.items()))
        self.assertIn('2.400 s playback',w.listen_range.text())

    def test_finish_stops_timer_at_range_end_and_listen_can_restart(self):
        w = self.w
        w.time.setValue(.95)
        w.listen_after.setValue(2)
        w._listen()
        stream = w._preview.stream
        stream.pump(9600, 10.2)
        stream.options["finished_callback"]()
        w._update_preview()
        self.assertAlmostEqual(w.playheads[1].value(), 1.)
        self.assertFalse(w._preview_timer.isActive())
        self.assertFalse(w._previewing)
        self.assertTrue(stream.closed)
        self.assertEqual(w.listen_btn.text(), "Listen around cursor")
        w._listen()
        self.assertAlmostEqual(w.playheads[1].value(), .8)
        w._listen()  # Stop listening
        self.assertFalse(w._previewing)
        self.assertFalse(w.playheads[1].isVisible())

    def test_moving_cursor_or_changing_range_stops_old_audio_and_hides_bar(self):
        for action in (lambda:self.w.time.setValue(.5), lambda:self.w.listen_before.setValue(.3)):
            self.w._listen()
            stream = self.w._preview.stream
            action()
            self.assertTrue(stream.closed)
            self.assertFalse(self.w._preview_timer.isActive())
            self.assertFalse(self.w.playheads[1].isVisible())

    def test_close_and_output_errors_leave_no_timer_or_open_stream(self):
        w = self.w
        w._listen()
        stream = w._preview.stream
        w.reject()
        self.assertTrue(stream.closed)
        self.assertFalse(w._preview_timer.isActive())
        self.assertFalse(w._previewing)
        # Closing releases the graph resources. Exercise output failure in a
        # fresh dialog, as the user does when reopening the labeler.
        self.w = w = AnnotationEditor(self.path, auto_suggest=False)
        with patch("guitar_hmi.audio_preview.sd.OutputStream", side_effect=sd.PortAudioError("output unavailable")), \
             patch("guitar_hmi.annotation_editor.QMessageBox.warning") as warning:
            w._listen()
        warning.assert_called_once()
        self.assertIsNone(w._preview)
        self.assertFalse(w._preview_timer.isActive())
        self.assertEqual(w.listen_btn.text(), "Listen around cursor")


if __name__ == "__main__":
    unittest.main()
