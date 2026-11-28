"""Quiet guitar tuning, input-health diagnostics and restart recovery."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import unittest
from tests.qt_support import QtTestCase
import types
from unittest.mock import patch

import numpy as np
from PySide6.QtWidgets import QApplication

from guitar_hmi.guitar import OPEN_MIDI, midi_to_hz
from guitar_hmi.sources import AudioSource, LiveSource
from guitar_hmi.tuner import TunerWindow, _from_hz, _yin_hz


def tone(hz, db=-55, cents=0):
    t = np.arange(12000)/48000
    return (10**(db/20)*np.sin(2*np.pi*hz*2**(cents/1200)*t)).astype(np.float32)


class PitchTests(QtTestCase):
    def test_open_strings_are_accurate_independent_of_signal_level(self):
        for midi in OPEN_MIDI:
            hz = float(midi_to_hz(midi))
            for db in [-35, -55, -65, -75]:
                with self.subTest(midi=midi, db=db):
                    found = _yin_hz(tone(hz, db), 48000)
                    self.assertIsNotNone(found)
                    self.assertLess(abs(1200*np.log2(found/hz)), .1)

    def test_cents_direction_silence_dc_and_noise(self):
        for cents in [-20, 20]:
            found = _yin_hz(tone(110, -65, cents), 48000)
            self.assertAlmostEqual(_from_hz(found).cents, cents, delta=.1)
        for audio in [np.zeros(12000), np.ones(12000)*.1,
                      np.random.default_rng(1).normal(0, .001, 12000),
                      np.full(12000, np.nan)]:
            self.assertIsNone(_yin_hz(audio, 48000))


class FakeInput(AudioSource):
    channel = 1
    label = "Live: USB Audio CODEC, ch 1, 10.0 ms"

    def __init__(self):
        super().__init__(48000)
        self.started = False

    def start(self, **kwargs):
        self.started = True

    def stop(self):
        self.started = False


class TunerInputTests(QtTestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.source = FakeInput()
        self.w = TunerWindow(self.source)

    def tearDown(self):
        self.w.close()

    def test_quiet_input_is_visible_and_minimum_signal_allows_tuning_it(self):
        self.source.ring.write(tone(82.406889, -65))
        self.w._tick()
        self.assertGreater(self.w.meter.value(), 15)
        self.assertIn("quiet", self.w.input_status.text())
        self.assertIsNone(self.w.needle.reading)
        self.w.minimum_signal.setValue(-75)
        self.source.ring.write(tone(82.406889, -65))
        self.w._tick()
        self.assertEqual(self.w.needle.reading.name, "E2")

    def test_no_callbacks_are_different_from_live_silent_audio(self):
        with patch("guitar_hmi.tuner.time.monotonic", return_value=10):
            self.w.start()
        with patch("guitar_hmi.tuner.time.monotonic", return_value=11.1):
            self.w._tick()
        self.assertIn("No audio is arriving", self.w.input_status.text())
        self.source.ring.write(np.zeros(12000, np.float32))
        self.w._tick()
        self.assertIn("Audio is arriving", self.w.input_status.text())

    def test_stalled_stream_drops_stale_reading_and_restart_clears_history(self):
        with patch("guitar_hmi.tuner.time.monotonic", return_value=20):
            self.source.ring.write(tone(110))
            self.w._tick()
            self.assertIsNotNone(self.w.needle.reading)
        with patch("guitar_hmi.tuner.time.monotonic", return_value=21.1):
            self.w._tick()
        self.assertIsNone(self.w.needle.reading)
        self.w.start()
        self.assertEqual(self.source.ring.total, 0)
        self.assertEqual(len(self.w._hz), 0)
        self.assertIn("channel 2", self.w.source_label.text())

    def test_input_open_failure_keeps_a_retryable_window(self):
        with patch.object(self.source, "start", side_effect=RuntimeError("Device busy")):
            self.w.start()
        self.assertEqual(self.w._input_error, "Device busy")
        self.assertFalse(self.w.timer.isActive())
        self.assertIn("Could not open", self.w.input_status.text())
        self.w.start()
        self.assertTrue(self.source.started)
        self.assertTrue(self.w.timer.isActive())

    def test_smoothing_does_not_reprocess_a_frozen_buffer(self):
        self.source.ring.write(tone(110))
        self.w._tick()
        count = len(self.w._hz)
        self.w._tick()
        self.assertEqual(len(self.w._hz), count)


class InputRecoveryTests(QtTestCase):
    def _fake_sd(self, responsive):
        devices = [dict(index=0, name="Microphone (USB Audio CODEC)", max_input_channels=2, hostapi=0),
                   dict(index=1, name="Input (USB Audio CODEC)", max_input_channels=2, hostapi=1),
                   dict(index=2, name="Microphone Array (Laptop)", max_input_channels=2, hostapi=1)]
        streams = []
        class Stream:
            def __init__(self, **kwargs):
                self.kwargs = kwargs
                self.device = kwargs["device"]
                self.latency = .01
                self.active = True
                self.closed = False
                streams.append(self)
            def start(self):
                if self.device in responsive:
                    self.kwargs["callback"](np.zeros((128, 2), np.float32), 128, None, None)
            def stop(self):
                self.active = False
            def close(self):
                self.closed = True
        sd = types.SimpleNamespace(query_devices=lambda i=None: devices if i is None else devices[i],
            query_hostapis=lambda i: dict(name=["Windows WDM-KS", "Windows WASAPI"][i]), InputStream=Stream)
        return sd, streams

    def test_active_but_silent_driver_falls_back_within_um2_only(self):
        sd, streams = self._fake_sd({1})
        source = LiveSource(48000, 0, 1)
        # Keep this unit test quick while preserving the event's real callback state.
        import threading
        original_wait = threading.Event.wait
        with patch.dict("sys.modules", sounddevice=sd), \
             patch("guitar_hmi.sources.threading.Event.wait", lambda event, timeout=None: original_wait(event, 0)):
            source.start(require_data=True)
        self.assertEqual(source._stream.device, 1)
        self.assertEqual(source.ring.total, 128)  # Actual silent samples count as a working input.
        self.assertTrue(all(s.closed for s in streams[:-1]))
        self.assertTrue(all(s.device != 2 for s in streams))
        source.stop()

    def test_all_failed_um2_inputs_do_not_silently_select_laptop_mic(self):
        sd, streams = self._fake_sd({2})
        source = LiveSource(48000, 0, 1)
        import threading
        original_wait = threading.Event.wait
        with patch.dict("sys.modules", sounddevice=sd), \
             patch("guitar_hmi.sources.threading.Event.wait", lambda event, timeout=None: original_wait(event, 0)):
            with self.assertRaisesRegex(RuntimeError, "sent no audio samples"):
                source.start(require_data=True)
        self.assertIsNone(source._stream)
        self.assertTrue(all(s.closed and s.device != 2 for s in streams))


if __name__ == "__main__":
    unittest.main()
