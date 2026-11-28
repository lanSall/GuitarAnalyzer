"""Resource ownership must survive cancellation, device errors and repeated closes."""
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from pathlib import Path
import tempfile
import threading
import time
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf
from PySide6.QtWidgets import QApplication

from tests.qt_support import QtTestCase
from guitar_hmi.annotation_editor import AnnotationEditor
from guitar_hmi.analysis import DspAnalyzer
from guitar_hmi.exercise_recorder import ExerciseCapture
from guitar_hmi.resources import close_audio_stream
from guitar_hmi.sources import AudioSource, LiveSource
from guitar_hmi.ui import MainWindow


class ResourceTests(QtTestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_stream_close_runs_after_stop_or_abort_failure(self):
        for abort in (False, True):
            stream = Mock()
            operation = stream.abort if abort else stream.stop
            operation.side_effect = RuntimeError('device disconnected')
            close_audio_stream(stream, abort=abort)
            operation.assert_called_once()
            stream.close.assert_called_once()

    def test_live_source_releases_failed_stream_once(self):
        source = LiveSource(48000)
        stream = source._stream = Mock()
        stream.stop.side_effect = RuntimeError('device disconnected')
        source.stop()
        source.stop()
        self.assertIsNone(source._stream)
        stream.close.assert_called_once()

    def test_exercise_capture_closes_its_file_even_when_final_drain_fails(self):
        capture = object.__new__(ExerciseCapture)
        output = capture.file = Mock()
        capture.drain = Mock(side_effect=OSError('write failed'))
        with self.assertRaisesRegex(OSError, 'write failed'):
            capture.close()
        capture.close()
        self.assertIsNone(capture.file)
        output.close.assert_called_once()

    def test_monitor_shutdown_joins_engraving_and_is_idempotent(self):
        source = AudioSource(48000)
        source.stop = Mock()
        window = MainWindow(source, DspAnalyzer(48000), sheet=False)
        pool, job = Mock(), Mock()
        window.sheet_pool, window.sheet_job = pool, job
        window.timer.start(1000)
        window.shutdown()
        window.shutdown()
        self.assertFalse(window.timer.isActive())
        source.stop.assert_called_once()
        job.cancel.assert_called_once()
        pool.shutdown.assert_called_once_with(wait=True, cancel_futures=True)
        self.assertIsNone(window.sheet_pool)
        self.assertIsNone(window.timeline.plotItem)
        window.close()

    def test_parent_shutdown_leaves_modal_labeler_graphs_for_their_own_shutdown(self):
        window = MainWindow(AudioSource(48000), DspAnalyzer(48000), sheet=False)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'audio.wav'
            sf.write(path, np.zeros(48000, np.float32), 48000, subtype='FLOAT')
            editor = AnnotationEditor(path, parent=window, auto_suggest=False)
            window.shutdown()
            self.assertIsNotNone(editor.overview.plotItem)
            editor.shutdown()
            self.assertIsNone(editor.overview.plotItem)
            editor.close()
        window.close()

    def test_shutdown_cancels_and_joins_a_running_suggestion_job(self):
        entered = threading.Event()
        def waiting(audio, sr, progress, cancelled, profile):
            entered.set()
            while not cancelled():
                time.sleep(.002)
            return None

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'audio.wav'
            sf.write(path, np.zeros(48000, np.float32), 48000, subtype='FLOAT')
            window = AnnotationEditor(path, auto_suggest=False)
            with patch('guitar_hmi.annotation_editor.suggest_plucks', side_effect=waiting):
                window._suggest()
                worker = window._suggest_worker
                self.assertTrue(entered.wait(2))
                window.shutdown()
                self.assertFalse(worker.isRunning())
                self.assertIsNone(window._suggest_worker)
                self.app.processEvents()
            self.assertFalse(window._preview_timer.isActive())
            self.assertIsNone(window.overview.plotItem)
            window.close()
