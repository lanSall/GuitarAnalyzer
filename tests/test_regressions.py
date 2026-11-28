r"""Run with .venv\Scripts\python.exe -m unittest discover -s tests -v."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import tempfile
import threading
import unittest
from tests.qt_support import QtTestCase
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch
from PySide6.QtWidgets import QApplication

ROOT = Path(__file__).resolve().parents[1]

from Training import Training as training
from Training.data import STORE_SAMPLES, development_rows
from Training.eval_exercises import check_training_overlap
from Training.features import harmonic_stats, log_filterbank
from guitar_hmi.analysis import DspAnalyzer
from guitar_hmi.review import ReviewWindow
from guitar_hmi.sources import AudioSource
from guitar_hmi.ui import MainWindow
import launcher


class FakeLive(AudioSource):
    def __init__(self):
        super().__init__(48000)
        self._stream = None
        self.on_block = None

    def start(self):
        self._stream = True

    def stop(self):
        self._stream = None


class ReviewTests(QtTestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.live = FakeLive()
        self.window = ReviewWindow(self.live, lambda: DspAnalyzer(48000))
        self.live.start()

    def tearDown(self):
        with patch.object(self.window, "_confirm_discard", return_value=True):
            self.window.close()

    def test_record_after_finished_playback(self):
        w = self.window
        w.tape_chunks = [np.zeros(480, np.float32)]
        w.tape_samples = 480
        w.speakers.setChecked(False)
        w._play()
        w.timer.stop()
        w.play_source.stop()
        w.play_source.finished = True
        with patch.object(MainWindow, "_tick", lambda self: None):
            w._tick()
        self.assertIsNone(w.play_source)
        w._record()
        self.assertIs(w.source, self.live)
        self.assertTrue(self.live._stream)
        self.live.on_block(np.ones(20, np.float32))
        self.assertEqual(w.tape_samples, 500)

    def test_clear_resets_analysis_and_ring(self):
        w = self.window
        self.live.ring.write(np.ones(100, np.float32))
        w.analyzer.tab.add(0, {0: 0}, {0: 1})
        w._clear()
        self.assertEqual(w.analyzer.tab.notes, [])
        self.assertEqual(self.live.ring.total, 0)
        self.assertEqual(w.tape_samples, 0)

    def test_capture_limit_never_touches_widgets_from_callback(self):
        w = self.window
        w.capturing = True
        errors = []
        def capture():
            try:
                w._on_block(np.ones(80, np.float32))
            except Exception as exc:
                errors.append(exc)
        with patch("guitar_hmi.review.MAX_TAPE_S", 0.001):
            with patch.object(w, "_refresh_buttons", side_effect=AssertionError("audio thread UI")):
                worker = threading.Thread(target=capture)
                worker.start()
                worker.join()
            self.assertEqual(errors, [])
            self.assertEqual(w.tape_samples, 48)
            self.assertFalse(w.capturing)
            with patch.object(MainWindow, "_tick", lambda self: None):
                w._tick()
            self.assertIn("Tape full", w.status.text())
            self.assertFalse(w.rec_btn.isEnabled())

    def test_chord_recorder_opens_integrated_gui(self):
        fake = Namespace(_input_args=lambda: ["--source", "live", "--channel", "1"],
                         _run=lambda *args: None)
        with patch.object(fake, "_run") as run:
            launcher.Launcher.record_chords(fake)
        args = run.call_args.args
        self.assertEqual(args[1], "run_recorder.py")
        self.assertEqual(args[2][-2:], ["--regimen", "chords"])


class TrainingTests(QtTestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_default_holdout_and_overlap_guard(self):
        rows = [{"group": "piezo", "exercise": "open", "take": "3"},
                {"group": "piezo", "exercise": "open", "take": "1"},
                {"group": "hf_deb"}, {"group": "piezo"}]
        self.assertEqual(development_rows(rows, [3]), [rows[1], rows[3]])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            torch.save({"training_manifest": [{"session": "ring_session", "exercise": "open", "take": "3"}]}, path)
            with self.assertRaisesRegex(ValueError, "used in training"):
                check_training_overlap(path, ["session/open_t3"])
            check_training_overlap(path, ["session/open_t2"])
            check_training_overlap(path, ["session/open_t3"], allow_overlap=True)

    def test_single_clip_harmonics_are_finite(self):
        stats = harmonic_stats(torch.randn(1, STORE_SAMPLES), torch.tensor([45]))
        self.assertTrue(all(torch.isfinite(s).all() for s in stats))

    def test_partial_batch_and_exact_checkpoint_resume(self):
        args = Namespace(epochs=2, batch_size=2, lr=.001, augment=True, harmonics=False)
        clips = torch.randn(3, STORE_SAMPLES)
        bank = log_filterbank()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = []
            for i in range(3):
                path = root / f"{i}.wav"
                sf.write(path, clips[i].numpy(), 48000)
                rows.append(dict(path=path, idx=i, string=6, fret=i, onset_s="0.1", session="test"))
            full = root / "full.pt"
            expected, _, _ = training.train_fold(rows, clips, bank, args, 0, checkpoint=full)
            saved = torch.load(full, weights_only=True)
            self.assertEqual(saved["scheduler_state"]["last_epoch"], 4)
            checkpoint = root / "resume.pt"
            real_save = training.atomic_save
            def interrupt(payload, path):
                real_save(payload, path)
                raise KeyboardInterrupt
            with patch.object(training, "atomic_save", side_effect=interrupt):
                with self.assertRaises(KeyboardInterrupt):
                    training.train_fold(rows, clips, bank, args, 0, checkpoint=checkpoint)
            actual, _, _ = training.train_fold(rows, clips, bank, args, 0,
                                               checkpoint=checkpoint, resume=checkpoint)
            for key, tensor in expected.state_dict().items():
                self.assertTrue(torch.equal(tensor, actual.state_dict()[key]), key)
            tiny_args = Namespace(epochs=1, batch_size=32, lr=.001, augment=False, harmonics=True)
            tiny_path = root / "tiny.pt"
            tiny, _, _ = training.train_fold(rows[:1], clips, bank, tiny_args, 0, checkpoint=tiny_path)
            self.assertEqual(torch.load(tiny_path, weights_only=True)["scheduler_state"]["last_epoch"], 1)
            self.assertTrue(all(torch.isfinite(p).all() for p in tiny.parameters()))
            rows[0]["fret"] = 5
            with self.assertRaisesRegex(ValueError, "same training clips"):
                training.train_fold(rows, clips, bank, args, 0, resume=checkpoint)


if __name__ == "__main__":
    unittest.main()
