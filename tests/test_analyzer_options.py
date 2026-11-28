"""Launcher persistence/routing and delayed CNN inference regression checks."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import tempfile
import unittest
from tests.qt_support import QtTestCase
from pathlib import Path
from unittest.mock import Mock, patch
from types import SimpleNamespace
import sys

import numpy as np
import torch
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

import launcher
from guitar_hmi.analyzer_options import ANALYZERS, DEFAULT_ANALYZER, RETIRED_ANALYZERS, ROOT, make_analyzer
from guitar_hmi.analysis import DspAnalyzer
from guitar_hmi.sources import RingBuffer
from experiments.cnn_analyzer import CnnAnalyzer


class AnalyzerOptionTests(QtTestCase):
    def test_new_launcher_defaults_to_main_and_preserves_explicit_benchmark(self):
        with tempfile.TemporaryDirectory() as directory:
            settings = QSettings(str(Path(directory) / "main.ini"), QSettings.IniFormat)
            with patch.object(launcher, "QSettings", return_value=settings), patch.object(launcher.Launcher, "refresh_devices"):
                w = launcher.Launcher()
                self.assertEqual(w.model_choice.currentData(), "cnn_plucks_v6")
                self.assertEqual(w._model_args(), ["--analyzer", "cnn_plucks_v6", "--mode", "picking"])
                self.assertEqual(DEFAULT_ANALYZER,"cnn_plucks_v6")
                self.assertIn('Main:',w.model_choice.currentText())
                self.assertNotIn("Experimental", w.model_choice.currentText())
                w.model_choice.setCurrentIndex(w.model_choice.findData("trained"))
                w._model_args()
                w.close()
                w = launcher.Launcher()
                self.assertEqual(w.model_choice.currentData(), "trained")
                self.assertIn("Benchmark", w.model_choice.currentText())
                w.close()

    def test_saved_v4_benchmark_selection_is_preserved_after_promotion(self):
        with tempfile.TemporaryDirectory() as directory:
            settings=QSettings(str(Path(directory)/'v4.ini'),QSettings.IniFormat)
            settings.setValue('analyzer','cnn_plucks_v4')
            with patch.object(launcher,'QSettings',return_value=settings),patch.object(launcher.Launcher,'refresh_devices'):
                w=launcher.Launcher()
                self.assertEqual(w.model_choice.currentData(),'cnn_plucks_v4')
                self.assertIn('Benchmark:',w.model_choice.currentText())
                self.assertEqual(w._model_args(),['--analyzer','cnn_plucks_v4','--mode','picking'])
                w.close()

    def test_experimental_choices_can_be_hidden_without_losing_saved_profiles(self):
        from guitar_hmi.analyzer_options import ADVANCED_ANALYZERS
        with tempfile.TemporaryDirectory() as directory:
            settings = QSettings(str(Path(directory)/'advanced.ini'), QSettings.IniFormat)
            with patch.object(launcher, 'QSettings', return_value=settings), \
                 patch.object(launcher.Launcher, 'refresh_devices'):
                w = launcher.Launcher()
                visible = {w.model_choice.itemData(i) for i in range(w.model_choice.count())
                           if not w.model_choice.view().isRowHidden(i)}
                self.assertEqual(visible, {'dsp', 'trained', 'cnn_plucks_v4', 'cnn_plucks_v6'})
                from PySide6.QtCore import Qt
                from PySide6.QtTest import QTest
                w.model_choice.setCurrentIndex(0)
                for _ in range(len(ANALYZERS)):
                    QTest.keyClick(w.model_choice, Qt.Key_Down)
                    self.assertIn(w.model_choice.currentData(), visible)
                w.advanced_models.setChecked(True)
                self.assertFalse(any(w.model_choice.view().isRowHidden(i)
                                     for i in range(w.model_choice.count())))
                w.model_choice.setCurrentIndex(w.model_choice.findData('cnn_plucks_v2'))
                w.close()
                restored = launcher.Launcher()
                self.assertEqual(restored.model_choice.currentData(), 'cnn_plucks_v2')
                self.assertTrue(restored.advanced_models.isChecked())
                restored.advanced_models.setChecked(False)
                self.assertEqual(restored.model_choice.currentData(), DEFAULT_ANALYZER)
                self.assertTrue(all(restored.model_choice.view().isRowHidden(i)
                                    for i in range(restored.model_choice.count())
                                    if restored.model_choice.itemData(i) in ADVANCED_ANALYZERS))
                restored.close()
                # A saved experimental selection wins over a stale hidden preference.
                settings.setValue('analyzer', 'cnn_plucks_v3')
                reopened = launcher.Launcher()
                self.assertEqual(reopened.model_choice.currentData(), 'cnn_plucks_v3')
                self.assertTrue(reopened.advanced_models.isChecked())
                reopened.close()

    def test_monitor_and_review_cli_default_to_v6_and_preserve_explicit_legacy_choices(self):
        import run_hmi,run_review
        for module in (run_hmi,run_review):
            for extra,expected in (([],DEFAULT_ANALYZER),(['--analyzer','cnn_plucks_v4'],'cnn_plucks_v4'),
                                   (['--model'],'trained')):
                with self.subTest(command=module.__name__,extra=extra):
                    window=Mock()
                    analyzer=SimpleNamespace(picking_only=True,mode='picking')
                    source=Mock(sr=48000)
                    base=['--source','live'] if module is run_hmi else []
                    def review_factory(live,build):
                        build()
                        return window
                    with patch.object(sys,'argv',[module.__name__,*base,*extra]), \
                         patch('guitar_hmi.analyzer_options.make_analyzer',return_value=analyzer) as factory, \
                         patch('guitar_hmi.analyzer_options.describe_analyzer',return_value={}), \
                         patch('guitar_hmi.sources.LiveSource',return_value=source), \
                         patch('guitar_hmi.ui.MainWindow',return_value=window), \
                         patch('guitar_hmi.review.ReviewWindow',side_effect=review_factory), \
                         patch('PySide6.QtWidgets.QApplication') as app, self.assertRaises(SystemExit) as stopped:
                        app.return_value.exec.return_value=0
                        module.main()
                    self.assertEqual(stopped.exception.code,0)
                    factory.assert_called_once_with(expected,48000,None,'auto')

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        torch.set_num_threads(1)

    def test_monitor_startup_failure_still_releases_window_resources(self):
        import run_hmi
        window = Mock()
        window.start.side_effect = RuntimeError('input unavailable')
        source = Mock(sr=48000)
        with patch.object(sys, 'argv', ['run_hmi', '--source', 'sim']), \
             patch('guitar_hmi.analyzer_options.make_analyzer', return_value=Mock()), \
             patch('guitar_hmi.sources.SimulatedSource', return_value=source), \
             patch('guitar_hmi.ui.MainWindow', return_value=window), \
             patch('PySide6.QtWidgets.QApplication'), \
             self.assertRaisesRegex(RuntimeError, 'input unavailable'):
            run_hmi.main()
        window.shutdown.assert_called_once()

    def test_migrate_checkbox_persist_selection_and_force_picking(self):
        with tempfile.TemporaryDirectory() as directory:
            settings = QSettings(str(Path(directory) / "settings.ini"), QSettings.IniFormat)
            settings.setValue("use_model", "true")
            with patch.object(launcher, "QSettings", return_value=settings), \
                 patch.object(launcher.Launcher, "refresh_devices"):
                w = launcher.Launcher()
                self.assertEqual(w.model_choice.currentData(), "trained")
                self.assertEqual(w.model_choice.count(), len(launcher.ANALYZERS))
                w.mode.setCurrentIndex(w.mode.findData("chords"))
                w.model_choice.setCurrentIndex(w.model_choice.findData("cnn_context"))
                self.assertFalse(w.mode.isEnabled())
                self.assertEqual(w.mode.currentData(), "picking")
                self.assertEqual(w._model_args(), ["--analyzer", "cnn_context", "--mode", "picking"])
                with patch.object(w, "_run") as run:
                    w.sim_monitor()
                    self.assertIn("cnn_context", run.call_args.args[2])
                w.close()
                restored = launcher.Launcher()
                self.assertEqual(restored.model_choice.currentData(), "cnn_context")
                restored.model_choice.setCurrentIndex(0)
                self.assertTrue(restored.mode.isEnabled())
                self.assertEqual(restored._model_args(), ["--analyzer", "dsp", "--mode", "chords"])
                restored.close()

    @unittest.skipUnless((ROOT / "models/experiments/context_notes.pt").exists()
                         and (ROOT / "models/string_model.pt").exists(), "requires local weights")
    def test_context_successor_retains_soft_repeat_and_ringing_gates(self):
        analyzer = make_analyzer("cnn_context", 48000)
        self.assertEqual(analyzer.onsets.delta, 1)
        self.assertEqual(analyzer.min_attack_db, -72)
        self.assertEqual(analyzer.min_rise_db, 6)
        self.assertFalse(analyzer.repeat_attacks)
        self.assertTrue(analyzer.local_repeat)
        self.assertTrue(analyzer.picking_only)

    def test_retired_preferences_migrate_and_keep_current_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            settings = QSettings(str(Path(directory) / "settings.ini"), QSettings.IniFormat)
            with patch.object(launcher, "QSettings", return_value=settings), \
                 patch.object(launcher.Launcher, "refresh_devices"):
                for old, successor in [*RETIRED_ANALYZERS.items(), ("cnn_plucks", "cnn_plucks"),
                                       ("cnn_plucks_v2", "cnn_plucks_v2"), ("cnn_plucks_v3", "cnn_plucks_v3"),
                                       ("cnn_plucks_v4", "cnn_plucks_v4")]:
                    with self.subTest(analyzer=old):
                        settings.setValue("analyzer", old)
                        settings.setValue("mode", "chords")
                        w = launcher.Launcher()
                        self.assertEqual(w.model_choice.currentData(), successor)
                        self.assertEqual(settings.value("analyzer"), successor)
                        self.assertEqual(w.mode.isEnabled(), successor == "trained")
                        mode = "chords" if successor == "trained" else "picking"
                        self.assertEqual(w._model_args(), ["--analyzer", successor, "--mode", mode])
                        w.close()

    def test_retired_options_are_unavailable_with_clear_errors(self):
        self.assertEqual(set(ANALYZERS), {"dsp", "trained", "cnn_context", "cnn_plucks", "cnn_plucks_v2", "cnn_plucks_v3", "cnn_plucks_v4", "cnn_plucks_v5", "cnn_plucks_v6"})

    @unittest.skipUnless((ROOT / "models/experiments/pluck_cnn_v1.pt").exists(), "requires local weights")
    def test_sensitive_variant_is_opt_in_and_records_same_weights_and_actual_threshold(self):
        from guitar_hmi.analyzer_options import describe_analyzer
        main = make_analyzer("cnn_plucks_v4",48000)
        candidate = make_analyzer("cnn_plucks_v5",48000)
        original = describe_analyzer(main,"cnn_plucks_v4")
        selected = describe_analyzer(candidate,"cnn_plucks_v5")
        self.assertEqual(main.onsets.threshold,.7)
        self.assertEqual(candidate.onsets.threshold,.6)
        self.assertEqual(selected['kind'],'cnn_plucks_v5')
        self.assertEqual(selected['configuration']['onset_confidence'],.6)
        self.assertEqual(original['model_files'],selected['model_files'])
        self.assertEqual(candidate.post,main.post)
        self.assertTrue(candidate.picking_only)

    @unittest.skipUnless((ROOT / "models/experiments/pluck_cnn_v1.pt").exists(), "requires local weights")
    def test_attack_refinement_is_separate_and_records_full_policy(self):
        from guitar_hmi.analyzer_options import describe_analyzer
        from experiments.attack_refinement.peaks import ConfidencePeakDetector
        main=make_analyzer('cnn_plucks_v4',48000)
        candidate=make_analyzer('cnn_plucks_v6',48000)
        self.assertIsInstance(candidate.onsets,ConfidencePeakDetector)
        self.assertNotIsInstance(main.onsets,ConfidencePeakDetector)
        metadata=describe_analyzer(candidate,'cnn_plucks_v6')
        self.assertNotIn('EXPERIMENT',candidate.name)
        self.assertIn('Main:',ANALYZERS['cnn_plucks_v6'])
        self.assertIn('Benchmark:',ANALYZERS['cnn_plucks_v4'])
        self.assertEqual(metadata['kind'],'cnn_plucks_v6')
        self.assertEqual(metadata['configuration']['onset_confidence'],.55)
        self.assertEqual(metadata['configuration']['pitch_input_frames'],8)
        self.assertEqual(metadata['configuration']['peak_competition_s'],.08)
        self.assertEqual(metadata['configuration']['weak_candidate_min_rise_db'],4.)
        self.assertTrue(metadata['configuration']['pitch_startup_full_window'])
        self.assertEqual(metadata['model_files'],describe_analyzer(main,'cnn_plucks_v4')['model_files'])
        self.assertEqual(candidate.post,12000)
        self.assertEqual(main.onsets.threshold,.7)

    def test_launcher_persists_v6_and_routes_review_to_picking(self):
        with tempfile.TemporaryDirectory() as directory:
            settings=QSettings(str(Path(directory)/'v6.ini'),QSettings.IniFormat)
            settings.setValue('analyzer','cnn_plucks_v6')
            settings.setValue('mode','chords')
            with patch.object(launcher,'QSettings',return_value=settings),patch.object(launcher.Launcher,'refresh_devices'):
                w=launcher.Launcher()
                self.assertEqual(w.model_choice.currentData(),'cnn_plucks_v6')
                self.assertFalse(w.mode.isEnabled())
                self.assertEqual(w._model_args(),['--analyzer','cnn_plucks_v6','--mode','picking'])
                w.close()
        for kind, successor in RETIRED_ANALYZERS.items():
            with self.subTest(analyzer=kind), self.assertRaisesRegex(ValueError, f"retired; select {successor}"):
                make_analyzer(kind, 48000)

    def test_baseline_and_missing_model_selection(self):
        self.assertIsInstance(make_analyzer("dsp", 48000), DspAnalyzer)
        with self.assertRaisesRegex(ValueError, "No model"):
            make_analyzer("cnn_context", 48000, ROOT / "models/missing-test-model.pt")

    @unittest.skipUnless((ROOT / "models/string_model.pt").exists(), "requires local trained weights")
    def test_cnn_waits_and_does_not_use_dsp_pitch(self):
        analyzer = CnnAnalyzer(48000)
        analyzer.onsets.scan = lambda ring: []
        ring = RingBuffer(48000)
        # A known G3 recording whose DSP pitch can be wrong is not required here;
        # assert that only the CNN decides at the scheduled time, using real weights.
        x = .1 * np.sin(2 * np.pi * 196 * np.arange(16800) / 48000).astype(np.float32)
        onset = 4800
        x[:onset] = 0
        analyzer._analyze_onset(ring, onset)
        with patch.object(analyzer, "_assign", side_effect=AssertionError("DSP pitch placement")), \
             patch.object(analyzer, "_picking_notes", side_effect=AssertionError("DSP pitch filter")):
            ring.write(x[:-1])
            analyzer.process(ring)
            self.assertEqual(analyzer.tab.notes, [])
            ring.write(x[-1:])
            frame = analyzer.process(ring)
        self.assertEqual(len(analyzer.tab.notes), 1)
        self.assertEqual(len(frame.events), 1)
        self.assertAlmostEqual(frame.events[0].detected_at - frame.events[0].time, .25)
        self.assertIn("CNN pitch", frame.events[0].label)

    @unittest.skipUnless((ROOT / "models/string_model.pt").exists(), "requires local trained weights")
    def test_cnn_rejects_an_unchanged_ringing_pitch(self):
        analyzer = CnnAnalyzer(48000)
        analyzer.onsets.scan = lambda ring: []
        ring = RingBuffer(48000)
        ring.write(np.ones(16800, np.float32) * .1)
        analyzer._analyze_onset(ring, 4800)
        with patch("experiments.cnn_analyzer._level_db", return_value=10):
            frame = analyzer.process(ring)
        self.assertEqual(frame.events, [])
        self.assertEqual(analyzer.tab.notes, [])


if __name__ == "__main__":
    unittest.main()
