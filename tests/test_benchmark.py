"""Benchmark comparisons use fixed truth, honest counts and selected models."""
import copy
import csv
import io
import json
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from tests.qt_support import QtTestCase
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from guitar_hmi.annotations import audio_identity, load_labels, save_labels
from guitar_hmi.benchmark import (BenchmarkCancelled, export_errors, prepare_recordings, run_benchmark,
    save_report, scan_recordings, summarize, synthetic_cases)
from guitar_hmi.benchmark_window import BenchmarkWindow, BenchmarkWorker
from guitar_hmi.trimming import save_trimmed_review
from experiments.evaluate_annotations import score_labels


def label(sample=1000,string=6,fret=0):
    return dict(sample=sample,string=string,fret=fret,uncertain=False)


def measured(labels, predictions, name='fixture',file=None):
    result=score_labels(labels,predictions)
    result.update(name=name,file=file,duration_s=1.,processing_s=.1,
        audio_decision_delay_ms_mean=250.,audio_decision_delay_ms_max=250.,audio_decision_delay_count=3,
        analyzer=dict(model_files=[]),records=result['records'])
    return result


class BenchmarkTests(QtTestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name).resolve()

    def tearDown(self):
        self.temp.cleanup()

    def take(self,name,*,subtype='FLOAT',verified=True,partition='development',events=None):
        folder=self.root/name;folder.mkdir()
        path=folder/'audio.wav'
        sf.write(path,np.zeros(4800,np.float32),48000,subtype=subtype)
        save_labels(path,events if events is not None else [label()],verified=verified,partition=partition)
        return path

    def test_scan_only_offers_valid_verified_partition_and_reports_skipped_invalid(self):
        good=self.take('good');self.take('draft',verified=False);self.take('held',partition='holdout')
        bad=self.root/'bad';bad.mkdir();(bad/'annotations.json').write_text('{')
        result=scan_recordings(self.root)
        self.assertEqual([x['path'] for x in result['takes']],[str(good)])
        self.assertEqual(len(result['skipped']),2)
        self.assertEqual(len(result['invalid']),1)
        held=scan_recordings(self.root,'holdout')
        self.assertEqual(held['takes'][0]['name'],'held')

    def test_decoded_duplicates_with_different_wav_bytes_count_once_without_edits(self):
        one=self.take('one');two=self.take('two',subtype='PCM_16')
        before={p:p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        self.assertNotEqual(audio_identity(one)['waveform_sha256'],audio_identity(two)['waveform_sha256'])
        cases,duplicates=prepare_recordings([one,two])
        self.assertEqual(len(cases),1)
        self.assertEqual(duplicates,[dict(path=str(two),kept=str(one))])
        self.assertEqual({p:p.read_bytes() for p in before},before)

    def test_conflicting_duplicate_labels_require_a_choice(self):
        one=self.take('one');two=self.take('two',events=[label(fret=1)])
        with self.assertRaisesRegex(ValueError,'conflicting labels'):
            prepare_recordings([one,two])

    def test_verified_original_and_trim_cannot_count_same_playing_twice(self):
        path=self.take('one')
        trimmed=save_trimmed_review(path,100,3000,[label()],expected_hash=audio_identity(path)['waveform_sha256'],
                                   directory=self.root/'trims')
        save_labels(trimmed,load_labels(trimmed)['events'],verified=True)
        with self.assertRaisesRegex(ValueError,'Overlapping'):
            prepare_recordings([path,trimmed])

    def test_draft_and_other_partition_cannot_enter_selected_corpus(self):
        draft=self.take('draft',verified=False);held=self.take('held',partition='holdout')
        for path in (draft,held):
            with self.subTest(path=path),self.assertRaises(ValueError):
                prepare_recordings([path])

    def test_synthetic_cases_reproduce_samples_truth_conditions_and_first_position(self):
        one=synthetic_cases(6,13,sr=8000);two=synthetic_cases(6,13,sr=8000)
        self.assertEqual(len(one),6)
        self.assertEqual([len(c['labels']['events']) for c in one],[6,6,6,6,6,0])
        for a,b in zip(one,two):
            self.assertEqual(a['pcm_sha256'],b['pcm_sha256'])
            self.assertEqual(a['labels'],b['labels'])
            np.testing.assert_array_equal(a['audio'],b['audio'])
            self.assertTrue(np.isfinite(a['audio']).all())
            for entry in a['labels']['events']:
                self.assertTrue(1<=entry['string']<=6 and 0<=entry['fret']<=5)
        self.assertLess(np.max(np.abs(one[1]['audio'])),np.max(np.abs(one[0]['audio']))*.2)
        self.assertEqual({e['string'] for e in one[0]['labels']['events']},set(range(1,7)))
        repeated=one[3]['labels']['events'][:4]
        self.assertEqual(len({(e['string'],e['fret']) for e in repeated}),1)
        changed=synthetic_cases(6,14,sr=8000)
        self.assertNotEqual(one[0]['pcm_sha256'],changed[0]['pcm_sha256'])

    def test_time_only_errors_and_extras_remain_separate_and_break_down_by_position(self):
        labels=dict(sample_rate=48000,events=[label(4800,3,0),label(24000),label(43200)])
        predictions=[dict(time_s=.11,positions=[dict(string=4,fret=5)]),
                     dict(time_s=.51,positions=[dict(string=6,fret=1)]),
                     dict(time_s=.7,positions=[dict(string=1,fret=0)])]
        summary=summarize([measured(labels,predictions)])
        c=summary['counts']
        self.assertEqual((c['position_correct'],c['missed'],c['extra'],c['matched_wrong_pitch'],
                          c['correct_pitch_wrong_position']),(0,1,1,1,1))
        self.assertEqual({e['result'] for e in summary['errors']},
            {'Missed pluck','Extra detection','Wrong pitch','Wrong string/fret'})
        self.assertEqual(sum(p['expected'] for p in summary['positions']),3)
        self.assertEqual(summary['rates']['position_recall'],0.)
        self.assertAlmostEqual(summary['mean_absolute_timing_error_ms'],10.)
        self.assertEqual(summary['audio_decision_delay_ms'],250.)

    def test_models_replay_identical_inputs_and_reports_include_hashes_without_writes(self):
        path=self.take('one');before={p:p.read_bytes() for p in path.parent.iterdir()}
        calls=[];updates=[]
        def fake(path,labels,profile,tolerance_s,*,on_tick):
            calls.append((str(path),copy.deepcopy(labels),profile,tolerance_s))
            on_tick(2400,4800)
            return measured(labels,[])
        with patch('guitar_hmi.benchmark.replay',side_effect=fake):
            report=run_benchmark(['dsp','cnn_plucks_v4'],paths=[path],progress=lambda p,t:updates.append(p))
        self.assertEqual(calls[0][0:2],calls[1][0:2])
        self.assertEqual([c[2] for c in calls],['dsp','cnn_plucks_v4'])
        self.assertEqual(updates[-1],100)
        self.assertIn('annotation_sha256',report['input_manifest'][0])
        self.assertIn('guitar_hmi/benchmark.py', {p.replace('\\','/') for p in report['code_files']})
        self.assertEqual({p:p.read_bytes() for p in path.parent.iterdir()},before)

    def test_synthetic_comparison_reuses_exact_same_arrays_and_labels_for_each_model(self):
        calls=[]
        def fake(audio,sr,labels,profile,*args,**kwargs):
            calls.append((profile,id(audio),copy.deepcopy(labels)))
            return measured(labels,[])
        with patch('guitar_hmi.benchmark.replay_audio',side_effect=fake):
            report=run_benchmark(['dsp','cnn_plucks_v4'],synthetic=True,events=6,seed=13)
        self.assertEqual([c[1:] for c in calls[:6]],[c[1:] for c in calls[6:]])
        self.assertEqual(report['source'],'synthetic')
        self.assertIsNone(report['partition'])
        self.assertEqual(report['seed'],13)

    def test_source_label_change_during_replay_rejects_misleading_report(self):
        path=self.take('one')
        def fake(path,labels,*args,**kwargs):
            save_labels(path,[label(fret=1)],verified=True)
            return measured(labels,[])
        with patch('guitar_hmi.benchmark.replay',side_effect=fake),self.assertRaisesRegex(ValueError,'changed during'):
            run_benchmark(['dsp'],paths=[path])

    def test_label_change_during_preparation_cannot_mismatch_manifest_and_loaded_truth(self):
        path=self.take('one');old=load_labels(path)
        def changing(*args,**kwargs):
            save_labels(path,[label(fret=1)],verified=True)
            return old
        with patch('guitar_hmi.benchmark.load_labels',side_effect=changing),self.assertRaisesRegex(ValueError,'Labels changed'):
            prepare_recordings([path])

    def test_weights_changed_while_loading_are_rejected_even_if_later_hash_is_stable(self):
        path=self.take('one');weights=self.root/'weights.pt';weights.write_text('old')
        def fake(path,labels,*args,**kwargs):
            weights.write_text('new')
            result=measured(labels,[])
            import hashlib
            result['analyzer']['model_files']=[dict(path=str(weights),sha256=hashlib.sha256(b'new').hexdigest())]
            return result
        with patch('guitar_hmi.benchmark.MODEL',weights),patch('guitar_hmi.benchmark.replay',side_effect=fake), \
             self.assertRaisesRegex(ValueError,'weights changed'):
            run_benchmark(['dsp'],paths=[path])

    def test_model_change_is_detected_and_cancel_stops_before_any_replay(self):
        path=self.take('one');weights=self.root/'weights';weights.write_text('new')
        result=measured(load_labels(path),[])
        result['analyzer']['model_files']=[dict(path=str(weights),sha256='old')]
        with patch('guitar_hmi.benchmark.replay',return_value=result),self.assertRaisesRegex(ValueError,'weights changed'):
            run_benchmark(['dsp'],paths=[path])
        with patch('guitar_hmi.benchmark.replay') as replay,self.assertRaises(BenchmarkCancelled):
            run_benchmark(['dsp'],paths=[path],cancelled=lambda:True)
        replay.assert_not_called()

    def test_cancel_during_streaming_stops_without_a_report(self):
        path=self.take('one');cancelled=[False]
        def fake(path,labels,*args,on_tick,**kwargs):
            cancelled[0]=True;on_tick(100,4800)
            return measured(labels,[])
        with patch('guitar_hmi.benchmark.replay',side_effect=fake),self.assertRaises(BenchmarkCancelled):
            run_benchmark(['dsp'],paths=[path],cancelled=lambda:cancelled[0])

    def test_report_and_csv_exports_never_overwrite_previous_results(self):
        result=summarize([measured(dict(sample_rate=48000,events=[label()]),[])])
        report=dict(profiles={'dsp':result})
        json_path=self.root/'report.json';csv_path=self.root/'errors.csv'
        save_report(report,json_path);export_errors(report,csv_path)
        self.assertEqual(json.loads(json_path.read_text())['profiles']['dsp']['counts']['missed'],1)
        with csv_path.open(encoding='utf-8-sig',newline='') as stream:
            rows=list(csv.DictReader(stream))
        self.assertEqual(rows[0]['result'],'Missed pluck')
        for path,writer in ((json_path,save_report),(csv_path,export_errors)):
            before=path.read_bytes()
            with self.assertRaises(FileExistsError):writer(report,path)
            self.assertEqual(path.read_bytes(),before)

    def test_headless_cli_refuses_existing_report_before_running(self):
        import run_benchmark as cli
        path=self.root/'existing.json';path.write_text('keep')
        with patch.object(sys,'argv',['run_benchmark','--headless','--report',str(path)]), \
             patch.object(cli,'run_benchmark') as run,patch('sys.stderr',new_callable=io.StringIO),self.assertRaises(SystemExit):
            cli.main()
        run.assert_not_called();self.assertEqual(path.read_text(),'keep')

    def test_headless_cli_selects_v6_without_an_explicit_profile(self):
        import run_benchmark as cli
        report=dict(profiles={'cnn_plucks_v6':dict(counts=dict(position_correct=0,expected=0,missed=0,extra=0,
            matched_wrong_pitch=0,correct_pitch_wrong_position=0))})
        with patch.object(sys,'argv',['run_benchmark','--headless','--source','synthetic','--events','6']), \
             patch.object(cli,'run_benchmark',return_value=report) as run, \
             patch.object(cli,'save_report',return_value=self.root/'report.json'),patch('sys.stdout',new_callable=io.StringIO):
            cli.main()
        self.assertEqual(run.call_args.args[0],['cnn_plucks_v6'])


class BenchmarkWindowTests(QtTestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name).resolve()
        self.path=self.root/'take'/'audio.wav';self.path.parent.mkdir()
        sf.write(self.path,np.zeros(4800,np.float32),48000,subtype='FLOAT')
        save_labels(self.path,[label()],verified=True)
        self.w=BenchmarkWindow(['cnn_plucks_v6'],self.root)

    def tearDown(self):
        if self.w.worker is not None:
            self.w.worker.requestInterruption()
            self.w.worker.wait(5000)
            self.app.processEvents()
        self.w.close();self.temp.cleanup()

    def test_launcher_selected_model_routes_to_new_tool_and_window_selection_is_explicit(self):
        import launcher
        fake=SimpleNamespace(model_choice=Mock(),_run=Mock())
        fake.model_choice.currentData.return_value='cnn_plucks_v6'
        launcher.Launcher.benchmark(fake)
        fake._run.assert_called_once_with('Benchmark','run_benchmark.py',['--analyzer','cnn_plucks_v6'])
        self.assertEqual(self.w._options()['profiles'],['cnn_plucks_v6'])
        self.assertEqual(self.w._options()['paths'],[str(self.path)])
        self.w._check_takes(False);self.w._start()
        self.assertIsNone(self.w.worker)
        self.assertIn('Select a model',self.w.status.text())
        self.w.source.setCurrentIndex(1)
        self.assertTrue(self.w._options()['synthetic'])

    def test_benchmark_window_starts_with_main_v6_when_no_profile_is_supplied(self):
        w=BenchmarkWindow(directory=self.root)
        self.assertEqual(w._options()['profiles'],['cnn_plucks_v6'])
        w.close()

    def test_results_show_denominators_errors_positions_and_review_uses_scored_model(self):
        labels=load_labels(self.path)
        result=summarize([measured(labels,[],name='take',file=str(self.path))])
        report=dict(source='verified_recordings',partition='development',tolerance_ms=50,
                    skipped_duplicates=[],limitations='Limits',profiles={'cnn_plucks_v6':result})
        self.w._ready(report,('report.json',None))
        self.assertIn('0/1',self.w.summary.item(0,1).text())
        self.assertEqual(self.w.errors.item(0,5).text(),'Missed pluck')
        self.assertEqual(self.w.positions.rowCount(),1)
        self.w.errors.selectRow(0)
        self.assertTrue(self.w.open_btn.isEnabled())
        with patch('guitar_hmi.benchmark_window.QProcess.startDetached',return_value=(True,1)) as start:
            self.w.open_btn.click()
        args=start.call_args.args[1]
        self.assertIn(str(self.path),args)
        self.assertEqual(args[args.index('--analyzer')+1],'cnn_plucks_v6')
        self.assertEqual(args[args.index('--cursor')+1],str(1000/48000))

    def test_export_cancel_does_not_create_any_file_and_synthetic_cannot_open_take(self):
        labels=load_labels(self.path)
        result=summarize([measured(labels,[])])
        report=dict(source='synthetic',tolerance_ms=50,skipped_duplicates=[],limitations='',profiles={'dsp':result})
        self.w._ready(report,(None,'disk full'))
        self.w.errors.selectRow(0)
        self.assertFalse(self.w.open_btn.isEnabled())
        self.assertFalse(self.w.folder_btn.isEnabled())
        with patch('guitar_hmi.benchmark_window.QFileDialog.getSaveFileName',return_value=('','')), \
             patch('guitar_hmi.benchmark_window.export_errors') as export:
            self.w.export_btn.click()
        export.assert_not_called()
        self.assertIn('save failed',self.w.status.text())

    def test_worker_returns_results_even_if_automatic_report_save_fails(self):
        worker=BenchmarkWorker({})
        ready=[];failed=[]
        worker.ready.connect(lambda report,saved:ready.append((report,saved)))
        worker.failed.connect(failed.append)
        with patch('guitar_hmi.benchmark_window.run_benchmark',return_value={'profiles':{}}), \
             patch('guitar_hmi.benchmark_window.save_report',side_effect=OSError('disk full')):
            worker.run()
        self.assertEqual(ready,[({'profiles':{}},(None,'disk full'))])
        self.assertFalse(failed)

    def test_actual_background_worker_finishes_and_saves_a_dsp_fixture_report(self):
        # A verified silent take tests the UI/worker/report path without model weights or speakers.
        save_labels(self.path,[],verified=True,no_notes=True)
        self.w.models.item(0).setCheckState(Qt.Checked)
        for i in range(1,self.w.models.count()):self.w.models.item(i).setCheckState(Qt.Unchecked)
        with patch('guitar_hmi.benchmark.REPORT_DIR',self.root/'reports'):
            self.w._start()
            self.assertFalse(self.w.run_btn.isEnabled())
            for _ in range(200):
                self.app.processEvents();time.sleep(.01)
                if self.w.worker is None:break
        self.assertIsNone(self.w.worker)
        self.assertEqual(self.w.report['profiles']['dsp']['counts']['expected'],0)
        self.assertTrue(Path(self.w.report_path).exists())
        self.assertTrue(self.w.run_btn.isEnabled())

    def test_close_cancels_running_worker_and_waits_for_safe_finish_without_saving(self):
        def waiting(**options):
            for _ in range(100):
                if options['cancelled']():
                    raise BenchmarkCancelled('Benchmark cancelled; no report was saved')
                time.sleep(.01)
            raise RuntimeError('test cancellation timeout')
        self.w.show();self.app.processEvents()
        with patch('guitar_hmi.benchmark_window.run_benchmark',side_effect=waiting), \
             patch('guitar_hmi.benchmark_window.save_report') as save:
            self.w._start()
            self.assertFalse(self.w.close())
            self.assertTrue(self.w.isVisible())
            for _ in range(200):
                self.app.processEvents();time.sleep(.01)
                if self.w.worker is None:break
        self.assertIsNone(self.w.worker)
        self.assertFalse(self.w.isVisible())
        self.assertIsNone(self.w.report)
        save.assert_not_called()


if __name__=='__main__':
    unittest.main()
