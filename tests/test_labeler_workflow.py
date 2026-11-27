"""Live annotation tab, history and keyboard/listening workflow preserve label truth."""
import copy
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from guitar_hmi.annotation_editor import AnnotationEditor
from guitar_hmi.annotations import load_labels, save_labels


def label(sample=9600, string=6, fret=3, uncertain=False):
    return dict(sample=sample, string=string, fret=fret, uncertain=uncertain)


class LabelerWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.wave = Path(self.temp.name)/'audio.wav'
        sf.write(self.wave, np.zeros(48000,np.float32), 48000, subtype='FLOAT')
        self.original_audio = self.wave.read_bytes()
        self.w = AnnotationEditor(self.wave, auto_suggest=False)

    def tearDown(self):
        self.w.dirty = False
        self.w.close()
        self.temp.cleanup()

    def seed(self, events, verified=False):
        self.w._replace(events)
        self.w.verified.setChecked(verified)
        self.assertTrue(self.w._save())

    def show(self):
        self.w.show()
        self.w.activateWindow()
        self.app.processEvents()

    def test_tab_is_one_for_one_with_labels_and_unknowns_never_get_invented_positions(self):
        events = [label(), label(18000,4,0), label(24000,1,3), label(30000,None,None,True)]
        self.seed(events)
        self.assertEqual(self.w.tab_preview.events, events)
        self.assertEqual(self.w.table.item(1,3).text(), 'D3')
        self.assertEqual(self.w.table.item(2,3).text(), 'G4')
        self.assertEqual(self.w.table.item(3,3).text(), '—')
        self.assertIsNone(self.w.tab_preview.events[3]['string'])
        self.assertIsNone(self.w.tab_preview.events[3]['fret'])
        self.assertEqual(self.wave.read_bytes(), self.original_audio)

    def test_clickable_wrapped_tab_selects_exact_label_without_dirtying_or_unverifying(self):
        self.seed([label(1000+i*2000,(i%6)+1,i%6) for i in range(20)], verified=True)
        self.show()
        tab = self.w.tab_preview
        self.assertGreater(tab.minimumHeight(), tab.row_height)
        index = min(len(tab.events)-1, tab.columns+1)
        point = tab.note_rect(index).center().toPoint()
        self.w.tab_scroll.ensureVisible(point.x(),point.y())
        QTest.mouseClick(tab, Qt.LeftButton, pos=point)
        self.assertEqual(self.w.table.currentRow(), index)
        self.assertEqual(self.w.time.value(), round(self.w.events[index]['sample']/48000,6))
        self.assertEqual(tab.current, index)
        self.assertTrue(self.w.verified.isChecked())
        self.assertFalse(self.w.dirty)

    def test_time_reordering_retains_the_edited_note_and_undo_restores_it(self):
        self.seed([label(), label(24000,2,0), label(36000,3,0)])
        self.w._select_row(0)
        self.w.time.setValue(.6)
        self.w.fret.setValue(2)
        self.w._update()
        self.assertEqual(self.w.table.currentRow(),1)
        self.assertEqual(self.w.events[1],label(28800,6,2))
        self.assertEqual(self.w.tab_preview.events,self.w.events)
        self.w._undo()
        self.assertEqual(self.w.events[0],label())
        self.assertEqual(self.w.table.currentRow(),0)
        self.assertFalse(self.w.dirty)
        self.w._redo()
        self.assertEqual(self.w.events[1],label(28800,6,2))
        self.assertTrue(self.w.dirty)

    def test_history_covers_remove_add_verification_partition_and_saved_clean_state(self):
        self.seed([label(), label(24000,2,0)], verified=True)
        self.w._select_row(0)
        self.w._remove()
        self.assertFalse(self.w.verified.isChecked())
        self.w._undo()
        self.assertTrue(self.w.verified.isChecked())
        self.assertFalse(self.w.dirty)
        self.w._redo()
        self.assertEqual(len(self.w.events),1)
        self.assertTrue(self.w._save())
        self.w._undo()
        self.assertTrue(self.w.dirty)
        self.w._redo()
        self.assertFalse(self.w.dirty)
        self.w.partition.setCurrentIndex(self.w.partition.findData('holdout'))
        self.w._undo()
        self.assertEqual(self.w.partition.currentData(),'development')
        self.w._redo()
        self.assertEqual(self.w.partition.currentData(),'holdout')

    def test_suggestion_history_restores_provenance_without_auto_verification(self):
        proposed = dict(label(9600,None,None,True),suggestion=dict(run_id='run1',sample=9600,
            string=None,fret=None,attack_score=.9))
        run = dict(id='run1',analyzer=dict(kind='cnn_plucks_v4',model_files=[]))
        self.w._suggestions_ready(dict(events=[proposed],run=run))
        self.assertEqual(self.w.suggestion_runs,[run])
        self.w._undo()
        self.assertEqual(self.w.events,[])
        self.assertEqual(self.w.suggestion_runs,[])
        self.assertFalse(self.w.dirty)
        self.w._redo()
        self.assertEqual(self.w.events,[proposed])
        self.assertEqual(self.w.suggestion_runs,[run])
        self.assertFalse(self.w.verified.isChecked())
        self.assertTrue(self.w._save())
        saved = load_labels(self.wave)
        self.assertEqual(saved['events'][0]['suggestion'],proposed['suggestion'])
        self.assertEqual(saved['status'],'draft')

    def test_invalid_edit_creates_no_history_or_changes(self):
        self.seed([label(),label(24000,2,0)],verified=True)
        self.w._select_row(0)
        self.w.time.setValue(.5)
        before = copy.deepcopy(self.w.events)
        history = len(self.w._undo_stack)
        with patch('guitar_hmi.annotation_editor.QMessageBox.warning'):
            self.w._update()
        self.assertEqual(self.w.events,before)
        self.assertEqual(len(self.w._undo_stack),history)
        self.assertTrue(self.w.verified.isChecked())
        self.assertFalse(self.w.dirty)

    def test_keyboard_string_fret_confirm_navigation_and_save(self):
        self.seed([label(9600,None,None,True),label(24000,2,0,True)])
        self.show()
        self.w._select_row(0)
        self.w.tab_preview.setFocus()
        QTest.keyClick(self.w.tab_preview,Qt.Key_4,Qt.AltModifier)
        self.assertEqual(self.w.string.currentData(),4)
        QTest.keyClicks(self.w.fret.lineEdit(),'5')
        QTest.keyClick(self.w.fret.lineEdit(),Qt.Key_Return)
        self.assertEqual(self.w.events[0]['string'],4)
        self.assertEqual(self.w.events[0]['fret'],5)
        self.assertFalse(self.w.events[0]['uncertain'])
        self.assertEqual(self.w.table.currentRow(),1)
        self.w.tab_preview.setFocus()
        QTest.keyClick(self.w.tab_preview,Qt.Key_J)
        self.assertEqual(self.w.table.currentRow(),0)
        QTest.keyClick(self.w.tab_preview,Qt.Key_K)
        self.assertEqual(self.w.table.currentRow(),1)
        QTest.keyClick(self.w.tab_preview,Qt.Key_S,Qt.ControlModifier)
        self.assertFalse(self.w.dirty)
        self.assertEqual(load_labels(self.wave)['events'],self.w.events)
        QTest.keyClick(self.w.tab_preview,Qt.Key_Z,Qt.ControlModifier)
        self.assertTrue(self.w.events[0]['uncertain'])
        QTest.keyClick(self.w.tab_preview,Qt.Key_Y,Qt.ControlModifier)
        self.assertFalse(self.w.events[0]['uncertain'])

    def test_nudging_changes_cursor_only_until_explicit_update(self):
        self.seed([label()],verified=True)
        self.w._select_row(0)
        self.w._nudge(.001)
        self.assertEqual(self.w.events[0]['sample'],9600)
        self.assertAlmostEqual(self.w.time.value(),.201)
        self.assertTrue(self.w.verified.isChecked())
        self.assertFalse(self.w.dirty)
        self.w._update()
        self.assertEqual(self.w.events[0]['sample'],9648)
        self.assertFalse(self.w.verified.isChecked())

    def test_repeat_listening_restarts_the_same_range_without_label_changes(self):
        self.seed([label()],verified=True)
        self.w._select_row(0)
        first = Mock(finished=True)
        first.position_samples.return_value = 28800
        second = Mock(finished=False)
        with patch('guitar_hmi.annotation_editor.AudioPreview',side_effect=[first,second]) as factory:
            self.w.loop_listen.setChecked(True)
            self.w._listen()
            self.w._update_preview()
            self.assertEqual(factory.call_count,2)
            np.testing.assert_array_equal(factory.call_args_list[0].args[0],factory.call_args_list[1].args[0])
            self.assertTrue(self.w._previewing)
            first.close.assert_called_once()
            self.w._listen()
            self.assertFalse(self.w._previewing)
            second.close.assert_called_once()
        self.assertTrue(self.w.verified.isChecked())
        self.assertFalse(self.w.dirty)

    def test_optional_auto_listening_follows_confirm_once_and_stops_on_close(self):
        self.seed([label(9600,6,3,True),label(24000,2,0,True)])
        self.show()
        with patch('guitar_hmi.annotation_editor.AudioPreview') as factory:
            factory.return_value.finished = False
            self.w.auto_listen.setChecked(True)
            self.w._select_row(0)
            self.app.processEvents()
            self.assertEqual(factory.call_count,1)
            self.w._confirm()
            self.app.processEvents()
            self.assertEqual(factory.call_count,2)
            self.assertEqual(self.w.table.currentRow(),1)
            self.assertAlmostEqual(self.w._preview_lo/48000,.35)
            self.w.dirty = False
            self.w.close()
            self.assertFalse(self.w._auto_listen_timer.isActive())
            self.assertFalse(self.w._preview_timer.isActive())

    def test_black_waveforms_and_view_actions_leave_existing_verified_files_untouched(self):
        self.w.close()
        save_labels(self.wave,[label()],verified=True)
        before = self.wave.with_name('annotations.json').read_bytes()
        self.w = AnnotationEditor(self.wave,auto_suggest=False)
        for plot in (self.w.overview,self.w.detail):
            self.assertEqual(plot.backgroundBrush().color().name(),'#000000')
        self.w.listen_speed.setCurrentIndex(self.w.listen_speed.findData(.5))
        self.w.loop_listen.setChecked(True)
        self.w.auto_listen.setChecked(True)
        self.w.time.setValue(.3)
        self.assertFalse(self.w.dirty)
        self.assertTrue(self.w.verified.isChecked())
        self.assertEqual(self.wave.with_name('annotations.json').read_bytes(),before)
        self.assertEqual(self.wave.read_bytes(),self.original_audio)


if __name__ == '__main__':
    unittest.main()
