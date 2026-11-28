"""Live annotation tab, history and keyboard/listening workflow preserve label truth."""
import copy
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from pathlib import Path
import tempfile
import unittest
from tests.qt_support import QtTestCase
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLineEdit

from guitar_hmi.annotation_editor import AnnotationEditor
from guitar_hmi.annotations import load_labels, save_labels


def label(sample=9600, string=6, fret=3, uncertain=False):
    return dict(sample=sample, string=string, fret=fret, uncertain=uncertain)


class LabelerWorkflowTests(QtTestCase):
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

    def click_cell(self, row, column):
        table = self.w.table
        point = table.visualItemRect(table.item(row, column)).center()
        QTest.mouseClick(table.viewport(), Qt.LeftButton, pos=point)
        self.app.processEvents()
        editor = self.app.focusWidget()
        self.assertIsInstance(editor, QLineEdit)
        return editor

    def test_single_click_unknown_cells_type_and_enter_updates_without_confirming(self):
        self.seed([label(9600,None,None,True),label(24000,2,0,True)])
        self.show()
        editor = self.click_cell(0,1)
        self.assertEqual(editor.text(),'')
        QTest.keyClicks(editor,'6')
        QTest.keyClick(editor,Qt.Key_Return)
        self.app.processEvents()
        self.assertEqual(self.w.events[0],label(9600,6,None,True))
        self.assertEqual(self.w.table.currentRow(),0)
        editor = self.click_cell(0,2)
        QTest.keyClicks(editor,'0')
        QTest.keyClick(editor,Qt.Key_Return)
        self.app.processEvents()
        self.assertEqual(self.w.events[0],label(9600,6,0,True))
        self.assertEqual(self.w.table.item(0,3).text(),'E2')
        self.assertEqual(self.w.string.currentData(),6)
        self.assertEqual(self.w.fret.value(),0)
        self.assertEqual(self.w.tab_preview.events,self.w.events)
        self.assertTrue(self.w.dirty)
        self.assertTrue(self.w._save())
        self.assertEqual(load_labels(self.wave)['events'],self.w.events)
        self.assertEqual(self.wave.read_bytes(),self.original_audio)

    def test_inline_edit_preserves_provenance_and_supports_undo_redo(self):
        event=dict(label(),suggestion=dict(source='cnn',string=5,fret=0))
        self.seed([event],verified=True)
        self.show()
        editor=self.click_cell(0,2)
        QTest.keyClicks(editor,'12')
        QTest.keyClick(editor,Qt.Key_Return)
        self.app.processEvents()
        self.assertEqual(self.w.events[0]['fret'],12)
        self.assertEqual(self.w.events[0]['suggestion'],event['suggestion'])
        self.assertFalse(self.w.verified.isChecked())
        self.assertFalse(self.w.events[0]['uncertain'])
        self.w._undo()
        self.assertEqual(self.w.events[0],event)
        self.assertTrue(self.w.verified.isChecked())
        self.assertFalse(self.w.dirty)
        self.w._redo()
        self.assertEqual(self.w.events[0]['fret'],12)

    def test_cell_validation_escape_and_tab_do_not_trigger_label_shortcuts(self):
        self.seed([label(9600,None,None,True),label(24000,2,0,True)])
        self.show()
        before=copy.deepcopy(self.w.events)
        editor=self.click_cell(0,1)
        QTest.keyClicks(editor,'9')
        self.assertFalse(editor.hasAcceptableInput())
        QTest.keyClick(editor,Qt.Key_Escape)
        self.app.processEvents()
        self.assertTrue(self.w.isVisible())
        self.assertEqual(self.w.events,before)
        self.assertFalse(self.w.dirty)
        editor=self.click_cell(0,1)
        QTest.keyClicks(editor,'4')
        QTest.keyClick(editor,Qt.Key_Tab)
        self.app.processEvents()
        self.assertEqual(self.w.events[0]['string'],4)
        self.assertEqual(self.w.table.currentColumn(),2)
        editor=self.app.focusWidget()
        self.assertIsInstance(editor,QLineEdit)
        QTest.keyClicks(editor,'5')
        QTest.keyClick(editor,Qt.Key_Return)
        self.app.processEvents()
        self.assertEqual(self.w.events[0],label(9600,4,5,True))
        self.assertTrue(all(shortcut.isEnabled() for shortcut in self.w._shortcuts))
        for column in (0,3,4):
            self.assertFalse(self.w.table.item(0,column).flags() & Qt.ItemIsEditable)

    def test_position_controls_are_directly_above_the_table(self):
        self.show()
        self.assertIs(self.w.string.parentWidget(),self.w.table.parentWidget())
        self.assertIs(self.w.fret.parentWidget(),self.w.table.parentWidget())
        self.assertLess(self.w.string.geometry().bottom(),self.w.table.geometry().top())
        self.assertLess(self.w.fret.geometry().bottom(),self.w.table.geometry().top())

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
        history = len(self.w.history.undo_stack)
        with patch('guitar_hmi.annotation_editor.QMessageBox.warning'):
            self.w._update()
        self.assertEqual(self.w.events,before)
        self.assertEqual(len(self.w.history.undo_stack),history)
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
