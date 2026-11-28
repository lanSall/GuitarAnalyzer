"""Recovery stays unverified and concurrent editors preserve both versions."""
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
import soundfile as sf
from PySide6.QtWidgets import QApplication

from guitar_hmi.annotation_editor import AnnotationEditor
from guitar_hmi.annotations import load_labels
from tests.qt_support import QtTestCase


class LabelRecoveryTests(QtTestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.wave = Path(self.temp.name)/'audio.wav'
        sf.write(self.wave,np.zeros(1000,np.float32),48000)
        self.windows = []

    def tearDown(self):
        for window in self.windows:
            window.shutdown()
        self.temp.cleanup()

    def editor(self):
        window = AnnotationEditor(self.wave,auto_suggest=False)
        self.windows.append(window)
        return window

    def test_stale_editor_save_preserves_saved_labels_and_its_own_draft(self):
        first, second = self.editor(),self.editor()
        for editor,fret in ((first,1),(second,2)):
            editor._replace([dict(sample=100,string=6,fret=fret,uncertain=False)])
        self.assertTrue(first._save())
        with patch('guitar_hmi.annotation_editor.QMessageBox.warning'):
            self.assertFalse(second._save())
        self.assertEqual(load_labels(self.wave)['events'][0]['fret'],1)
        self.assertTrue(second.dirty)
        self.assertTrue(second.recovery.path.is_file())

    def test_shutdown_flush_and_manual_recovery_are_undoable_and_unverified(self):
        first = self.editor()
        first._replace([dict(sample=100,string=6,fret=3,uncertain=False)])
        first.verified.setChecked(True)
        first.shutdown()
        self.assertTrue(first.recovery.path.exists())
        second = self.editor()
        self.assertTrue(second.recover_btn.isEnabled())
        def choose(*args):
            return args[3][0],True
        with patch('guitar_hmi.annotation_editor.QInputDialog.getItem',side_effect=choose):
            second._recover_draft()
        self.assertEqual(second.events[0]['fret'],3)
        self.assertFalse(second.verified.isChecked())
        self.assertTrue(second.dirty)
        self.assertIsNone(load_labels(self.wave))
        second._undo()
        self.assertEqual(second.events,[])
        second._redo()
        self.assertEqual(second.events[0]['fret'],3)
        self.assertTrue(second._save())
        self.assertTrue(first.recovery.path.exists())  # never discard another window's draft
        self.assertFalse(second.recovery.path.exists())
