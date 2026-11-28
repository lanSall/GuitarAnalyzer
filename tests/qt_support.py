"""Dispose test-owned windows while Qt is alive, rather than at Python exit."""
import gc
import atexit
import os
import unittest

from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QApplication, QDialog, QMainWindow
import pyqtgraph as pg
import shiboken6

_application = None


def _drain_deletes(app):
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()
    gc.collect()
    # Deleting a menu/action can queue deletion of its embedded controls.
    for _ in range(4):
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        app.processEvents()


def _dispose_test_application():
    global _application
    app = _application
    if app is None or not shiboken6.isValid(app):
        return
    _drain_deletes(app)
    if os.environ.get('GUITAR_QT_TEST_DIAGNOSTICS'):
        print('Qt final cleanup: retained top-level widgets', len(app.topLevelWidgets()), flush=True)
        if app.topLevelWidgets():
            from collections import Counter
            print('Remaining Qt widget types:', dict(Counter(type(w).__name__ for w in app.topLevelWidgets())), flush=True)
    # Run the QApplication destructor while Python callbacks/modules are still
    # valid, rather than leaving C++ objects for interpreter finalization.
    shiboken6.delete(app)
    _application = None
    if os.environ.get('GUITAR_QT_TEST_DIAGNOSTICS'):
        print('Qt test application disposed', flush=True)


def _depth(widget):
    depth = 0
    while widget.parent() is not None:
        widget = widget.parent()
        depth += 1
    return depth


class QtTestCase(unittest.TestCase):
    def run(self, result=None):
        global _application
        app = QApplication.instance()
        if app is not None and _application is None:
            _application = app
            # Register after creation so this runs before Qt's own exit hook.
            atexit.register(_dispose_test_application)
        previous = {id(w) for w in app.topLevelWidgets()} if app is not None else set()
        try:
            return super().run(result)
        finally:
            app = QApplication.instance()
            if app is not None:
                # tearDown closes/cancels the windows; now release their native
                # ownership. Do not re-close dirty dialogs or delete Qt menus.
                # Dispose modal children before their parent window.
                for widget in sorted(app.topLevelWidgets(), key=_depth, reverse=True):
                    if (id(widget) not in previous and shiboken6.isValid(widget)
                            and (isinstance(widget, (QDialog, QMainWindow, pg.PlotWidget))
                                 or type(widget).__module__.startswith(('guitar_hmi.', 'launcher')))):
                        widget.deleteLater()
                _drain_deletes(app)
