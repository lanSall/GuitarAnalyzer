"""Review editable attack suggestions, or label manually, against saved audio."""
from pathlib import Path
import copy
import logging

import numpy as np
import pyqtgraph as pg
import soundfile as sf
from PySide6.QtCore import Qt, QThread, QTimer, Signal, Slot
from PySide6.QtGui import QColor, QKeySequence, QShortcut
from PySide6.QtWidgets import QDialog, QInputDialog, QMessageBox, QPushButton, QTableWidgetItem

from .annotations import (FORMAT, audio_identity, load_labels_with_revision, label_revision,
                          save_labels, validate_labels)
from .annotation_recovery import RecoveryDraft
from .analyzer_options import DEFAULT_ANALYZER
from .pluck_suggestions import suggest_plucks, merge_suggestions
from .audio_preview import AudioPreview
from .annotation_layout import build_layout
# Preserve the original widget import paths for callers.
from .annotation_layout import PositionCellDelegate as PositionCellDelegate, TrimTimeBox as TrimTimeBox
from .annotation_history import AnnotationHistory
from .records import LabelState, PluckLabel
from .resources import close_plot_widgets, disconnect, on_app_quit
from . import annotation_preview
from .guitar import OPEN_MIDI, note_name
from .trimming import save_trimmed_review


class SuggestionWorker(QThread):
    ready = Signal(object)
    failed = Signal(str)
    progress = Signal(int)

    def __init__(self, audio, sr, parent=None, profile=DEFAULT_ANALYZER):
        super().__init__(parent)
        self.audio, self.sr = audio, sr
        self.profile = profile

    def run(self):
        try:
            result = suggest_plucks(self.audio, self.sr, self.progress.emit,
                                    self.isInterruptionRequested, profile=self.profile)
            if result is not None and not self.isInterruptionRequested():
                self.ready.emit(result)
        except Exception as exc:
            # Exceptions must return to the UI rather than escape a Qt thread.
            if not self.isInterruptionRequested():
                self.failed.emit(str(exc))


class AnnotationEditor(QDialog):
    trimmed_copy_saved = Signal(str)

    def __init__(self, audio_path, test_notes="", parent=None, *, auto_suggest=True,
                 suggestion_profile=DEFAULT_ANALYZER):
        super().__init__(parent)
        self._closed = False
        self.audio_path = Path(audio_path)
        self.identity = audio_identity(self.audio_path)
        self.audio, self.sr = sf.read(self.audio_path, dtype="float32")
        saved, self._label_revision = load_labels_with_revision(self.audio_path)
        self.recovery = RecoveryDraft(self.audio_path, self.identity, self._label_revision)
        self._recovery_timer = QTimer(self)
        self._recovery_timer.setSingleShot(True)
        self._recovery_timer.setInterval(800)
        self._recovery_timer.timeout.connect(self._flush_recovery)
        self.events: list[PluckLabel] = (saved or {}).get("events", [])
        self.suggestion_runs = (saved or {}).get("suggestion_runs", [])
        self.trim_source = (saved or {}).get("trim_source")
        self._auto_suggest = auto_suggest and saved is None and not self.recovery.available()
        self.suggestion_profile = suggestion_profile
        self._suggest_worker = None
        self._close_after_suggestions = False
        self.dirty = False
        self.history = AnnotationHistory()
        self._previewing = False
        self._preview = None
        self._preview_lo = 0
        self._preview_timer = QTimer(self)
        self._preview_timer.setInterval(16)
        self._preview_timer.timeout.connect(self._update_preview)
        self._auto_listen_timer = QTimer(self)
        self._auto_listen_timer.setSingleShot(True)
        self._auto_listen_timer.timeout.connect(self._auto_listen_selected)
        self._marks = []
        build_layout(self, test_notes, saved)
        self._install_shortcuts()
        for button in self.findChildren(QPushButton):
            button.setAutoDefault(False)
        self.history.mark_saved(self._state())
        self._refresh()
        if self.events:
            self._select_row(next((i for i, e in enumerate(self.events) if e['uncertain']), 0))
        self._show_cursor()
        self.recover_btn.setEnabled(bool(self.recovery.available()))
        self._quit_connection = on_app_quit(self.shutdown)

    def showEvent(self, event):
        super().showEvent(event)
        if self._auto_suggest:
            self._auto_suggest = False
            QTimer.singleShot(0, self._auto_detect)

    def _update_overview(self):
        hop = max(1, len(self.audio)//40000)
        blocks = self.audio[:len(self.audio)//hop*hop].reshape(-1, hop)
        envelope = np.column_stack([blocks.min(axis=1), blocks.max(axis=1)]).ravel()
        x = np.repeat(np.arange(len(blocks))*hop/self.sr, 2)
        self.overview_curve.setData(x, envelope)
        self.overview.setXRange(0, len(self.audio)/self.sr, padding=0)

    def _toggle_trim(self, enabled):
        self.trim_panel.setVisible(enabled)
        self.trim_region.setVisible(enabled)
        self.detail.setMinimumHeight(115 if enabled else 130)
        self._stop_preview()
        self._sync_trim()
        if not enabled:
            self.status.setText('Save a draft while working. Only fully checked labels enter the benchmark.')

    def _trim_bounds(self):
        return tuple(max(0, min(len(self.audio), round(box.value()*self.sr)))
                     for box in (self.trim_start, self.trim_end))

    def _set_trim_range(self, start, end):
        for box, sample in ((self.trim_start, start), (self.trim_end, end)):
            box.blockSignals(True)
            box.setValue(sample/self.sr)
            box.blockSignals(False)
        self._trim_fields_changed()

    def _trim_fields_changed(self, *_):
        start, end = self._trim_bounds()
        self.trim_region.blockSignals(True)
        self.trim_region.setRegion((start/self.sr, end/self.sr))
        self.trim_region.blockSignals(False)
        # The spin boxes can be built before the footer/actions exist.
        if hasattr(self, 'trim_save_btn'):
            self._sync_trim()

    def _trim_region_changed(self):
        self._set_trim_range(*(round(value*self.sr) for value in self.trim_region.getRegion()))

    def _sync_trim(self):
        start, end = self._trim_bounds()
        busy = self._suggest_worker is not None
        self.trim_btn.setEnabled(not busy)
        self.trim_panel.setEnabled(not busy)
        valid = start < end and (start > 0 or end < len(self.audio))
        self.trim_save_btn.setEnabled(not busy and valid)
        if self.trim_btn.isChecked() and not busy:
            if end <= start:
                self.status.setText('Choose an end time after the start time.')
                return
            kept = sum(start <= e['sample'] < end for e in self.events)
            self.status.setText(f'Keep {max(0,end-start)/self.sr:.3f} s · {kept} plucks kept · '
                                f'{len(self.events)-kept} outside range. Drag the purple edges or set times.')

    def _save_trimmed_copy(self):
        if self._suggest_worker is not None:
            return False
        self.trim_start.interpretText()
        self.trim_end.interpretText()
        start, end = self._trim_bounds()
        if not start < end or (start == 0 and end == len(self.audio)):
            return False
        self._stop_preview()
        kept = sum(start <= e['sample'] < end for e in self.events)
        answer = QMessageBox.question(self, 'Save trimmed recording?',
            f'Keep {start/self.sr:.6f}–{end/self.sr:.6f} s ({(end-start)/self.sr:.3f} s)?\n'
            f'The new copy will contain {kept} plucks; {len(self.events)-kept} outside this range '
            'will be left out. Times will start at zero.\n\n'
            'Your original recording and its saved labels stay available. Current labels inside '
            'the range are saved with the new copy as a draft. You will switch to that copy; '
            'label Undo/Redo starts fresh.', QMessageBox.Save | QMessageBox.Cancel, QMessageBox.Cancel)
        if answer != QMessageBox.Save:
            return False
        selected = self._selected_sample()
        try:
            path = save_trimmed_review(self.audio_path, start, end, self.events,
                expected_hash=self.identity['waveform_sha256'], partition=self.partition.currentData(),
                no_notes=self.no_notes.isChecked(), suggestion_runs=self.suggestion_runs)
            self._adopt_trimmed_copy(path, selected-start if selected is not None else None)
        except (OSError, ValueError, RuntimeError) as exc:
            QMessageBox.warning(self, 'Could not trim recording', str(exc))
            return False
        self.trimmed_copy_saved.emit(str(path))
        self.status.setText('Saved trimmed copy. Original kept. Check the new recording before verifying it.')
        return True

    def _adopt_trimmed_copy(self, path, selected_sample):
        identity = audio_identity(path)
        audio, sr = sf.read(path, dtype='float32')
        saved, revision = load_labels_with_revision(path)
        self._flush_recovery()
        self._label_revision = revision
        self.recovery = RecoveryDraft(path, identity, revision)
        self.audio_path, self.identity, self.audio, self.sr = Path(path), identity, audio, sr
        self.events, self.suggestion_runs = saved['events'], saved.get('suggestion_runs', [])
        self.trim_source = saved['trim_source']
        self.setWindowTitle('Label actual plucks — ' + self.audio_path.parent.name)
        for widget, value in ((self.verified, False), (self.no_notes, saved['no_notes'])):
            widget.blockSignals(True)
            widget.setChecked(value)
            widget.blockSignals(False)

        self.time.blockSignals(True)
        self.time.setRange(0, (len(audio)-1)/sr)
        self.time.setValue(max(0, selected_sample or 0)/sr)
        self.time.blockSignals(False)
        for box in (self.trim_start, self.trim_end):
            box.blockSignals(True)
            box.setRange(0, len(audio)/sr)
            box.blockSignals(False)
        self.trim_region.setBounds((0, len(audio)/sr))
        self._set_trim_range(0, len(audio))
        self.trim_btn.setChecked(False)
        self._update_overview()
        self.history.mark_saved(self._state(), reset=True)
        self.dirty = False
        self.recover_btn.setEnabled(bool(self.recovery.available()))
        if not any(e['sample'] == selected_sample for e in self.events):
            selected_sample = self.events[0]['sample'] if self.events else None
        self._refresh(selected_sample)
        self._show_cursor()
        self._auto_listen_timer.stop()

    def _install_shortcuts(self):
        self._shortcuts = []
        bindings = [('Space', self._listen), ('Return', self._confirm), ('Enter', self._confirm),
            ('J', lambda: self._navigate(-1)), ('K', lambda: self._navigate(1)),
            ('N', self._next_uncertain), ('A', self._add), ('U', self._update),
            ('Delete', self._remove), ('Ctrl+S', self._save), ('Ctrl+Z', self._undo),
            ('Ctrl+Shift+Z', self._redo), ('Ctrl+Y', self._redo),
            ('Alt+Left', lambda: self._nudge(-.001)), ('Alt+Right', lambda: self._nudge(.001)),
            ('Alt+Shift+Left', lambda: self._nudge(-.01)), ('Alt+Shift+Right', lambda: self._nudge(.01))]
        bindings.extend((f'Alt+{number}', lambda number=number: self._choose_string(number)) for number in range(1, 7))
        for key, callback in bindings:
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setContext(Qt.WidgetWithChildrenShortcut)
            shortcut.activated.connect(lambda callback=callback: callback() if self._suggest_worker is None else None)
            self._shortcuts.append(shortcut)

    def _shortcut_help(self):
        QMessageBox.information(self, 'Labeling shortcuts',
            'Space — listen / stop\nEnter — confirm selected and advance\n'
            'J / K — previous / next pluck\nN — next unchecked pluck\n'
            'Alt+1–6 — choose string, then type fret and Enter\n'
            'A — add at the yellow cursor\nU — update selected\nDelete — remove selected\n'
            'Alt+Left / Right — move cursor 1 ms\nAlt+Shift+Left / Right — move cursor 10 ms\n'
            'Ctrl+S — save labels\nCtrl+Z — undo\nCtrl+Shift+Z or Ctrl+Y — redo\n\n'
            'Cursor movement changes the label only when you Update or Confirm. '
            'The tab follows label order; times below the frets are exact recording times.')

    def _table_editing(self, editing):
        # Enter/Delete/Undo belong to the cell editor while typing, not label actions.
        for shortcut in self._shortcuts:
            shortcut.setEnabled(not editing)

    def _open_position_cell(self, row, column):
        if column in (1, 2) and self._suggest_worker is None:
            self.table.editItem(self.table.item(row, column))

    def _edit_position_cell(self, row, column, value):
        if self._suggest_worker is not None or column not in (1, 2) or not 0 <= row < len(self.events):
            return
        field = 'string' if column == 1 else 'fret'
        minimum, maximum = (1, 6) if column == 1 else (0, 19)
        if not minimum <= value <= maximum or self.events[row][field] == value:
            return
        previous_selection = self._selected_sample()
        self.events[row] = dict(self.events[row], **{field: value})
        self._record_edit(previous_selection=previous_selection)
        # Keep the editor/index alive so Enter and Tab commit normally.
        self.table.item(row, column).setText(str(value))
        self.table.item(row, column).setToolTip(str(value))
        event = self.events[row]
        pitch = (note_name(OPEN_MIDI[6-event['string']]+event['fret'])
                 if event['string'] is not None and event['fret'] is not None else '—')
        self.table.item(row, 3).setText(pitch)
        self.table.item(row, 3).setToolTip(pitch)
        if self.table.currentRow() == row:
            self.string.setCurrentIndex(self.string.findData(event['string']))
            self.fret.setValue(event['fret'] if event['fret'] is not None else -1)
        self.tab_preview.set_labels(self.events, self.sr, self.table.currentRow())

    def _selected_sample(self):
        row = self.table.currentRow()
        return self.events[row]['sample'] if 0 <= row < len(self.events) else None

    def _select_row(self, row):
        if 0 <= row < len(self.events):
            if self.table.currentRow() != row:
                self.table.selectRow(row)
            else:
                self._select()
            self.table.scrollToItem(self.table.item(row, 0))

    def _navigate(self, direction):
        if self._suggest_worker is not None or not self.events:
            return
        current = self.table.currentRow()
        row = (0 if direction > 0 else len(self.events)-1) if current < 0 else current+direction
        self._select_row(max(0, min(len(self.events)-1, row)))

    def _nudge(self, amount):
        self.time.setValue(self.time.value()+amount)

    def _choose_string(self, number):
        self.string.setCurrentIndex(self.string.findData(number))
        self.fret.setFocus()
        self.fret.selectAll()

    def _auto_listen_selected(self):
        if (self.isVisible() and self.auto_listen.isChecked() and self.table.currentRow() >= 0
                and self._suggest_worker is None):
            self._listen()

    def _state(self) -> LabelState:
        return copy.deepcopy(dict(events=self.events, suggestion_runs=self.suggestion_runs,
            no_notes=self.no_notes.isChecked(), verified=self.verified.isChecked(),
            partition=self.partition.currentData()))

    def _record_edit(self, *, invalidate=True, previous_selection=None):
        if invalidate:
            self.verified.blockSignals(True)
            self.verified.setChecked(False)
            self.verified.blockSignals(False)
        now = self._state()
        self.dirty = self.history.record(now, previous_selection)
        self._recovery_timer.start()
        self._sync_actions()

    def _restore(self, snapshot):
        state, selected = snapshot
        self._stop_preview()
        self.events = copy.deepcopy(state['events'])
        self.suggestion_runs = copy.deepcopy(state['suggestion_runs'])
        for widget, value in ((self.no_notes, state['no_notes']), (self.verified, state['verified'])):
            widget.blockSignals(True)
            widget.setChecked(value)
            widget.blockSignals(False)
        self.partition.blockSignals(True)
        self.partition.setCurrentIndex(self.partition.findData(state['partition']))
        self.partition.blockSignals(False)
        self.dirty = self.history.restored(self._state())
        self._recovery_timer.start()
        self._refresh(selected)

    def _undo(self):
        if self._suggest_worker is None:
            snapshot = self.history.undo(self._state(), self._selected_sample())
            if snapshot is not None:
                self._restore(snapshot)
                self.status.setText('Undid the last label change. Save labels to keep this version.')

    def _redo(self):
        if self._suggest_worker is None:
            snapshot = self.history.redo(self._state(), self._selected_sample())
            if snapshot is not None:
                self._restore(snapshot)
                self.status.setText('Redid the label change. Save labels to keep this version.')

    def _sync_actions(self):
        busy = self._suggest_worker is not None
        row = self.table.currentRow()
        selected = 0 <= row < len(self.events)
        for button in self.edit_buttons[1:]:
            button.setEnabled(not busy and selected)
        self.edit_buttons[0].setEnabled(not busy)
        self.undo_btn.setEnabled(not busy and self.history.can_undo)
        self.redo_btn.setEnabled(not busy and self.history.can_redo)
        self.previous_btn.setEnabled(not busy and bool(self.events) and row != 0)
        self.next_btn.setEnabled(not busy and bool(self.events) and row < len(self.events)-1)
        self.next_uncertain_btn.setEnabled(not busy and any(e['uncertain'] for e in self.events))
        self._sync_trim()

    def _auto_detect(self):
        if not self._closed and self.isVisible():
            self._suggest()

    def _suggest(self):
        if self._suggest_worker is not None:
            self._suggest_worker.requestInterruption()
            self.suggest_btn.setEnabled(False)
            self.status.setText("Stopping pluck detection…")
            return
        self._close_after_suggestions = False
        worker = SuggestionWorker(self.audio, self.sr, self, profile=self.suggestion_profile)
        self._suggest_worker = worker
        worker.ready.connect(self._suggestions_ready)
        worker.failed.connect(self._suggestions_failed)
        worker.progress.connect(self.suggest_progress.setValue)
        worker.finished.connect(self._suggestions_finished)
        self._suggest_controls(True)
        self.status.setText("Finding likely plucks… You can cancel; existing labels will be kept.")
        worker.start()

    def _suggest_controls(self, busy):
        self.suggest_btn.setEnabled(True)
        self.suggest_btn.setText("Cancel detection" if busy else "Suggest plucks")
        self.suggest_progress.setVisible(busy)
        if busy:
            self.suggest_progress.setValue(0)
        for widget in [self.table, self.partition, self.no_notes, self.verified,
                       self.tab_scroll, self.save_btn, self.time, self.string, self.fret, self.uncertain,
                       *self.nudge_buttons, *self.edit_buttons]:
            widget.setEnabled(not busy)
        self._sync_actions()

    @Slot(object)
    def _suggestions_ready(self, result):
        if self._closed or self._close_after_suggestions or (self._suggest_worker is not None
                and self._suggest_worker.isInterruptionRequested()):
            return
        merged, added = merge_suggestions(self.events, result["events"], self.sr)
        if self._replace(merged, suggestion_runs=self.suggestion_runs + [result['run']]):
            self.status.setText(f"Added {added} suggestions; kept existing labels. Check each orange marker, "
                               "correct the time/string/fret and Confirm + next. Add any missed plucks.")
            self._next_uncertain()

    @Slot(str)
    def _suggestions_failed(self, message):
        if self._closed or self._close_after_suggestions:
            return
        self.status.setText("Could not suggest plucks. Your labels are unchanged; you can still add plucks manually.")
        QMessageBox.warning(self, "Could not suggest plucks", message)

    @Slot()
    def _suggestions_finished(self):
        worker = self._suggest_worker
        if worker is None:
            return
        worker.wait()
        cancelled = worker.isInterruptionRequested()
        self._suggest_worker = None
        worker.deleteLater()
        self._suggest_controls(False)
        if self._close_after_suggestions:
            self.reject()
        elif cancelled:
            self.status.setText("Detection cancelled. Existing labels are unchanged.")
        elif self.auto_listen.isChecked():
            self._auto_listen_timer.start(0)

    def _click(self, event, plot):
        if event.button() == Qt.LeftButton and plot.plotItem.vb.sceneBoundingRect().contains(event.scenePos()):
            previous_range = plot.viewRange()[0]
            clicked = plot.plotItem.vb.mapSceneToView(event.scenePos()).x()
            if plot is self.overview and self.events:
                row = min(range(len(self.events)), key=lambda i: abs(self.events[i]["sample"] / self.sr - clicked))
                if abs(self.events[row]["sample"] / self.sr - clicked) <= 8 * plot.plotItem.vb.viewPixelSize()[0]:
                    self.table.selectRow(row)
                    self._select()
                    return
            self.time.setValue(clicked)
            if plot is self.detail:
                plot.setXRange(*previous_range, padding=0)

    def _preview_bounds(self):
        sample = round(self.time.value() * self.sr)
        lo = max(0, sample - round(self.listen_before.value() * self.sr))
        hi = min(len(self.audio), sample + round(self.listen_after.value() * self.sr))
        return lo, hi

    def _show_cursor(self, *_):
        self._stop_preview()
        sample = round(self.time.value() * self.sr)
        for cursor in self.cursors:
            cursor.setPos(sample / self.sr)
        lo, hi = self._preview_bounds()
        self.listen_region.setRegion((lo / self.sr, hi / self.sr))
        self.listen_btn.setEnabled(hi > lo)
        duration = (hi-lo) / self.sr
        self.listen_range.setText(f"{lo/self.sr:.3f}–{hi/self.sr:.3f} s · {duration:.3f} s total · "
                                 f"{duration/self.listen_speed.currentData():.3f} s playback"
                                  if hi > lo else "Choose time before or after the cursor to listen.")
        if hi <= lo:
            # Keep a useful close-up even when the listening selection is empty.
            lo, hi = max(0, sample - round(.15*self.sr)), min(len(self.audio), sample + round(.45*self.sr))
        self.detail_curve.setData(np.arange(lo, hi) / self.sr, self.audio[lo:hi])
        self.detail.setXRange(lo / self.sr, hi / self.sr, padding=0)

    def _listen(self):
        annotation_preview.listen(self, AudioPreview)

    def _update_preview(self):
        annotation_preview.update_preview(self)

    def _stop_preview(self, *, hide=True):
        annotation_preview.stop_preview(self, hide=hide)

    def _changed(self, *_):
        self._record_edit(previous_selection=self._selected_sample())

    def _verification_changed(self, *_):
        self._record_edit(invalidate=False, previous_selection=self._selected_sample())

    def _entry(self):
        self.time.interpretText()
        self.fret.interpretText()
        return dict(sample=round(self.time.value() * self.sr), string=self.string.currentData(),
                    fret=self.fret.value() if self.fret.value() >= 0 else None,
                    uncertain=self.uncertain.isChecked())

    def _replace(self, events, selected_sample=None, *, suggestion_runs=None):
        if self._suggest_worker is not None and self._suggest_worker.isInterruptionRequested():
            return False
        events = sorted(events, key=lambda e: e["sample"])
        try:
            validate_labels(dict(format=FORMAT, **self.identity, status="draft", events=events), self.identity)
        except ValueError as exc:
            QMessageBox.warning(self, "Check this label", str(exc))
            return False
        previous_selection = self._selected_sample()
        if selected_sample is None and previous_selection is not None:
            selected_sample = previous_selection
        self.events = events
        if suggestion_runs is not None:
            self.suggestion_runs = copy.deepcopy(suggestion_runs)
        self.no_notes.blockSignals(True)
        self.no_notes.setChecked(False)
        self.no_notes.blockSignals(False)
        self._record_edit(previous_selection=previous_selection)
        self._refresh(selected_sample)
        return True

    def _add(self):
        entry = self._entry()
        self._replace(self.events + [entry], entry['sample'])

    def _update(self):
        row = self.table.currentRow()
        if row >= 0:
            events = list(self.events)
            entry = self._entry()
            events[row] = dict(events[row], **entry)
            self._replace(events, entry['sample'])

    def _confirm(self):
        row = self.table.currentRow()
        if row >= 0:
            events = list(self.events)
            entry = self._entry()
            entry["uncertain"] = False
            events[row] = dict(events[row], **entry)
            if self._replace(events, entry['sample']):
                self.uncertain.setChecked(False)
                self._next_uncertain()

    def _next_uncertain(self):
        pending = [i for i, e in enumerate(self.events) if e["uncertain"]]
        if pending:
            current = self.table.currentRow()
            row = next((i for i in pending if i > current), pending[0])
            self.table.selectRow(row)
        elif self.events:
            self.status.setText("All labels checked. Check for missed or extra plucks across the whole take, then save verified labels.")

    def _remove(self):
        row = self.table.currentRow()
        if row >= 0:
            events = self.events[:row] + self.events[row + 1:]
            selected = events[min(row, len(events)-1)]['sample'] if events else None
            self._replace(events, selected)

    def _select(self):
        row = self.table.currentRow()
        if row >= 0:
            self._stop_preview()
            event = self.events[row]
            self.time.setValue(event["sample"] / self.sr)
            self.string.setCurrentIndex(self.string.findData(event["string"]))
            self.fret.setValue(event["fret"] if event["fret"] is not None else -1)
            self.uncertain.setChecked(event["uncertain"])
            self.tab_preview.set_current(row)
            rect = self.tab_preview.note_rect(row)
            self.tab_scroll.ensureVisible(round(rect.center().x()), round(rect.center().y()), 20, 65)
            if self.auto_listen.isChecked():
                self._auto_listen_timer.start(0)
        else:
            self.tab_preview.set_current(-1)
        self._sync_actions()

    def _refresh(self, selected_sample=None):
        if selected_sample is None:
            selected_sample = self._selected_sample()
        self.table.blockSignals(True)
        self.table.clearSelection()
        self.table.setCurrentCell(-1, -1)
        self.table.setRowCount(len(self.events))
        for row, event in enumerate(self.events):
            pitch = (note_name(OPEN_MIDI[6-event['string']]+event['fret'])
                     if event['string'] is not None and event['fret'] is not None else '—')
            for col, text in enumerate([f"{event['sample']/self.sr:.6f}",
                    str(event["string"]) if event["string"] is not None else "Choose…",
                    str(event["fret"]) if event["fret"] is not None else "Choose…",
                    pitch, "Check" if event["uncertain"] else "Checked"]):
                item = QTableWidgetItem(text)
                if col not in (1, 2):
                    item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                item.setToolTip('Needs review — check time, string and fret, then Confirm + next.'
                                if col == 4 and event['uncertain'] else text)
                item.setTextAlignment(Qt.AlignCenter)
                if col == 4:
                    item.setForeground(QColor('#fb923c' if event['uncertain'] else '#4ade80'))
                self.table.setItem(row, col, item)
        selected_row = next((i for i, e in enumerate(self.events) if e['sample'] == selected_sample), -1)
        if selected_row >= 0:
            self.table.selectRow(selected_row)
        self.table.blockSignals(False)
        self.tab_preview.set_labels(self.events, self.sr, selected_row)
        # Removing/reordering a row can keep its index selected. Refresh the
        # controls too so Confirm never uses values from the previous row.
        self._select()
        pending = sum(e["uncertain"] for e in self.events)
        self.review_count.setText(f"{len(self.events)} plucks · {len(self.events)-pending} checked · {pending} need review")
        for plot, mark in self._marks:
            plot.removeItem(mark)
        self._marks.clear()
        for event in self.events:
            for plot in (self.overview, self.detail):
                mark = pg.InfiniteLine(event["sample"] / self.sr,
                    pen=pg.mkPen("#fb923c" if event["uncertain"] else "#4ade80"))
                plot.addItem(mark)
                self._marks.append((plot, mark))
        self._sync_actions()

    def _save(self):
        if self._suggest_worker is not None:
            return False
        try:
            payload = save_labels(self.audio_path, self.events, self.verified.isChecked(),
                self.no_notes.isChecked(), self.identity["waveform_sha256"], self.partition.currentData(),
                suggestion_runs=self.suggestion_runs, trim_source=self.trim_source,
                expected_revision=self._label_revision)
        except (OSError, ValueError, RuntimeError) as exc:
            self._flush_recovery()
            QMessageBox.warning(self, "Could not save labels", str(exc))
            return False
        self.dirty = False
        self._label_revision = label_revision(payload)
        self.recovery.base_revision = self._label_revision
        self._recovery_timer.stop()
        self._discard_recovery()
        self.history.mark_saved(self._state())
        self.status.setText(f"Saved {len(self.events)} labels ({payload['status']}) in {self.audio_path.parent.name}")
        return True

    def _flush_recovery(self):
        self._recovery_timer.stop()
        try:
            if self.dirty:
                self.recovery.save(self._state())
            else:
                self.recovery.discard()
        except OSError:
            logging.exception('Could not write label recovery draft')
            self.status.setText('Recovery draft could not be saved. Use Save labels before closing.')

    def _discard_recovery(self):
        try:
            self.recovery.discard()
        except OSError:
            logging.exception('Could not remove this window\'s recovery draft')

    def _recover_draft(self):
        drafts = self.recovery.available()
        choices = [f"{p['saved_at']} · {len(p['state']['events'])} plucks · {path.stem[:8]}"
                   for path, p in drafts]
        if not choices or self._suggest_worker is not None:
            return
        choice, accepted = QInputDialog.getItem(self, 'Recover label draft',
            'Load a recovery draft as unverified edits (Undo is available):', choices, 0, False)
        if accepted:
            state = copy.deepcopy(drafts[choices.index(choice)][1]['state'])
            state['verified'] = False
            previous, selected = self._state(), self._selected_sample()
            self._restore((state, None))
            self.history.last = previous
            self.dirty = self.history.record(self._state(), selected)
            self._recovery_timer.start()
            self.status.setText('Recovered draft. Check it against the current saved labels before saving.')

    def reject(self):
        # QDialog Escape, the window close button and Close all pass through here.
        if self._closed:
            super().reject()
            return
        self._stop_preview()
        if self._suggest_worker is not None:
            self._close_after_suggestions = True
            self._suggest()
            return
        if self.dirty:
            answer = QMessageBox.question(self, "Save attack labels?", "Save your label changes before closing?",
                QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel, QMessageBox.Save)
            if answer == QMessageBox.Cancel or (answer == QMessageBox.Save and not self._save()):
                return
            if answer == QMessageBox.Discard:
                self.dirty = False
                self._discard_recovery()
        self.shutdown()
        super().reject()

    def shutdown(self):
        if self._closed:
            return
        self._closed = True
        self._flush_recovery()
        disconnect(self._quit_connection)
        self._stop_preview()
        worker, self._suggest_worker = self._suggest_worker, None
        if worker is not None:
            worker.requestInterruption()
            worker.wait()
            worker.deleteLater()
        close_plot_widgets(self)
