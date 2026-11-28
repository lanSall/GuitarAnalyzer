"""Review editable attack suggestions, or label manually, against saved audio."""
from pathlib import Path
import copy

import numpy as np
import pyqtgraph as pg
import soundfile as sf
from PySide6.QtCore import QEvent, Qt, QThread, QTimer, Signal, Slot
from PySide6.QtGui import QColor, QIntValidator, QKeySequence, QShortcut
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDoubleSpinBox,
    QHBoxLayout, QHeaderView, QLabel, QMessageBox, QPushButton, QSpinBox,
    QLineEdit, QProgressBar, QScrollArea, QSplitter, QStyledItemDelegate,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from .annotations import FORMAT, audio_identity, load_labels, save_labels, validate_labels
from .analyzer_options import DEFAULT_ANALYZER
from .pluck_suggestions import suggest_plucks, merge_suggestions
from .audio_preview import AudioPreview
from .label_tab import LabelTab
from .guitar import OPEN_MIDI, note_name
from .trimming import save_trimmed_review


class PositionCellDelegate(QStyledItemDelegate):
    editing_started = Signal()
    editing_finished = Signal()

    def __init__(self, apply_value, parent):
        super().__init__(parent)
        self.apply_value = apply_value
        self.closeEditor.connect(lambda *_: self.editing_finished.emit())

    def createEditor(self, parent, option, index):
        editor = QLineEdit(parent)
        minimum, maximum = (1, 6) if index.column() == 1 else (0, 19)
        editor.setValidator(QIntValidator(minimum, maximum, editor))
        self.editing_started.emit()
        return editor

    def setEditorData(self, editor, index):
        value = index.data(Qt.EditRole)
        editor.setText(str(value) if str(value).isdigit() else '')
        editor.selectAll()

    def setModelData(self, editor, model, index):
        if editor.hasAcceptableInput():
            self.apply_value(index.row(), index.column(), int(editor.text()))


class TrimTimeBox(QDoubleSpinBox):
    def event(self, event):
        # Enter commits a trim boundary; it must not confirm a pluck label.
        if event.type() == QEvent.ShortcutOverride and event.key() in (Qt.Key_Return, Qt.Key_Enter):
            event.accept()
            return True
        return super().event(event)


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
        self.audio_path = Path(audio_path)
        self.identity = audio_identity(self.audio_path)
        self.audio, self.sr = sf.read(self.audio_path, dtype="float32")
        saved = load_labels(self.audio_path)
        self.events = (saved or {}).get("events", [])
        self.suggestion_runs = (saved or {}).get("suggestion_runs", [])
        self.trim_source = (saved or {}).get("trim_source")
        self._auto_suggest = auto_suggest and saved is None
        self.suggestion_profile = suggestion_profile
        self._suggest_worker = None
        self._close_after_suggestions = False
        self.dirty = False
        self._undo_stack = []
        self._redo_stack = []
        self._last_state = self._saved_state = None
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
        self.setWindowTitle("Label actual plucks — " + self.audio_path.parent.name)
        self.resize(1280, 900)
        v = QVBoxLayout(self)
        v.setSpacing(5)
        intro = QLabel("Choose a pluck in the tab, table or overview. Refine the yellow attack time, check string/fret, "
                       "then Confirm + next. Orange = needs review; green = checked.")
        intro.setWordWrap(True)
        v.addWidget(intro)
        if test_notes:
            chart = QLabel("Your recording notes: " + test_notes)
            chart.setWordWrap(True)
            v.addWidget(chart)
        suggestions = QHBoxLayout()
        self.suggest_btn = QPushButton("Suggest plucks")
        self.suggest_btn.setToolTip("Find likely attacks with the always-listening model. Existing labels are kept.")
        self.suggest_btn.clicked.connect(self._suggest)
        suggestions.addWidget(self.suggest_btn)
        self.suggest_progress = QProgressBar()
        self.suggest_progress.setRange(0, 100)
        self.suggest_progress.hide()
        suggestions.addWidget(self.suggest_progress)
        self.review_count = QLabel()
        suggestions.addWidget(self.review_count, 1)
        self.previous_btn = QPushButton("Previous (J)")
        self.previous_btn.clicked.connect(lambda: self._navigate(-1))
        suggestions.addWidget(self.previous_btn)
        self.next_btn = QPushButton("Next (K)")
        self.next_btn.clicked.connect(lambda: self._navigate(1))
        suggestions.addWidget(self.next_btn)
        next_button = QPushButton("Next to check")
        self.next_uncertain_btn = next_button
        next_button.clicked.connect(self._next_uncertain)
        suggestions.addWidget(next_button)
        v.addLayout(suggestions)
        self.workspace = QSplitter(Qt.Vertical)
        v.addWidget(self.workspace, 1)
        wave_panel = QWidget()
        wave_layout = QVBoxLayout(wave_panel)
        wave_layout.setContentsMargins(0, 0, 0, 0)
        wave_layout.setSpacing(5)
        self.workspace.addWidget(wave_panel)
        self.overview = pg.PlotWidget(title="Whole recording — click to choose an attack")
        self.overview.setMinimumHeight(85)
        self.overview.setMaximumHeight(125)
        self.overview_curve = self.overview.plot(pen="#38bdf8")
        self._update_overview()
        self.listen_region = pg.LinearRegionItem(movable=False,
            brush=(250, 204, 21, 30), pen=pg.mkPen("#a16207"))
        self.listen_region.setZValue(-5)
        self.overview.addItem(self.listen_region)
        self.trim_region = pg.LinearRegionItem((0, len(self.audio)/self.sr),
            bounds=(0, len(self.audio)/self.sr), brush=(167, 139, 250, 35),
            pen=pg.mkPen('#a78bfa', width=2))
        self.trim_region.setZValue(15)
        self.trim_region.hide()
        self.overview.addItem(self.trim_region)
        self.detail = pg.PlotWidget(title="Close-up — yellow = attack time; pink = audio playback")
        self.detail.setMinimumHeight(130)
        self.detail.setMaximumHeight(190)
        self.detail_curve = self.detail.plot(pen="#38bdf8")
        self.detail_curve.setDownsampling(auto=True, method="peak")
        self.detail_curve.setClipToView(True)
        self.cursors = []
        self.playheads = []
        for plot in (self.overview, self.detail):
            plot.setBackground("#000000")
            plot.setLabel("bottom", "Recording time", units="s")
            plot.setMouseEnabled(x=True, y=False)
            cursor = pg.InfiniteLine(pos=0, pen=pg.mkPen("#facc15", width=2))
            plot.addItem(cursor)
            self.cursors.append(cursor)
            playhead = pg.InfiniteLine(pos=0, movable=False,
                pen=pg.mkPen("#f472b6", width=2),
                **(dict(label="Playback", labelOpts={"position": .9, "color": "#f472b6"})
                   if plot is self.detail else {}))
            playhead.setZValue(30)
            playhead.hide()
            plot.addItem(playhead)
            self.playheads.append(playhead)
            plot.scene().sigMouseClicked.connect(lambda event, plot=plot: self._click(event, plot))
            wave_layout.addWidget(plot)
        controls = QHBoxLayout()
        self.time = QDoubleSpinBox()
        self.time.setDecimals(6)
        self.time.setRange(0, (len(self.audio) - 1) / self.sr)
        self.time.setSingleStep(.001)
        self.time.setSuffix(" s")
        self.time.setMaximumWidth(140)
        self.time.valueChanged.connect(self._show_cursor)
        self.string = QComboBox()
        self.string.setToolTip('Alt+1–6 selects a string and focuses the fret. Type the fret, then Enter to confirm.')
        self.string.addItem("Choose string…", None)
        for number, name in [(1, "high E"), (2, "B"), (3, "G"), (4, "D"), (5, "A"), (6, "low E")]:
            self.string.addItem(f"{number} — {name}", number)
        self.fret = QSpinBox()
        self.fret.setRange(-1, 19)
        self.fret.setSpecialValueText("Choose fret…")
        self.fret.setValue(0)
        self.uncertain = QCheckBox("Uncertain")
        controls.addWidget(QLabel("Attack time"))
        controls.addWidget(self.time)
        self.nudge_buttons = []
        for amount in (-.01, -.001, .001, .01):
            button = QPushButton(f"{amount*1000:+.0f} ms")
            button.setMaximumWidth(62)
            button.setToolTip('Move the yellow cursor only. Update or Confirm applies it to the selected label.')
            button.clicked.connect(lambda checked=False, amount=amount: self._nudge(amount))
            controls.addWidget(button)
            self.nudge_buttons.append(button)
        controls.addWidget(self.uncertain)
        controls.addStretch()
        self.trim_btn = QPushButton('Trim audio…')
        self.trim_btn.setCheckable(True)
        self.trim_btn.setToolTip('Choose a range to keep and save it with its labels as a new recording.')
        controls.addWidget(self.trim_btn)
        wave_layout.addLayout(controls)
        listening = QHBoxLayout()
        self.listen_before = QDoubleSpinBox()
        self.listen_after = QDoubleSpinBox()
        for box, default in ((self.listen_before, .15), (self.listen_after, .45)):
            box.setDecimals(2)
            box.setRange(0, max(600., len(self.audio) / self.sr))
            box.setSingleStep(.1)
            box.setSuffix(" s")
            box.setMaximumWidth(120)
            box.setValue(default)
            box.setToolTip("Choose how much audio to include. The range stops at the recording's edges.")
        self.listen_btn = QPushButton("Listen around cursor")
        self.listen_btn.clicked.connect(self._listen)
        self.listen_speed = QComboBox()
        for text, speed in (("¼×", .25), ("½×", .5), ("¾×", .75), ("1×", 1.)):
            self.listen_speed.addItem(text, speed)
        self.listen_speed.setCurrentIndex(3)
        self.listen_speed.setToolTip("Slow playback lowers the pitch, like slowing tape. "
                                    "The waveform and label times stay in original recording seconds.")
        self.listen_range = QLabel()
        self.listen_range.setWordWrap(True)
        self.loop_listen = QCheckBox("Repeat section")
        self.loop_listen.setToolTip('Repeat this listening section until you stop or choose another pluck.')
        self.auto_listen = QCheckBox("Listen on selection")
        self.auto_listen.setToolTip('Automatically listen when you select a label, including after Confirm + next.')
        for w in (QLabel("Before cursor"), self.listen_before, QLabel("After cursor"),
                  self.listen_after, self.listen_btn, QLabel("Speed"), self.listen_speed,
                  self.loop_listen, self.auto_listen):
            listening.addWidget(w)
        listening.addStretch()
        wave_layout.addLayout(listening)
        wave_layout.addWidget(self.listen_range)
        self.listen_before.valueChanged.connect(self._show_cursor)
        self.listen_after.valueChanged.connect(self._show_cursor)
        self.listen_speed.currentIndexChanged.connect(self._show_cursor)
        self.trim_panel = QWidget()
        trim_layout = QHBoxLayout(self.trim_panel)
        trim_layout.setContentsMargins(0, 0, 0, 0)
        self.trim_start, self.trim_end = TrimTimeBox(), TrimTimeBox()
        for box in (self.trim_start, self.trim_end):
            box.setDecimals(6)
            box.setRange(0, len(self.audio)/self.sr)
            box.setSingleStep(.01)
            box.setSuffix(' s')
            box.setKeyboardTracking(False)
            box.setMaximumWidth(140)
            box.valueChanged.connect(self._trim_fields_changed)
        self.trim_end.setValue(len(self.audio)/self.sr)
        self.trim_start_btn = QPushButton('Start at cursor')
        self.trim_end_btn = QPushButton('End at cursor')
        self.trim_start_btn.clicked.connect(lambda: self.trim_start.setValue(self.time.value()))
        self.trim_end_btn.clicked.connect(lambda: self.trim_end.setValue(self.time.value()))
        self.trim_reset_btn = QPushButton('Reset')
        self.trim_reset_btn.clicked.connect(lambda: self._set_trim_range(0, len(self.audio)))
        self.trim_save_btn = QPushButton('Save trimmed copy')
        self.trim_save_btn.clicked.connect(self._save_trimmed_copy)
        for widget in (QLabel('Keep from'), self.trim_start, QLabel('to'), self.trim_end,
                       self.trim_start_btn, self.trim_end_btn, self.trim_reset_btn, self.trim_save_btn):
            trim_layout.addWidget(widget)
        trim_layout.addStretch()
        wave_layout.addWidget(self.trim_panel)
        self.trim_panel.hide()
        self.trim_btn.toggled.connect(self._toggle_trim)
        self.trim_region.sigRegionChanged.connect(self._trim_region_changed)
        label_panel = QWidget()
        label_layout = QVBoxLayout(label_panel)
        label_layout.setContentsMargins(0, 0, 0, 0)
        label_layout.setSpacing(5)
        self.workspace.addWidget(label_panel)
        actions = QHBoxLayout()
        self.edit_buttons = []
        for text, action in [("Add pluck", self._add), ("Update selected", self._update),
                             ("Confirm + next (Enter)", self._confirm), ("Remove selected", self._remove)]:
            button = QPushButton(text)
            button.clicked.connect(action)
            actions.addWidget(button)
            self.edit_buttons.append(button)
        self.undo_btn = QPushButton("Undo")
        self.undo_btn.setToolTip('Undo the last label or verification change (Ctrl+Z).')
        self.undo_btn.clicked.connect(self._undo)
        self.redo_btn = QPushButton("Redo")
        self.redo_btn.setToolTip('Redo a label change (Ctrl+Shift+Z or Ctrl+Y).')
        self.redo_btn.clicked.connect(self._redo)
        actions.addWidget(self.undo_btn)
        actions.addWidget(self.redo_btn)
        actions.addStretch()
        label_layout.addLayout(actions)
        self.labels_splitter = QSplitter(Qt.Horizontal)
        label_layout.addWidget(self.labels_splitter, 1)
        tab_panel = QWidget()
        tab_layout = QVBoxLayout(tab_panel)
        tab_layout.setContentsMargins(0, 0, 0, 0)
        title = QLabel('Your labels — tablature  ·  click a pluck to select it')
        tab_layout.addWidget(title)
        self.tab_scroll = QScrollArea()
        self.tab_scroll.setWidgetResizable(True)
        self.tab_preview = LabelTab()
        self.tab_scroll.setMinimumHeight(self.tab_preview.row_height+6)
        self.tab_preview.selected.connect(self._select_row)
        self.tab_scroll.setWidget(self.tab_preview)
        tab_layout.addWidget(self.tab_scroll, 1)
        self.labels_splitter.addWidget(tab_panel)
        table_panel = QWidget()
        table_layout = QVBoxLayout(table_panel)
        table_layout.setContentsMargins(0, 0, 0, 0)
        table_controls = QHBoxLayout()
        for widget in (QLabel("String"), self.string, QLabel("Fret"), self.fret):
            table_controls.addWidget(widget)
        table_controls.addStretch()
        table_layout.addLayout(table_controls)
        self.table = QTableWidget(0, 5)
        self.table.setMinimumSize(365, 140)
        self.table.setHorizontalHeaderLabels(["Time (s)", "String", "Fret", "Note", "Review"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.SingleSelection)
        self.table.setEditTriggers(QTableWidget.DoubleClicked | QTableWidget.EditKeyPressed |
                                   QTableWidget.AnyKeyPressed)
        delegate = PositionCellDelegate(self._edit_position_cell, self.table)
        delegate.editing_started.connect(lambda: self._table_editing(True))
        delegate.editing_finished.connect(lambda: self._table_editing(False))
        self.table.setItemDelegateForColumn(1, delegate)
        self.table.setItemDelegateForColumn(2, delegate)
        self.table.cellClicked.connect(self._open_position_cell)
        self.table.itemSelectionChanged.connect(self._select)
        table_layout.addWidget(self.table, 1)
        self.labels_splitter.addWidget(table_panel)
        self.labels_splitter.setSizes([720, 430])
        self.labels_splitter.setStretchFactor(0, 3)
        self.labels_splitter.setStretchFactor(1, 2)
        self.workspace.setSizes([420, 250])
        self.workspace.setChildrenCollapsible(False)
        self.labels_splitter.setChildrenCollapsible(False)
        role = QHBoxLayout()
        role.addWidget(QLabel("Use this recording for"))
        self.partition = QComboBox()
        self.partition.addItem("Development — use while improving detection", "development")
        self.partition.addItem("Holdout — reserve for a later final check", "holdout")
        self.partition.setCurrentIndex(self.partition.findData((saved or {}).get("partition", "development")))
        role.addWidget(self.partition, 1)
        role.addWidget(QLabel("Previously analyzed takes belong in Development."))
        v.addLayout(role)
        self.no_notes = QCheckBox("No notes were played in this recording (silence / handling only)")
        self.no_notes.setChecked((saved or {}).get("no_notes", False))
        self.no_notes.toggled.connect(self._changed)
        v.addWidget(self.no_notes)
        self.verified = QCheckBox("I checked the entire recording, every attack time, string and fret")
        self.verified.setChecked((saved or {}).get("status") == "verified")
        self.verified.toggled.connect(self._verification_changed)
        self.partition.currentIndexChanged.connect(self._changed)
        v.addWidget(self.verified)
        footer = QHBoxLayout()
        self.status = QLabel("Save a draft while working. Only fully checked labels enter the benchmark.")
        self.status.setWordWrap(True)
        footer.addWidget(self.status, 1)
        save = QPushButton("Save labels")
        self.save_btn = save
        save.clicked.connect(self._save)
        footer.addWidget(save)
        shortcuts = QPushButton("Shortcuts")
        shortcuts.clicked.connect(self._shortcut_help)
        footer.addWidget(shortcuts)
        close = QPushButton("Close")
        close.clicked.connect(self.close)
        footer.addWidget(close)
        v.addLayout(footer)
        self._install_shortcuts()
        for button in self.findChildren(QPushButton):
            button.setAutoDefault(False)
        self._saved_state = self._state()
        self._last_state = copy.deepcopy(self._saved_state)
        self._refresh()
        if self.events:
            self._select_row(next((i for i, e in enumerate(self.events) if e['uncertain']), 0))
        self._show_cursor()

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
        saved = load_labels(path)
        self.audio_path, self.identity, self.audio, self.sr = Path(path), identity, audio, sr
        self.events, self.suggestion_runs = saved['events'], saved.get('suggestion_runs', [])
        self.trim_source = saved['trim_source']
        self.setWindowTitle('Label actual plucks — ' + self.audio_path.parent.name)
        for widget, value in ((self.verified, False), (self.no_notes, saved['no_notes'])):
            widget.blockSignals(True)
            widget.setChecked(value)
            widget.blockSignals(False)
        self._undo_stack.clear()
        self._redo_stack.clear()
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
        self._saved_state = self._state()
        self._last_state = copy.deepcopy(self._saved_state)
        self.dirty = False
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

    def _state(self):
        return copy.deepcopy(dict(events=self.events, suggestion_runs=self.suggestion_runs,
            no_notes=self.no_notes.isChecked(), verified=self.verified.isChecked(),
            partition=self.partition.currentData()))

    def _record_edit(self, *, invalidate=True, previous_selection=None):
        if invalidate:
            self.verified.blockSignals(True)
            self.verified.setChecked(False)
            self.verified.blockSignals(False)
        now = self._state()
        if self._last_state is not None and now != self._last_state:
            self._undo_stack.append((copy.deepcopy(self._last_state), previous_selection))
            self._undo_stack = self._undo_stack[-50:]
            self._redo_stack.clear()
        self._last_state = now
        self.dirty = now != self._saved_state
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
        self._last_state = self._state()
        self.dirty = self._last_state != self._saved_state
        self._refresh(selected)

    def _undo(self):
        if self._suggest_worker is None and self._undo_stack:
            self._redo_stack.append((self._state(), self._selected_sample()))
            self._restore(self._undo_stack.pop())
            self.status.setText('Undid the last label change. Save labels to keep this version.')

    def _redo(self):
        if self._suggest_worker is None and self._redo_stack:
            self._undo_stack.append((self._state(), self._selected_sample()))
            self._restore(self._redo_stack.pop())
            self.status.setText('Redid the label change. Save labels to keep this version.')

    def _sync_actions(self):
        busy = self._suggest_worker is not None
        row = self.table.currentRow()
        selected = 0 <= row < len(self.events)
        for button in self.edit_buttons[1:]:
            button.setEnabled(not busy and selected)
        self.edit_buttons[0].setEnabled(not busy)
        self.undo_btn.setEnabled(not busy and bool(self._undo_stack))
        self.redo_btn.setEnabled(not busy and bool(self._redo_stack))
        self.previous_btn.setEnabled(not busy and bool(self.events) and row != 0)
        self.next_btn.setEnabled(not busy and bool(self.events) and row < len(self.events)-1)
        self.next_uncertain_btn.setEnabled(not busy and any(e['uncertain'] for e in self.events))
        self._sync_trim()

    def _auto_detect(self):
        if self.isVisible():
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
        if self._close_after_suggestions or (self._suggest_worker is not None
                and self._suggest_worker.isInterruptionRequested()):
            return
        merged, added = merge_suggestions(self.events, result["events"], self.sr)
        if self._replace(merged, suggestion_runs=self.suggestion_runs + [result['run']]):
            self.status.setText(f"Added {added} suggestions; kept existing labels. Check each orange marker, "
                               "correct the time/string/fret and Confirm + next. Add any missed plucks.")
            self._next_uncertain()

    @Slot(str)
    def _suggestions_failed(self, message):
        if self._close_after_suggestions:
            return
        self.status.setText("Could not suggest plucks. Your labels are unchanged; you can still add plucks manually.")
        QMessageBox.warning(self, "Could not suggest plucks", message)

    @Slot()
    def _suggestions_finished(self):
        worker = self._suggest_worker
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
        if self._previewing:
            self._stop_preview()
            return
        self._stop_preview()
        try:
            lo, hi = self._preview_bounds()
            if hi <= lo:
                return
            self._preview = AudioPreview(self.audio[lo:hi], self.sr,
                                         speed=self.listen_speed.currentData())
            self._preview.start()
            self._preview_lo = lo
            self._previewing = True
            self.listen_btn.setText("Stop listening")
            for playhead in self.playheads:
                playhead.setPos(lo / self.sr)
                playhead.show()
            self._preview_timer.start()
        except (OSError, RuntimeError) as exc:
            self._stop_preview()
            QMessageBox.warning(self, "Could not play this section", str(exc))

    def _update_preview(self):
        if self._preview is None:
            return
        try:
            position = (self._preview_lo + self._preview.position_samples()) / self.sr
            for playhead in self.playheads:
                playhead.setPos(position)
            if self._preview.finished:
                repeat = self.loop_listen.isChecked()
                self._stop_preview(hide=False)
                if repeat:
                    self._listen()
        except (OSError, RuntimeError) as exc:
            self._stop_preview()
            QMessageBox.warning(self, "Could not play this section", str(exc))

    def _stop_preview(self, *, hide=True):
        self._auto_listen_timer.stop()
        self._preview_timer.stop()
        if self._preview is not None:
            self._preview.close()
            self._preview = None
        self._previewing = False
        if hasattr(self, "listen_btn"):
            self.listen_btn.setText("Listen around cursor")
        if hide:
            for playhead in getattr(self, "playheads", []):
                playhead.hide()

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
                suggestion_runs=self.suggestion_runs, trim_source=self.trim_source)
        except (OSError, ValueError, RuntimeError) as exc:
            QMessageBox.warning(self, "Could not save labels", str(exc))
            return False
        self.dirty = False
        self._saved_state = self._state()
        self._last_state = copy.deepcopy(self._saved_state)
        self.status.setText(f"Saved {len(self.events)} labels ({payload['status']}) in {self.audio_path.parent.name}")
        return True

    def reject(self):
        # QDialog Escape, the window close button and Close all pass through here.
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
        super().reject()
