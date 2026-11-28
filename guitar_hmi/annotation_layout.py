"""Labeler widget construction; edit state and audio belong to the editor."""
from __future__ import annotations
from typing import TYPE_CHECKING

import pyqtgraph as pg
from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtGui import QIntValidator
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QHBoxLayout,
    QHeaderView, QLabel, QLineEdit, QProgressBar, QPushButton, QScrollArea,
    QSpinBox, QSplitter, QStyledItemDelegate, QTableWidget, QVBoxLayout, QWidget)

from .label_tab import LabelTab

if TYPE_CHECKING:
    from .annotation_editor import AnnotationEditor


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


def build_layout(editor: AnnotationEditor, test_notes: str, saved: dict | None) -> None:
    editor.setWindowTitle("Label actual plucks — " + editor.audio_path.parent.name)
    editor.resize(1280, 900)
    layout = QVBoxLayout(editor)
    layout.setSpacing(5)
    _intro(editor, layout, test_notes)
    _suggestions(editor, layout)
    editor.workspace = QSplitter(Qt.Vertical)
    layout.addWidget(editor.workspace, 1)
    wave_layout = _waveforms(editor)
    _attack_controls(editor, wave_layout)
    _listening(editor, wave_layout)
    _trim(editor, wave_layout)
    label_layout = _label_panel(editor)
    _actions(editor, label_layout)
    editor.labels_splitter = QSplitter(Qt.Horizontal)
    label_layout.addWidget(editor.labels_splitter, 1)
    _tab(editor)
    _table(editor)
    editor.labels_splitter.setSizes([720, 430])
    editor.labels_splitter.setStretchFactor(0, 3)
    editor.labels_splitter.setStretchFactor(1, 2)
    editor.workspace.setSizes([420, 250])
    editor.workspace.setChildrenCollapsible(False)
    editor.labels_splitter.setChildrenCollapsible(False)
    _footer(editor, layout, saved)


def _intro(editor: AnnotationEditor, v: QVBoxLayout, test_notes: str) -> None:
    intro = QLabel("Choose a pluck in the tab, table or overview. Refine the yellow attack time, check string/fret, "
                   "then Confirm + next. Orange = needs review; green = checked.")
    intro.setWordWrap(True)
    v.addWidget(intro)
    if test_notes:
        chart = QLabel("Your recording notes: " + test_notes)
        chart.setWordWrap(True)
        v.addWidget(chart)


def _suggestions(editor: AnnotationEditor, v: QVBoxLayout) -> None:
    suggestions = QHBoxLayout()
    editor.suggest_btn = QPushButton("Suggest plucks")
    editor.suggest_btn.setToolTip("Find likely attacks with the always-listening model. Existing labels are kept.")
    editor.suggest_btn.clicked.connect(editor._suggest)
    suggestions.addWidget(editor.suggest_btn)
    editor.suggest_progress = QProgressBar()
    editor.suggest_progress.setRange(0, 100)
    editor.suggest_progress.hide()
    suggestions.addWidget(editor.suggest_progress)
    editor.review_count = QLabel()
    suggestions.addWidget(editor.review_count, 1)
    editor.previous_btn = QPushButton("Previous (J)")
    editor.previous_btn.clicked.connect(lambda: editor._navigate(-1))
    suggestions.addWidget(editor.previous_btn)
    editor.next_btn = QPushButton("Next (K)")
    editor.next_btn.clicked.connect(lambda: editor._navigate(1))
    suggestions.addWidget(editor.next_btn)
    next_button = QPushButton("Next to check")
    editor.next_uncertain_btn = next_button
    next_button.clicked.connect(editor._next_uncertain)
    suggestions.addWidget(next_button)
    v.addLayout(suggestions)


def _waveforms(editor: AnnotationEditor) -> QVBoxLayout:
    wave_panel = QWidget()
    wave_layout = QVBoxLayout(wave_panel)
    wave_layout.setContentsMargins(0, 0, 0, 0)
    wave_layout.setSpacing(5)
    editor.workspace.addWidget(wave_panel)
    editor.overview = pg.PlotWidget(title="Whole recording — click to choose an attack")
    editor.overview.setMinimumHeight(85)
    editor.overview.setMaximumHeight(125)
    editor.overview_curve = editor.overview.plot(pen="#38bdf8")
    editor._update_overview()
    editor.listen_region = pg.LinearRegionItem(movable=False,
        brush=(250, 204, 21, 30), pen=pg.mkPen("#a16207"))
    editor.listen_region.setZValue(-5)
    editor.overview.addItem(editor.listen_region)
    editor.trim_region = pg.LinearRegionItem((0, len(editor.audio)/editor.sr),
        bounds=(0, len(editor.audio)/editor.sr), brush=(167, 139, 250, 35),
        pen=pg.mkPen('#a78bfa', width=2))
    editor.trim_region.setZValue(15)
    editor.trim_region.hide()
    editor.overview.addItem(editor.trim_region)
    editor.detail = pg.PlotWidget(title="Close-up — yellow = attack time; pink = audio playback")
    editor.detail.setMinimumHeight(130)
    editor.detail.setMaximumHeight(190)
    editor.detail_curve = editor.detail.plot(pen="#38bdf8")
    editor.detail_curve.setDownsampling(auto=True, method="peak")
    editor.detail_curve.setClipToView(True)
    editor.cursors = []
    editor.playheads = []
    for plot in (editor.overview, editor.detail):
        plot.setBackground("#000000")
        plot.setLabel("bottom", "Recording time", units="s")
        plot.setMouseEnabled(x=True, y=False)
        cursor = pg.InfiniteLine(pos=0, pen=pg.mkPen("#facc15", width=2))
        plot.addItem(cursor)
        editor.cursors.append(cursor)
        playhead = pg.InfiniteLine(pos=0, movable=False,
            pen=pg.mkPen("#f472b6", width=2),
            **(dict(label="Playback", labelOpts={"position": .9, "color": "#f472b6"})
               if plot is editor.detail else {}))
        playhead.setZValue(30)
        playhead.hide()
        plot.addItem(playhead)
        editor.playheads.append(playhead)
        plot.scene().sigMouseClicked.connect(lambda event, plot=plot: editor._click(event, plot))
        wave_layout.addWidget(plot)
    return wave_layout


def _attack_controls(editor: AnnotationEditor, wave_layout: QVBoxLayout) -> None:
    controls = QHBoxLayout()
    editor.time = QDoubleSpinBox()
    editor.time.setDecimals(6)
    editor.time.setRange(0, (len(editor.audio) - 1) / editor.sr)
    editor.time.setSingleStep(.001)
    editor.time.setSuffix(" s")
    editor.time.setMaximumWidth(140)
    editor.time.valueChanged.connect(editor._show_cursor)
    editor.string = QComboBox()
    editor.string.setToolTip('Alt+1–6 selects a string and focuses the fret. Type the fret, then Enter to confirm.')
    editor.string.addItem("Choose string…", None)
    for number, name in [(1, "high E"), (2, "B"), (3, "G"), (4, "D"), (5, "A"), (6, "low E")]:
        editor.string.addItem(f"{number} — {name}", number)
    editor.fret = QSpinBox()
    editor.fret.setRange(-1, 19)
    editor.fret.setSpecialValueText("Choose fret…")
    editor.fret.setValue(0)
    editor.uncertain = QCheckBox("Uncertain")
    controls.addWidget(QLabel("Attack time"))
    controls.addWidget(editor.time)
    editor.nudge_buttons = []
    for amount in (-.01, -.001, .001, .01):
        button = QPushButton(f"{amount*1000:+.0f} ms")
        button.setMaximumWidth(62)
        button.setToolTip('Move the yellow cursor only. Update or Confirm applies it to the selected label.')
        button.clicked.connect(lambda checked=False, amount=amount: editor._nudge(amount))
        controls.addWidget(button)
        editor.nudge_buttons.append(button)
    controls.addWidget(editor.uncertain)
    controls.addStretch()
    editor.trim_btn = QPushButton('Trim audio…')
    editor.trim_btn.setCheckable(True)
    editor.trim_btn.setToolTip('Choose a range to keep and save it with its labels as a new recording.')
    controls.addWidget(editor.trim_btn)
    wave_layout.addLayout(controls)


def _listening(editor: AnnotationEditor, wave_layout: QVBoxLayout) -> None:
    listening = QHBoxLayout()
    editor.listen_before = QDoubleSpinBox()
    editor.listen_after = QDoubleSpinBox()
    for box, default in ((editor.listen_before, .15), (editor.listen_after, .45)):
        box.setDecimals(2)
        box.setRange(0, max(600., len(editor.audio) / editor.sr))
        box.setSingleStep(.1)
        box.setSuffix(" s")
        box.setMaximumWidth(120)
        box.setValue(default)
        box.setToolTip("Choose how much audio to include. The range stops at the recording's edges.")
    editor.listen_btn = QPushButton("Listen around cursor")
    editor.listen_btn.clicked.connect(editor._listen)
    editor.listen_speed = QComboBox()
    for text, speed in (("¼×", .25), ("½×", .5), ("¾×", .75), ("1×", 1.)):
        editor.listen_speed.addItem(text, speed)
    editor.listen_speed.setCurrentIndex(3)
    editor.listen_speed.setToolTip("Slow playback lowers the pitch, like slowing tape. "
                                "The waveform and label times stay in original recording seconds.")
    editor.listen_range = QLabel()
    editor.listen_range.setWordWrap(True)
    editor.loop_listen = QCheckBox("Repeat section")
    editor.loop_listen.setToolTip('Repeat this listening section until you stop or choose another pluck.')
    editor.auto_listen = QCheckBox("Listen on selection")
    editor.auto_listen.setToolTip('Automatically listen when you select a label, including after Confirm + next.')
    for w in (QLabel("Before cursor"), editor.listen_before, QLabel("After cursor"),
              editor.listen_after, editor.listen_btn, QLabel("Speed"), editor.listen_speed,
              editor.loop_listen, editor.auto_listen):
        listening.addWidget(w)
    listening.addStretch()
    wave_layout.addLayout(listening)
    wave_layout.addWidget(editor.listen_range)
    editor.listen_before.valueChanged.connect(editor._show_cursor)
    editor.listen_after.valueChanged.connect(editor._show_cursor)
    editor.listen_speed.currentIndexChanged.connect(editor._show_cursor)


def _trim(editor: AnnotationEditor, wave_layout: QVBoxLayout) -> None:
    editor.trim_panel = QWidget()
    trim_layout = QHBoxLayout(editor.trim_panel)
    trim_layout.setContentsMargins(0, 0, 0, 0)
    editor.trim_start, editor.trim_end = TrimTimeBox(), TrimTimeBox()
    for box in (editor.trim_start, editor.trim_end):
        box.setDecimals(6)
        box.setRange(0, len(editor.audio)/editor.sr)
        box.setSingleStep(.01)
        box.setSuffix(' s')
        box.setKeyboardTracking(False)
        box.setMaximumWidth(140)
        box.valueChanged.connect(editor._trim_fields_changed)
    editor.trim_end.setValue(len(editor.audio)/editor.sr)
    editor.trim_start_btn = QPushButton('Start at cursor')
    editor.trim_end_btn = QPushButton('End at cursor')
    editor.trim_start_btn.clicked.connect(lambda: editor.trim_start.setValue(editor.time.value()))
    editor.trim_end_btn.clicked.connect(lambda: editor.trim_end.setValue(editor.time.value()))
    editor.trim_reset_btn = QPushButton('Reset')
    editor.trim_reset_btn.clicked.connect(lambda: editor._set_trim_range(0, len(editor.audio)))
    editor.trim_save_btn = QPushButton('Save trimmed copy')
    editor.trim_save_btn.clicked.connect(editor._save_trimmed_copy)
    for widget in (QLabel('Keep from'), editor.trim_start, QLabel('to'), editor.trim_end,
                   editor.trim_start_btn, editor.trim_end_btn, editor.trim_reset_btn, editor.trim_save_btn):
        trim_layout.addWidget(widget)
    trim_layout.addStretch()
    wave_layout.addWidget(editor.trim_panel)
    editor.trim_panel.hide()
    editor.trim_btn.toggled.connect(editor._toggle_trim)
    editor.trim_region.sigRegionChanged.connect(editor._trim_region_changed)


def _label_panel(editor: AnnotationEditor) -> QVBoxLayout:
    label_panel = QWidget()
    label_layout = QVBoxLayout(label_panel)
    label_layout.setContentsMargins(0, 0, 0, 0)
    label_layout.setSpacing(5)
    editor.workspace.addWidget(label_panel)
    return label_layout


def _actions(editor: AnnotationEditor, label_layout: QVBoxLayout) -> None:
    actions = QHBoxLayout()
    editor.edit_buttons = []
    for text, action in [("Add pluck", editor._add), ("Update selected", editor._update),
                         ("Confirm + next (Enter)", editor._confirm), ("Remove selected", editor._remove)]:
        button = QPushButton(text)
        button.clicked.connect(action)
        actions.addWidget(button)
        editor.edit_buttons.append(button)
    editor.undo_btn = QPushButton("Undo")
    editor.undo_btn.setToolTip('Undo the last label or verification change (Ctrl+Z).')
    editor.undo_btn.clicked.connect(editor._undo)
    editor.redo_btn = QPushButton("Redo")
    editor.redo_btn.setToolTip('Redo a label change (Ctrl+Shift+Z or Ctrl+Y).')
    editor.redo_btn.clicked.connect(editor._redo)
    actions.addWidget(editor.undo_btn)
    actions.addWidget(editor.redo_btn)
    actions.addStretch()
    label_layout.addLayout(actions)


def _tab(editor: AnnotationEditor) -> None:
    tab_panel = QWidget()
    tab_layout = QVBoxLayout(tab_panel)
    tab_layout.setContentsMargins(0, 0, 0, 0)
    title = QLabel('Your labels — tablature  ·  click a pluck to select it')
    tab_layout.addWidget(title)
    editor.tab_scroll = QScrollArea()
    editor.tab_scroll.setWidgetResizable(True)
    editor.tab_preview = LabelTab()
    editor.tab_scroll.setMinimumHeight(editor.tab_preview.row_height+6)
    editor.tab_preview.selected.connect(editor._select_row)
    editor.tab_scroll.setWidget(editor.tab_preview)
    tab_layout.addWidget(editor.tab_scroll, 1)
    editor.labels_splitter.addWidget(tab_panel)


def _table(editor: AnnotationEditor) -> None:
    table_panel = QWidget()
    table_layout = QVBoxLayout(table_panel)
    table_layout.setContentsMargins(0, 0, 0, 0)
    table_controls = QHBoxLayout()
    for widget in (QLabel("String"), editor.string, QLabel("Fret"), editor.fret):
        table_controls.addWidget(widget)
    table_controls.addStretch()
    table_layout.addLayout(table_controls)
    editor.table = QTableWidget(0, 5)
    editor.table.setMinimumSize(365, 140)
    editor.table.setHorizontalHeaderLabels(["Time (s)", "String", "Fret", "Note", "Review"])
    editor.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
    editor.table.setSelectionBehavior(QTableWidget.SelectRows)
    editor.table.setSelectionMode(QTableWidget.SingleSelection)
    editor.table.setEditTriggers(QTableWidget.DoubleClicked | QTableWidget.EditKeyPressed |
                               QTableWidget.AnyKeyPressed)
    delegate = PositionCellDelegate(editor._edit_position_cell, editor.table)
    delegate.editing_started.connect(lambda: editor._table_editing(True))
    delegate.editing_finished.connect(lambda: editor._table_editing(False))
    editor.table.setItemDelegateForColumn(1, delegate)
    editor.table.setItemDelegateForColumn(2, delegate)
    editor.table.cellClicked.connect(editor._open_position_cell)
    editor.table.itemSelectionChanged.connect(editor._select)
    table_layout.addWidget(editor.table, 1)
    editor.labels_splitter.addWidget(table_panel)


def _footer(editor: AnnotationEditor, v: QVBoxLayout, saved: dict | None) -> None:
    role = QHBoxLayout()
    role.addWidget(QLabel("Use this recording for"))
    editor.partition = QComboBox()
    editor.partition.addItem("Development — use while improving detection", "development")
    editor.partition.addItem("Holdout — reserve for a later final check", "holdout")
    editor.partition.setCurrentIndex(editor.partition.findData((saved or {}).get("partition", "development")))
    role.addWidget(editor.partition, 1)
    role.addWidget(QLabel("Previously analyzed takes belong in Development."))
    v.addLayout(role)
    editor.no_notes = QCheckBox("No notes were played in this recording (silence / handling only)")
    editor.no_notes.setChecked((saved or {}).get("no_notes", False))
    editor.no_notes.toggled.connect(editor._changed)
    v.addWidget(editor.no_notes)
    editor.verified = QCheckBox("I checked the entire recording, every attack time, string and fret")
    editor.verified.setChecked((saved or {}).get("status") == "verified")
    editor.verified.toggled.connect(editor._verification_changed)
    editor.partition.currentIndexChanged.connect(editor._changed)
    v.addWidget(editor.verified)
    footer = QHBoxLayout()
    editor.status = QLabel("Save a draft while working. Only fully checked labels enter the benchmark.")
    editor.status.setWordWrap(True)
    footer.addWidget(editor.status, 1)
    save = QPushButton("Save labels")
    editor.save_btn = save
    save.clicked.connect(editor._save)
    footer.addWidget(save)
    editor.recover_btn = QPushButton('Recover draft…')
    editor.recover_btn.setToolTip('Load a draft left by another window or an interrupted session. It stays unverified.')
    editor.recover_btn.clicked.connect(editor._recover_draft)
    footer.addWidget(editor.recover_btn)
    shortcuts = QPushButton("Shortcuts")
    shortcuts.clicked.connect(editor._shortcut_help)
    footer.addWidget(shortcuts)
    close = QPushButton("Close")
    close.clicked.connect(editor.close)
    footer.addWidget(close)
    v.addLayout(footer)
