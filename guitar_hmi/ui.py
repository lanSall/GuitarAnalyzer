"""Real-time HMI: fretboard, per-string timeline, scrolling tab beside a dark Verovio score,
spectrum and event log."""
import math
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen, QPixmap, QShortcut, QKeySequence
from PySide6.QtWidgets import (
    QApplication, QAbstractItemView, QAbstractSpinBox, QHeaderView, QLineEdit,
    QMenu, QMessageBox, QTableWidget, QTableWidgetItem, QTabWidget, QTextEdit, QPlainTextEdit,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from .analysis import MODES
from .live_diagnostics import ProcessingStats, prune_detector_history
from .resources import close_plot_widgets, disconnect, on_app_quit
from .guitar import NUM_FRETS, OPEN_MIDI, OPEN_NAMES, midi_to_hz, note_name, string_number

TAB_DIR = Path(__file__).resolve().parents[1] / "tabs"
TAB_COLOR, TAB_REVISED_COLOR = "#e2e8f0", "#38bdf8"

QUALITY_COLORS = {"ringing": "#4ade80", "muted": "#f87171", "buzz": "#fb923c", "idle": "#64748b"}
QUALITY_TEXT = {"ringing": "ringing", "muted": "MUTED", "buzz": "BUZZ", "idle": "idle"}
STRING_COLORS = ["#ef4444", "#f59e0b", "#eab308", "#22c55e", "#3b82f6", "#a855f7"]
GAUGES = [3.4, 2.8, 2.3, 1.8, 1.4, 1.1]
TIMELINE_S = 8.0
HISTORY_S = 120.0
TICK_MS = 16
AXIS_W = 56
SHEET_BARS = 8
SHEET_REFRESH_S = 0.3
ATTACK_FLASH_S = 0.22

STYLE = """
QWidget { background: #0f172a; color: #e2e8f0; font-family: 'Segoe UI'; }
QListWidget { background: #111827; border: 1px solid #1f2937; font-family: Consolas; font-size: 12px; }
QProgressBar { background: #1f2937; border: none; height: 10px; }
QProgressBar::chunk { background: #38bdf8; }
QPushButton, QComboBox { background: #1f2937; border: 1px solid #334155; padding: 4px 8px; }
QPushButton:checked { background: #164e63; border-color: #38bdf8; }
QPushButton:disabled { color: #64748b; }
QSplitter::handle { background: #334155; }
QTabBar::tab { background: #111827; padding: 5px 12px; }
QTabBar::tab:selected { background: #1e293b; color: #38bdf8; }
QTableWidget { background: #111827; gridline-color: #334155; selection-background-color: #164e63; }
QHeaderView::section { background: #1e293b; padding: 4px; border: none; }
"""


def _norm_level(db):
    return float(np.clip((db + 70.0) / 60.0, 0.0, 1.0))


class FretboardWidget(QWidget):
    LABEL_W = 70
    PANEL_W = 240

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(190)
        self.strings = []
        self.now = 0.0
        self.quality_text = QUALITY_TEXT
        self._seen_strikes = set()
        self._seen_onsets = set()
        self._attack_at = {}
        self._repeat_counts = {}
        self._last_positions = {}
        self.setToolTip("Each detected pluck flashes white. Pluck ×N counts consecutive detections of the same note on that string.")

    def reset_attacks(self):
        """A fresh analyzer run can reuse strike IDs from one."""
        self._seen_strikes.clear()
        self._seen_onsets.clear()
        self._attack_at.clear()
        self._repeat_counts.clear()
        self._last_positions.clear()
        self.strings = []
        self.now = 0.0
        self.update()

    def _mark_attack(self, index, strike_id, position, displayed_at):
        if not strike_id or strike_id in self._seen_strikes:
            return
        self._seen_strikes.add(strike_id)
        same_note = self._last_positions.get(index) == position
        self._repeat_counts[index] = self._repeat_counts.get(index, 0) + 1 if same_note else 1
        self._last_positions[index] = position
        self._attack_at[index] = displayed_at

    def set_state(self, strings, now, events=None):
        if now < self.now:
            self.reset_attacks()
        displayed_at = time.monotonic()
        for st in strings:
            if not st.active:
                self._last_positions.pop(st.index, None)
                self._repeat_counts.pop(st.index, None)
                self._attack_at.pop(st.index, None)
        current = {st.strike_id: st for st in strings if st.active and st.strike_id}
        if events is None:
            for st in current.values():
                self._mark_attack(st.index, st.strike_id, (st.midi, st.fret), displayed_at)
        else:
            # Events retain multiple plucks between paints; revisions reuse their original IDs.
            for ev in events:
                if ev.time in self._seen_onsets:
                    # Chord refinements can allocate replacement IDs for the same attack.
                    self._seen_strikes.update(ev.strike_ids.values())
                    continue
                for index, fret in ev.frets.items():
                    sid = ev.strike_ids.get(index)
                    st = current.get(sid)
                    target = st.index if st else index
                    position = (st.midi, st.fret) if st else (OPEN_MIDI[index] + fret, fret)
                    self._mark_attack(target, sid, position, displayed_at)
                if ev.frets:
                    self._seen_onsets.add(ev.time)
        for st in current.values():
            if st.strike_id in self._seen_strikes:
                self._repeat_counts.setdefault(st.index, 1)
                self._last_positions[st.index] = (st.midi, st.fret)
        self.strings = strings
        self.now = now
        self.update()

    def _attack_strength(self, index):
        age = time.monotonic() - self._attack_at.get(index, -1e12)
        return max(0.0, 1.0 - age / ATTACK_FLASH_S)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        x0, x1 = self.LABEL_W + 24, w - self.PANEL_W - 12
        top, bottom = 34, h - 40
        rows = [top + (5 - i) * (bottom - top) / 5 for i in range(6)]
        scale = (x1 - x0) / (1 - 2 ** (-NUM_FRETS / 12))
        fx = [x0 + scale * (1 - 2 ** (-n / 12)) for n in range(NUM_FRETS + 1)]

        p.fillRect(QRectF(x0, top - 16, x1 - x0, bottom - top + 32), QColor("#3f2a1d"))
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#d6c7a1"))
        mid, gap = (top + bottom) / 2, (bottom - top) / 5
        for n in (3, 5, 7, 9, 15, 17, 19):
            p.drawEllipse(QPointF((fx[n - 1] + fx[n]) / 2, mid), 5, 5)
        cx12 = (fx[11] + fx[12]) / 2
        p.drawEllipse(QPointF(cx12, mid - gap), 5, 5)
        p.drawEllipse(QPointF(cx12, mid + gap), 5, 5)

        p.setPen(QPen(QColor("#b8b8b8"), 2))
        for n in range(1, NUM_FRETS + 1):
            p.drawLine(QPointF(fx[n], top - 16), QPointF(fx[n], bottom + 16))
        p.setPen(QPen(QColor("#f1ead2"), 6))
        p.drawLine(QPointF(x0, top - 16), QPointF(x0, bottom + 16))

        small = QFont("Segoe UI", 8)
        p.setFont(small)
        p.setPen(QColor("#94a3b8"))
        for n in range(1, NUM_FRETS + 1):
            p.drawText(QRectF(fx[n - 1], bottom + 18, fx[n] - fx[n - 1], 16), Qt.AlignCenter, str(n))

        for st in self.strings:
            self._draw_string(p, st, rows[st.index], fx, x0, x1, w)

    def _draw_string(self, p, st, y, fx, x0, x1, w):
        i = st.index
        active = st.active and st.fret is not None
        flash = self._attack_strength(i) if active else 0.0
        color = QColor(QUALITY_COLORS[st.quality if active else "idle"])
        fret = st.fret if active else 0

        p.setFont(QFont("Segoe UI", 11, QFont.Bold))
        p.setPen(QColor("#e2e8f0"))
        p.drawText(QRectF(6, y - 12, self.LABEL_W, 24), Qt.AlignVCenter | Qt.AlignLeft,
                   f"{string_number(i)}   {OPEN_NAMES[i]}")

        start_x = fx[fret] if fret else x0
        if fret:
            p.setPen(QPen(QColor("#8b8f96"), GAUGES[i]))
            p.drawLine(QPointF(x0, y), QPointF(start_x, y))

        amp = 11.0 * _norm_level(st.level_db) if active else 0.0
        path = QPainterPath(QPointF(start_x, y))
        wobble = math.sin(2 * math.pi * (6.0 + 0.7 * i) * self.now)
        for k in range(1, 61):
            path.lineTo(start_x + (x1 - start_x) * k / 60, y + amp * wobble * math.sin(math.pi * k / 60))
        p.setBrush(Qt.NoBrush)
        if flash:
            # Inference arrives after the physical onset; animate from display arrival.
            glow = QColor("#ffffff")
            glow.setAlpha(int(160 * flash))
            p.setPen(QPen(glow, GAUGES[i] + 8))
            p.drawPath(path)
        p.setPen(QPen(color if active else QColor("#8b8f96"), GAUGES[i]))
        p.drawPath(path)

        if active:
            cx = x0 - 13 if fret == 0 else (fx[fret - 1] + fx[fret]) / 2
            if flash:
                halo = QColor("#ffffff")
                halo.setAlpha(int(255 * flash))
                p.setPen(QPen(halo, 3))
                p.setBrush(Qt.NoBrush)
                radius = 15 + 9 * (1 - flash)
                p.drawEllipse(QPointF(cx, y), radius, radius)
            p.setFont(QFont("Segoe UI", 8, QFont.Bold))
            if fret == 0:
                p.setPen(QPen(color, 2.5))
                p.drawEllipse(QPointF(x0 - 13, y), 8, 8)
            else:
                p.setPen(Qt.NoPen)
                p.setBrush(color)
                p.drawEllipse(QPointF(cx, y), 12, 12)
                p.setPen(QColor("#0f172a"))
                p.drawText(QRectF(cx - 12, y - 12, 24, 24), Qt.AlignCenter, str(fret))

        px = w - self.PANEL_W + 4
        if self.height() < 280:
            p.setFont(QFont("Segoe UI", 9, QFont.Bold))
            p.setPen(color if active else QColor("#64748b"))
            text = (f"{note_name(st.midi)}  fret {st.fret}  ·  ×{self._repeat_counts.get(i, 0)}"
                    if active else "—")
            p.drawText(QRectF(px, y - 15, 220, 18), Qt.AlignLeft | Qt.AlignVCenter, text)
            p.setPen(Qt.NoPen)
            p.setBrush(color if active else QColor("#1f2937"))
            p.drawRect(QRectF(px, y + 5, 210 * (_norm_level(st.level_db) if active else 1), 3))
            return
        p.setFont(QFont("Segoe UI", 11, QFont.Bold))
        p.setPen(color if active else QColor("#64748b"))
        text = f"{note_name(st.midi):<4} fret {st.fret}" if active else "—"
        p.drawText(QRectF(px, y - 22, 130, 20), Qt.AlignLeft | Qt.AlignVCenter, text)
        p.setFont(QFont("Segoe UI", 9, QFont.Bold))
        p.drawText(QRectF(px + 130, y - 22, 100, 20), Qt.AlignLeft | Qt.AlignVCenter,
                   self.quality_text[st.quality if active else "idle"])
        bar_w = self.PANEL_W - 24
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#1f2937"))
        p.drawRect(QRectF(px, y + 2, bar_w, 5))
        if active:
            p.setBrush(color)
            p.drawRect(QRectF(px, y + 2, bar_w * _norm_level(st.level_db), 5))
            p.setFont(QFont("Segoe UI", 8, QFont.Bold))
            p.setPen(QColor("#cbd5e1"))
            p.drawText(QRectF(px, y + 9, 125, 15), Qt.AlignLeft | Qt.AlignVCenter,
                       f"pluck ×{self._repeat_counts.get(i, 0)}")
            if flash:
                label = QColor("#fef08a")
                label.setAlpha(int(255 * flash))
                p.setPen(label)
                p.drawText(QRectF(px + 130, y + 9, 100, 15), Qt.AlignLeft | Qt.AlignVCenter, "PLUCK")


class SheetView(QWidget):
    """The PDF's Verovio engraving, in the tab panel's dark colours. Right-aligned so new bars
    stay in view, like the tab scrolling to now."""

    def __init__(self):
        super().__init__()
        self.setMinimumWidth(240)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.setStyleSheet("background: #111827;")
        self.pixmap = None

    def sizeHint(self):
        return QSize(400, 180)

    def set_png(self, png):
        pix = QPixmap()
        if pix.loadFromData(png):
            self.pixmap = pix
            self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setClipRect(self.rect())
        p.fillRect(self.rect(), QColor("#111827"))
        if self.pixmap is None or self.pixmap.isNull():
            p.setPen(QColor("#64748b"))
            p.drawText(self.rect(), Qt.AlignCenter, "Sheet music appears here as you play\n(same engraving as Export PDF)")
            return
        h = max(self.height() - 8, 1)
        w = max(int(self.pixmap.width() * h / max(self.pixmap.height(), 1)), 1)
        scaled = self.pixmap.scaled(w, h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        room = max(self.width() - 8, 1)
        if scaled.width() > room:
            scaled = scaled.copy(scaled.width() - room, 0, room, scaled.height())
        p.drawPixmap(4, 4, scaled)


def _engrave_live(musicxml):
    from guitar_hmi.sheet import render_live_png

    return render_live_png(musicxml)


class MainWindow(QMainWindow):
    def __init__(self, source, analyzer, sheet=True):
        super().__init__()
        self.source = source
        self.analyzer = analyzer
        self._closed = False
        self.setWindowTitle("Guitar String Monitor")
        self.setStyleSheet(STYLE)
        pg.setConfigOptions(antialias=True, background="#111827", foreground="#cbd5e1")

        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(4)
        layout.addLayout(self._build_header())
        self.fretboard = FretboardWidget()
        layout.addLayout(self._build_controls())
        self.workspace = QSplitter(Qt.Vertical)
        self.workspace.setChildrenCollapsible(False)
        self.workspace.addWidget(self.fretboard)
        self._build_timeline()
        split = self.tab_split = QSplitter(Qt.Horizontal)
        tab = self._build_tab()
        tab.setMinimumWidth(320)
        tab.setMinimumHeight(125)
        split.addWidget(tab)
        self.sheet = SheetView() if sheet else None
        if self.sheet:
            split.addWidget(self.sheet)
            split.setChildrenCollapsible(False)
            split.setStretchFactor(0, 1)
            split.setStretchFactor(1, 1)
            split.setSizes([1000, 1000])
        self.workspace.addWidget(split)
        self.diagnostics = QTabWidget()
        self.detected = QTableWidget(0, 4)
        self.detected.setHorizontalHeaderLabels(["Time (s)", "Detected note", "String", "Fret"])
        self.detected.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.detected.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.detected.setSelectionMode(QAbstractItemView.SingleSelection)
        self.detected.verticalHeader().hide()
        self.detected.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.detected.setToolTip("Model predictions, not checked labels. Click a row to inspect its time. Latest 1,000 shown; exports include all notes.")
        self.detected.cellClicked.connect(self._inspect_detection)
        self.diagnostics.addTab(self.detected, "Detected plucks · 0")
        self.diagnostics.addTab(self.timeline, "String activity")
        self.spectrum = self._build_spectrum()
        self.diagnostics.addTab(self.spectrum, "Spectrum")
        self.log = QListWidget()
        self.diagnostics.addTab(self.log, "Event log")
        self.workspace.addWidget(self.diagnostics)
        layout.addWidget(self.workspace, 1)
        self.setCentralWidget(central)

        self.hist_t = deque(maxlen=int(HISTORY_S * 1000 / TICK_MS) + 60)
        self.hist_lv = deque(maxlen=self.hist_t.maxlen)
        self.strike_items = {}
        self.tab_items = {}
        self.sheet_pool = None
        self.sheet_job = None
        self.sheet_shown = None
        self.sheet_sent_at = 0.0
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self._detection_signature = None
        self._plain_shortcuts = []
        self._shortcut("Space", self._space_action)
        self._shortcut("F", lambda: self.follow.setChecked(not self.follow.isChecked()))
        self._shortcut("Ctrl+E", self._export_tab, plain=False)
        self._shortcut("F1", self._shortcut_help, plain=False)
        self._reset_layout()
        for key, action in zip(("Ctrl+1", "Ctrl+2", "Ctrl+3"), self.pane_actions[:3]):
            self._shortcut(key, action.trigger, plain=False)
        self._focus_connection = QApplication.instance().focusChanged.connect(self._shortcut_focus)
        self._quit_connection = on_app_quit(self.shutdown)
        for plot in (self.timeline, self.tab_plot):
            plot.getViewBox().sigRangeChangedManually.connect(lambda *_: self.follow.setChecked(False))

    # ----------------------------------------------------------------- layout
    def _build_header(self):
        header = QHBoxLayout()
        self.chord_label = QLabel("—")
        self.chord_label.setFont(QFont("Segoe UI", 26, QFont.Bold))
        self.chord_label.setMinimumWidth(110)
        header.addWidget(self.chord_label)

        mid = QVBoxLayout()
        self.detail_label = QLabel("Play open strings one at a time. Low E should peak near the 82 Hz tick.")
        self.detail_label.setFont(QFont("Segoe UI", 11))
        self.detail_label.setWordWrap(True)
        self.detail_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        mid.addWidget(self.detail_label)
        header.addLayout(mid, 1)

        right = QVBoxLayout()
        self.source_label = QLabel(self.source.label)
        self.source_label.setWordWrap(True)
        self.source_label.setMaximumWidth(390)
        self.source_label.setStyleSheet("color: #94a3b8;")
        right.addWidget(self.source_label, alignment=Qt.AlignRight)
        self.analyzer_label = QLabel(f"Analyzer: {self.analyzer.name}")
        self.analyzer_label.setWordWrap(True)
        self.analyzer_label.setMaximumWidth(390)
        self.analyzer_label.setStyleSheet("color: #94a3b8;")
        right.addWidget(self.analyzer_label, alignment=Qt.AlignRight)
        self.meter = QProgressBar()
        self.meter.setRange(0, 60)
        self.meter.setTextVisible(False)
        self.meter.setFixedWidth(220)
        right.addWidget(self.meter, alignment=Qt.AlignRight)
        export = QPushButton("Export tab")
        export.setToolTip("Save everything played so far as ASCII tab (.txt), MusicXML (.musicxml) and "
                          "sheet music with notation over tab (.pdf)")
        export.setStyleSheet("QPushButton { background: #1f2937; border: 1px solid #334155; padding: 4px 12px; }")
        export.clicked.connect(self._export_tab)
        self.export_button = export
        self.mode_box = QComboBox()
        self.mode_box.setToolTip("Chords or Picking skips the note-or-chord guess when you know what you are playing")
        self.mode_box.setStyleSheet("QComboBox { background: #1f2937; border: 1px solid #334155; padding: 3px 8px; }")
        for key, text in MODES.items():
            self.mode_box.addItem(text, key)
        self.mode_box.setCurrentIndex(list(MODES).index(self.analyzer.mode))
        if getattr(self.analyzer, "picking_only", False):
            self.mode_box.setEnabled(False)
            self.mode_box.setToolTip("This analyzer supports Picking only.")
        self.mode_box.currentIndexChanged.connect(self._set_mode)
        header.addLayout(right)
        return header

    def _build_controls(self):
        row = QHBoxLayout()
        self.follow = QPushButton("Follow latest [F]")
        self.follow.setCheckable(True)
        self.follow.setChecked(True)
        self.follow.setToolTip("Hold scrolling to inspect history; analysis continues. Live: Space also toggles follow.")
        self.follow.toggled.connect(self._follow_changed)
        row.addWidget(self.follow)
        row.addWidget(QLabel("Window"))
        self.time_window = QComboBox()
        for seconds in (4, 8, 16, 30, 60):
            self.time_window.addItem(f"{seconds} s", seconds)
        self.time_window.setCurrentIndex(1)
        self.time_window.currentIndexChanged.connect(self._window_changed)
        row.addWidget(self.time_window)
        self.view_button = QPushButton("Views ▾")
        self.view_menu = QMenu(self)
        self.pane_actions = []
        self.view_button.setMenu(self.view_menu)
        row.addWidget(self.view_button)
        reset = QPushButton("Reset layout")
        reset.clicked.connect(self._reset_layout)
        row.addWidget(reset)
        row.addStretch()
        row.addWidget(self.mode_box)
        row.addWidget(self.export_button)
        help_button = QPushButton("Shortcuts [F1]")
        help_button.clicked.connect(self._shortcut_help)
        row.addWidget(help_button)
        return row

    def _reset_layout(self):
        if not self.pane_actions:
            for title, widget in (("Fretboard", self.fretboard), ("Tab", self.tab_split),
                                  ("Diagnostics", self.diagnostics), ("Sheet music", self.sheet)):
                if widget is None:
                    continue
                action = self.view_menu.addAction(title)
                action.setCheckable(True)
                action.toggled.connect(widget.setVisible)
                self.pane_actions.append(action)
        for action in self.pane_actions:
            action.setChecked(True)
        self.workspace.setSizes([270, 210, 170])
        self.follow.setChecked(True)

    def _shortcut(self, key, callback, plain=True):
        shortcut = QShortcut(QKeySequence(key), self)
        shortcut.setContext(Qt.WindowShortcut)
        shortcut.activated.connect(callback)
        if plain:
            self._plain_shortcuts.append(shortcut)
        return shortcut

    def _shortcut_focus(self, _old=None, current=None):
        typing = isinstance(current, (QLineEdit, QTextEdit, QPlainTextEdit, QAbstractSpinBox, QComboBox))
        for shortcut in self._plain_shortcuts:
            shortcut.setEnabled(not typing)

    def _space_action(self):
        self.follow.setChecked(not self.follow.isChecked())

    def _shortcut_help(self):
        QMessageBox.information(self, "Live analyzer shortcuts",
            "Space / F — follow latest or hold scrolling (analysis continues)\n"
            "Ctrl+1 / 2 / 3 — show or hide fretboard / tab / diagnostics\n"
            "Ctrl+E — export all detected notes\n"
            "Drag or scroll on the tab/activity view to inspect history.\n"
            "Click a detected-pluck row to inspect its time.\n"
            "Activity history: 120 s. Detected list: latest 1,000; exports keep all notes.")

    def _follow_changed(self, enabled):
        self.follow.setText("Follow latest [F]" if enabled else "Scroll held [F]")
        if enabled and self.hist_t:
            self._window_changed()

    def _window_changed(self, *_):
        right = self.hist_t[-1] if self.follow.isChecked() and self.hist_t else self.tab_plot.viewRange()[0][1]
        self.timeline.setXRange(right - self.time_window.currentData(), right, padding=0)

    def _inspect_detection(self, row, _column=0):
        item = self.detected.item(row, 0)
        if item is not None:
            self._inspect_time(item.data(Qt.UserRole)[1])

    def _inspect_time(self, seconds):
        self.follow.setChecked(False)
        width = self.time_window.currentData()
        self.timeline.setXRange(seconds - width * .3, seconds + width * .7, padding=0)
        self._update_tab(seconds)

    def _update_detections(self):
        notes = self.analyzer.tab.notes[-1000:]
        signature = tuple((n.id, n.version, n.time) for n in notes)
        if signature == self._detection_signature:
            return
        self._detection_signature = signature
        selected = self.detected.item(self.detected.currentRow(), 0)
        selected_id = selected.data(Qt.UserRole)[0] if selected else None
        self.detected.setRowCount(len(notes))
        for row, note in enumerate(notes):
            positions = sorted(note.frets.items(), reverse=True)
            texts = (f"{note.time:.3f}", ", ".join(note_name(OPEN_MIDI[i] + f) for i, f in positions),
                     ", ".join(str(string_number(i)) for i, _ in positions),
                     ", ".join(str(f) for _, f in positions))
            for column, text in enumerate(texts):
                item = QTableWidgetItem(text)
                item.setForeground(QColor(TAB_REVISED_COLOR if note.version else TAB_COLOR))
                if column == 0:
                    item.setData(Qt.UserRole, (note.id, note.time))
                self.detected.setItem(row, column, item)
            if note.id == selected_id:
                self.detected.selectRow(row)
        if self.follow.isChecked():
            self.detected.scrollToBottom()
        self.diagnostics.setTabText(0, f"Detected plucks · {len(self.analyzer.tab.notes)}")

    def _set_mode(self, _index):
        self.analyzer.mode = self.mode_box.currentData()
        self._log(f"Mode: {self.mode_box.currentText()}", "#94a3b8")

    def _build_timeline(self):
        tl = self.timeline = pg.PlotWidget()
        tl.setBackground('#000000')
        tl.setMouseEnabled(True, False)
        tl.hideButtons()
        tl.setYRange(-0.05, 6.05, padding=0)
        tl.getAxis("left").setTicks([[(i + 0.4, f"{string_number(i)} {OPEN_NAMES[i]}") for i in range(6)]])
        tl.getAxis("left").setWidth(AXIS_W)
        tl.setLabel("bottom", "time (s)")
        tl.setTitle("String activity (numbers = fret detected at each strike)", color="#94a3b8", size="10pt")
        for i in range(7):
            tl.addItem(pg.InfiniteLine(pos=i, angle=0, pen=pg.mkPen("#1f2937")))
        self.curves = []
        for i in range(6):
            fill = QColor(STRING_COLORS[i])
            fill.setAlpha(70)
            curve = tl.plot(pen=pg.mkPen(STRING_COLORS[i], width=1.5), fillLevel=i, brush=fill)
            curve.setDownsampling(auto=True, method='peak')
            curve.setClipToView(True)
            self.curves.append(curve)
        return tl

    def _build_tab(self):
        tab = self.tab_plot = pg.PlotWidget()
        tab.setMouseEnabled(True, False)
        tab.hideButtons()
        tab.setXLink(self.timeline)
        tab.setYRange(-0.6, 5.6, padding=0)
        tab.getAxis("left").setTicks([[(i, OPEN_NAMES[i]) for i in range(6)]])
        tab.getAxis("left").setWidth(AXIS_W)
        tab.getAxis("bottom").setStyle(showValues=False)
        tab.setTitle("Detected tab · high e on top · blue = revised",
                     color="#94a3b8", size="10pt")
        tab.setToolTip("Blue notes have been revised by the model or fingering logic since their first appearance.")
        for i in range(6):
            tab.addItem(pg.InfiniteLine(pos=i, angle=0, pen=pg.mkPen("#475569")))
        return tab

    def _build_spectrum(self):
        sp = pg.PlotWidget()
        sp.setBackground('#000000')
        sp.setMouseEnabled(False, False)
        sp.hideButtons()
        sp.setLogMode(x=True, y=False)
        sp.setXRange(np.log10(60), np.log10(5000), padding=0)
        sp.setYRange(-110, 0, padding=0)
        sp.setLabel("bottom", "frequency (Hz)")
        sp.getAxis("bottom").setTicks([[(np.log10(f), str(f)) for f in (82, 110, 165, 220, 330, 500, 1000, 2000, 5000)]])
        sp.setTitle("Spectrum (gray = open strings, dashed = detected fundamentals)", color="#94a3b8", size="10pt")
        self.spec_curve = sp.plot(pen=pg.mkPen("#38bdf8", width=1))
        for midi in (40, 45, 50, 55, 59, 64):
            sp.addItem(pg.InfiniteLine(
                pos=np.log10(float(midi_to_hz(midi))), angle=90,
                pen=pg.mkPen("#334155", width=1),
            ))
        self.f0_lines = []
        for i in range(6):
            line = pg.InfiniteLine(angle=90, pen=pg.mkPen(STRING_COLORS[i], width=1.5, style=Qt.DashLine))
            line.hide()
            sp.addItem(line)
            self.f0_lines.append(line)
        return sp

    # ----------------------------------------------------------------- update
    def start(self):
        self._processing_stats = ProcessingStats()
        self.source.start()
        self.source_label.setText(self.source.label)
        self.timer.start(TICK_MS)

    def _tick(self):
        if self._closed:
            return
        started = time.perf_counter()
        frame = self.analyzer.process(self.source.ring)
        if hasattr(self, '_processing_stats'):
            self._processing_stats.add(time.perf_counter()-started, TICK_MS/1000,
                                       getattr(self.analyzer, 'onsets', None))
        prune_detector_history(self.analyzer, frame.time)
        now = frame.time
        self.fretboard.set_state(frame.strings, now, frame.events)
        self.meter.setValue(int(np.clip(frame.input_db + 60.0, 0, 60)))

        if not self.hist_t or now > self.hist_t[-1]:
            self.hist_t.append(now)
            self.hist_lv.append([i + 0.8 * _norm_level(s.level_db) if s.active else i for i, s in enumerate(frame.strings)])
        while self.hist_t and self.hist_t[0] < now - HISTORY_S:
            self.hist_t.popleft()
            self.hist_lv.popleft()
        t = np.fromiter(self.hist_t, float)
        levels = np.array(self.hist_lv)
        for i, curve in enumerate(self.curves):
            curve.setData(t, levels[:, i])
        if self.follow.isChecked():
            self.timeline.setXRange(now - self.time_window.currentData(), now, padding=0)

        self.spec_curve.setData(frame.freqs, frame.spectrum_db)
        for s, line in zip(frame.strings, self.f0_lines):
            if s.active:
                line.setPos(np.log10(float(midi_to_hz(s.midi))))
                line.show()
            else:
                line.hide()

        while self.source.truth:
            truth = self.source.truth.popleft()
            self._log(f"{truth['time']:7.2f}s  SIM     {truth['label']}", "#64748b")
        for ev in frame.events:
            self._handle_event(ev, now)

        for sid in [k for k, (_, t0) in self.strike_items.items() if t0 < now - HISTORY_S - 1]:
            self.timeline.removeItem(self.strike_items.pop(sid)[0])
        self._update_tab(now)
        self._update_detections()
        if self.sheet:
            self._update_sheet()

    def _update_tab(self, now):
        left, right = self.tab_plot.viewRange()[0]
        oldest = left - 1
        for note in reversed(self.analyzer.tab.notes):
            if note.time < oldest:
                break
            if note.time > right + 1:
                continue
            shown = self.tab_items.get(note.id)
            if shown and shown[1] == note.version:
                continue
            if shown:
                for item in shown[0]:
                    self.tab_plot.removeItem(item)
            color = TAB_REVISED_COLOR if note.version else TAB_COLOR
            items = []
            for i, fret in note.frets.items():
                item = pg.TextItem(str(fret), color=color, anchor=(0.5, 0.5), fill="#111827")
                item.setFont(QFont("Consolas", 11, QFont.Bold))
                item.setPos(note.time, i)
                self.tab_plot.addItem(item)
                items.append(item)
            self.tab_items[note.id] = (items, note.version, note.time)
        visible_ids = {n.id for n in self.analyzer.tab.notes if oldest <= n.time <= right + 1}
        for note_id in [k for k, (_, _, t0) in self.tab_items.items() if k not in visible_ids]:
            for item in self.tab_items.pop(note_id)[0]:
                self.tab_plot.removeItem(item)

    def _update_sheet(self):
        """Engrave the same MusicXML as the PDF, in a worker so audio stays smooth."""
        if self.sheet_job is not None:
            if not self.sheet_job.done():
                return
            job, self.sheet_job = self.sheet_job, None
            try:
                self.sheet.set_png(job.result())
            except Exception as exc:
                self._stop_sheet_worker()
                self.sheet_pool = False
                self._log(f"Sheet music unavailable: {exc}", "#fbbf24")
        tab = self.analyzer.tab
        state = (len(tab.notes), sum(n.version for n in tab.notes[-64:]),
                 tuple(n.end is None for n in tab.notes[-2:]))
        if (self.sheet_pool is False or not tab.notes or state == self.sheet_shown
                or time.monotonic() - self.sheet_sent_at < SHEET_REFRESH_S):
            return
        if self.sheet_pool is None:
            self.sheet_pool = ProcessPoolExecutor(max_workers=1)
        self.sheet_job = self.sheet_pool.submit(_engrave_live, tab.musicxml(last_bars=SHEET_BARS))
        self.sheet_shown = state
        self.sheet_sent_at = time.monotonic()

    def _export_tab(self):
        tab = self.analyzer.tab
        if not tab.notes:
            self._log("Nothing to export yet: no notes played", "#fbbf24")
            return
        TAB_DIR.mkdir(exist_ok=True)
        default = TAB_DIR / f"tab_{datetime.now():%Y%m%d_%H%M%S}.txt"
        name, _ = QFileDialog.getSaveFileName(self, "Export tab", str(default), "ASCII tab (*.txt)")
        if not name:
            return
        text_path = Path(name).with_suffix(".txt")
        xml_path = text_path.with_suffix(".musicxml")
        text_path.write_text(tab.ascii(), encoding="utf-8")
        xml = tab.musicxml()
        xml_path.write_text(xml, encoding="utf-8")
        written = [text_path.name, xml_path.name]
        try:
            from .sheet import render_pdf
            render_pdf(xml, text_path.with_suffix(".pdf"), text_path.stem)
            written.append(text_path.with_suffix(".pdf").name)
        except Exception as exc:
            self._log(f"Sheet music PDF skipped: {exc}", "#fbbf24")
        self._log(f"Exported {len(tab.notes)} notes to {', '.join(written)} in {text_path.parent}", "#4ade80")

    def _handle_event(self, ev, now):
        latency_ms = (ev.detected_at - ev.time) * 1000
        self.chord_label.setText(self.analyzer.chord)
        self.detail_label.setText(f"{ev.label}    ·    shown {latency_ms:.0f} ms after the pluck")
        for sid in ev.dropped:
            dropped = self.strike_items.pop(sid, None)
            if dropped:
                self.timeline.removeItem(dropped[0])
        for i, fret in ev.frets.items():
            replaced = self.strike_items.pop(ev.strike_ids[i], None)
            if replaced:
                self.timeline.removeItem(replaced[0])
            item = pg.TextItem(str(fret), color=QUALITY_COLORS["ringing"], anchor=(0.5, 0.5))
            item.setFont(QFont("Consolas", 11, QFont.Bold))
            item.setPos(ev.time, i + 0.45)
            self.timeline.addItem(item)
            self.strike_items[ev.strike_ids[i]] = (item, ev.time)
        self._log(f"{ev.time:7.2f}s  DETECT  {ev.label}   ({latency_ms:.0f} ms)", "#e2e8f0")

    def _log(self, text, color):
        item = QListWidgetItem(text)
        item.setForeground(QColor(color))
        self.log.insertItem(0, item)
        while self.log.count() > 300:
            self.log.takeItem(self.log.count() - 1)

    def _stop_sheet_worker(self):
        pool, self.sheet_pool = self.sheet_pool, None
        job, self.sheet_job = self.sheet_job, None
        if job is not None:
            job.cancel()
        if pool:
            pool.shutdown(wait=True, cancel_futures=True)

    def shutdown(self):
        if self._closed:
            return
        self._closed = True
        self.timer.stop()
        disconnect(self._focus_connection)
        disconnect(self._quit_connection)
        try:
            self.source.stop()
        finally:
            self._stop_sheet_worker()
            close_plot_widgets(self)

    def closeEvent(self, event):
        self.shutdown()
        super().closeEvent(event)
