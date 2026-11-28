"""Standalone chromatic tuner: YIN pitch from the live input, not part of the tab analyzer."""
from collections import deque
from dataclasses import dataclass
import time

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (QDoubleSpinBox, QHBoxLayout, QLabel, QMainWindow,
                              QProgressBar, QPushButton, QVBoxLayout, QWidget)

from .guitar import OPEN_MIDI, OPEN_NAMES, midi_to_hz, note_name, string_number
from .resources import disconnect, on_app_quit
from .ui import STYLE

WINDOW_S = 0.25
TICK_MS = 30
FMIN, FMAX = 70.0, 700.0
YIN_THRESHOLD = 0.15
SILENCE_DB = -64.0
METER_FLOOR_DB = -90.0
OPEN_CENTS = 50.0
IN_TUNE_CENTS = 5.0
NEEDLE_CENTS = 50.0
_OPEN_HZ = midi_to_hz(OPEN_MIDI)


@dataclass
class TuneReading:
    hz: float
    name: str
    cents: float
    open_index: int | None


def _yin_hz(x, sr, fmin=FMIN, fmax=FMAX, threshold=YIN_THRESHOLD):
    """Fundamental frequency (Hz) by YIN, or None if the window is quiet or not a single pitch."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n < int(2 * sr / fmin) or not np.isfinite(x).all():
        return None
    x = x - x.mean()
    peak = np.max(np.abs(x))
    if peak <= 1e-12:
        return None
    # YIN's periodicity is independent of input gain. Normalize before numerical floors.
    x = x / peak
    tau_min = max(2, int(sr / fmax))
    tau_max = min(n // 2 - 1, int(sr / fmin))
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    spec = np.fft.rfft(x, nfft)
    acf = np.fft.irfft(np.abs(spec) ** 2, nfft)[:n]
    energy = np.concatenate(([0.0], np.cumsum(x * x)))
    taus = np.arange(tau_max + 1)
    d = energy[n - taus] + (energy[n] - energy[taus]) - 2.0 * acf[: tau_max + 1]
    d = np.maximum(d, 0.0)
    d[0] = 0.0  # Lag zero is not part of YIN's cumulative difference denominator.
    csum = np.cumsum(d)
    cmnd = d.copy()
    idx = np.arange(1, len(d))
    cmnd[0] = 1.0
    cmnd[1:] = d[1:] * idx / np.maximum(csum[1:], 1e-12)
    candidates = np.where((np.arange(len(cmnd)) >= tau_min) & (cmnd < threshold))[0]
    if len(candidates):
        tau = int(candidates[0])
        while tau + 1 <= tau_max and cmnd[tau + 1] < cmnd[tau]:
            tau += 1
    else:
        tau = int(tau_min + np.argmin(cmnd[tau_min:tau_max + 1]))
        if cmnd[tau] > 0.35:
            return None
    if 1 <= tau < len(cmnd) - 1:
        a, b, c = float(cmnd[tau - 1]), float(cmnd[tau]), float(cmnd[tau + 1])
        denom = a - 2.0 * b + c
        if abs(denom) > 1e-12:
            tau = tau + 0.5 * (a - c) / denom
    hz = sr / float(tau)
    return float(hz) if fmin <= hz <= fmax else None


def _from_hz(hz):
    midi = 69.0 + 12.0 * np.log2(hz / 440.0)
    nearest = int(np.round(midi))
    cents = float((midi - nearest) * 100.0)
    open_cents = 1200.0 * np.log2(np.asarray(hz) / _OPEN_HZ)
    open_index = int(np.argmin(np.abs(open_cents)))
    if abs(float(open_cents[open_index])) > OPEN_CENTS:
        open_index = None
    return TuneReading(float(hz), note_name(nearest), cents, open_index)


class Needle(QWidget):
    """Cents needle: green within 5 cents of the nearest equal-tempered note."""

    def __init__(self):
        super().__init__()
        self.setMinimumSize(420, 280)
        self.reading = None

    def set_reading(self, reading):
        if reading == self.reading:
            return
        self.reading = reading
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        p.fillRect(self.rect(), QColor("#111827"))
        r = self.reading
        if r is None:
            p.setPen(QColor("#64748b"))
            p.setFont(QFont("Segoe UI", 14))
            p.drawText(self.rect(), Qt.AlignCenter, "Play one open string")
            return

        in_tune = abs(r.cents) <= IN_TUNE_CENTS
        color = QColor("#4ade80" if in_tune else "#fbbf24" if abs(r.cents) <= 15 else "#f87171")
        p.setPen(color)
        p.setFont(QFont("Segoe UI", 48, QFont.Bold))
        p.drawText(QRectF(0, 16, w, 70), Qt.AlignCenter, r.name)
        p.setFont(QFont("Segoe UI", 16))
        if r.open_index is not None:
            p.setPen(QColor("#e2e8f0"))
            p.drawText(QRectF(0, 86, w, 28), Qt.AlignCenter,
                       f"string {string_number(r.open_index)}   {OPEN_NAMES[r.open_index]}")
        p.setPen(color)
        p.setFont(QFont("Consolas", 18, QFont.Bold))
        p.drawText(QRectF(0, 116, w, 28), Qt.AlignCenter,
                   "in tune" if in_tune else f"{r.cents:+.0f} ¢")
        p.setPen(QColor("#94a3b8"))
        p.setFont(QFont("Segoe UI", 11))
        p.drawText(QRectF(0, 144, w, 20), Qt.AlignCenter, f"{r.hz:.1f} Hz")

        left, right, y = 36, w - 36, h - 48
        needle_w = right - left
        p.setPen(QPen(QColor("#334155"), 3))
        p.drawLine(QPointF(left, y), QPointF(right, y))
        p.setFont(QFont("Segoe UI", 9))
        for cents, tick in ((-50, "−50"), (0, "0"), (50, "+50")):
            x = left + needle_w * (cents + NEEDLE_CENTS) / (2 * NEEDLE_CENTS)
            p.setPen(QPen(QColor("#4ade80" if cents == 0 else "#334155"), 3 if cents == 0 else 1))
            p.drawLine(QPointF(x, y - 12), QPointF(x, y + 12))
            p.setPen(QColor("#64748b"))
            p.drawText(QRectF(x - 18, y + 14, 36, 16), Qt.AlignCenter, tick)
        cents = float(np.clip(r.cents, -NEEDLE_CENTS, NEEDLE_CENTS))
        nx = left + needle_w * (cents + NEEDLE_CENTS) / (2 * NEEDLE_CENTS)
        p.setPen(QPen(color, 2))
        p.setBrush(color)
        path = QPainterPath()
        path.moveTo(nx, y - 22)
        path.lineTo(nx - 9, y - 4)
        path.lineTo(nx + 9, y - 4)
        path.closeSubpath()
        p.drawPath(path)


class TunerWindow(QMainWindow):
    def __init__(self, source):
        super().__init__()
        self._closed = False
        self.source = source
        self.n = int(WINDOW_S * source.sr)
        self._hz = deque(maxlen=5)
        self._last_total = source.ring.total
        self._last_audio_at = time.monotonic()
        self._input_error = None
        self.setWindowTitle("Guitar tuner")
        self.setStyleSheet(STYLE)

        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(16, 12, 16, 16)
        title = QLabel("Tuner")
        title.setFont(QFont("Segoe UI", 22, QFont.Bold))
        layout.addWidget(title)
        hint = QLabel("Play one string. Close the live monitor first if the UM2 input cannot be shared.")
        hint.setStyleSheet("color: #94a3b8;")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.needle = Needle()
        layout.addWidget(self.needle, 1)
        row = QHBoxLayout()
        self.source_label = QLabel(source.label)
        self.source_label.setStyleSheet("color: #94a3b8;")
        self.source_label.setWordWrap(True)
        row.addWidget(self.source_label, 1)
        self.meter = QProgressBar()
        self.meter.setRange(0, int(-METER_FLOOR_DB))
        self.meter.setTextVisible(False)
        self.meter.setFixedWidth(180)
        row.addWidget(self.meter)
        layout.addLayout(row)
        controls = QHBoxLayout()
        controls.addWidget(QLabel("Minimum signal"))
        self.minimum_signal = QDoubleSpinBox()
        self.minimum_signal.setRange(-90, -30)
        self.minimum_signal.setDecimals(0)
        self.minimum_signal.setValue(SILENCE_DB)
        self.minimum_signal.setSuffix(" dBFS")
        self.minimum_signal.setToolTip("More negative values allow quieter notes. This changes the tuner only.")
        controls.addWidget(self.minimum_signal)
        self.level_label = QLabel("Waiting for audio")
        controls.addWidget(self.level_label, 1)
        self.restart_btn = QPushButton("Restart input")
        self.restart_btn.clicked.connect(self.start)
        controls.addWidget(self.restart_btn)
        layout.addLayout(controls)
        self.input_status = QLabel("Waiting for input…")
        self.input_status.setWordWrap(True)
        layout.addWidget(self.input_status)
        self.setCentralWidget(central)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self._quit_connection = on_app_quit(self.shutdown)

    def start(self):
        self.timer.stop()
        self._stop_input()
        self.source.reset_ring()
        self._hz.clear()
        self.needle.set_reading(None)
        self._last_total = 0
        self._last_audio_at = time.monotonic()
        self._input_error = None
        try:
            self.source.start(require_data=True)
        except (OSError, RuntimeError, ValueError) as exc:
            self._stop_input()
            self._input_error = str(exc)
            self.input_status.setText("Could not open the input. Close other audio tools, then Restart input.")
            self.input_status.setToolTip(self._input_error)
            self.source_label.setText("Input unavailable")
            self.level_label.setText("No input")
            self.meter.setValue(0)
            return
        label = self.source.label
        if hasattr(self.source, "channel"):
            label = label.replace(f"ch {self.source.channel},", f"channel {self.source.channel+1},")
        self.source_label.setText(label)
        self.input_status.setText("Waiting for audio from the input…")
        self.input_status.setToolTip("")
        self.timer.start(TICK_MS)

    def _stop_input(self):
        try:
            self.source.stop()
        except (OSError, RuntimeError):
            pass  # A disconnected interface must not prevent Restart or closing the tuner.

    def _tick(self):
        if self._closed:
            return
        total = self.source.ring.total
        if total == self._last_total:
            if time.monotonic() - self._last_audio_at > 1.0:
                self._hz.clear()
                self.needle.set_reading(None)
                self.meter.setValue(0)
                self.level_label.setText("No audio arriving")
                self.input_status.setText("No audio is arriving from the input. Close other audio tools, then Restart input.")
            return  # Do not repeatedly analyze a frozen buffer or smooth the same window.
        self._last_total = total
        self._last_audio_at = time.monotonic()
        x = self.source.ring.latest(self.n)
        input_db = 20.0 * np.log10(np.sqrt(np.mean(x * x)) + 1e-9)
        self.meter.setValue(int(np.clip(input_db - METER_FLOOR_DB, 0, -METER_FLOOR_DB)))
        self.level_label.setText(f"{input_db:.1f} dBFS")
        reading = None
        if input_db >= self.minimum_signal.value():
            hz = _yin_hz(x, self.source.sr)
            if hz is not None:
                self._hz.append(hz)
                reading = _from_hz(float(np.median(self._hz)))
                self.input_status.setText("Receiving audio — tuning to the strongest single pitch.")
            else:
                self._hz.clear()
                self.input_status.setText("Audio is arriving. Mute the other strings and pluck one string.")
        else:
            self._hz.clear()
            self.input_status.setText("Audio is arriving, but the signal is quiet. Check input channel/gain or lower Minimum signal.")
        self.needle.set_reading(reading)

    def shutdown(self):
        if self._closed:
            return
        self._closed = True
        disconnect(self._quit_connection)
        self.timer.stop()
        self._stop_input()

    def closeEvent(self, event):
        self.shutdown()
        super().closeEvent(event)
