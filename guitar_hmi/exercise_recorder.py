"""Sequence recording inside the training-data tool; never gated by note detection."""
import json
import time
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf
from PySide6.QtCore import Signal, QTimer
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QLabel,
                              QComboBox, QListWidget, QListWidgetItem, QSpinBox,
                              QDoubleSpinBox, QPushButton, QLineEdit, QFileDialog)
from PySide6.QtCore import Qt

from .exercises import EXERCISES, CHORD_EXERCISES, ascii_tab, ascii_chords, chord_shapes

REGIMENS = {
    "ringing": "Let-ring single-note exercises",
    "chords": "Chord progressions",
    "validation": "CNN validation: normal/soft × slow/fast",
    "repeats": "Repeated-note validation: normal/soft × slow/fast",
}
REPEATS = {
    "repeat_low_e": ("Eight open low-E plucks", [(6, 0)] * 8),
    "repeat_g": ("Eight open G plucks", [(3, 0)] * 8),
    "repeat_high_fs": ("Eight high-E fret-2 plucks", [(1, 2)] * 8),
}
CONDITIONS = [("normal_slow", "normal", 1.0), ("soft_slow", "soft", 1.0),
              ("normal_fast", "normal", .25), ("soft_fast", "soft", .25)]


@dataclass
class ExerciseTake:
    exercise: str
    description: str
    items: list
    take: int
    condition: str
    strength: str
    interval: float
    chords: bool = False


def build_exercise_plan(regimen, names, repetitions, interval):
    catalog = CHORD_EXERCISES if regimen == "chords" else REPEATS if regimen == "repeats" else EXERCISES
    conditions = CONDITIONS if regimen in ("validation", "repeats") else [("custom", "normal", interval)]
    return [ExerciseTake(name, catalog[name][0], list(catalog[name][1]),
                         repetition * len(conditions) + k + 1, condition, strength, gap,
                         regimen == "chords")
            for name in names for repetition in range(repetitions)
            for k, (condition, strength, gap) in enumerate(conditions)]


class ExerciseCapture:
    """Drain the shared ring into a WAV without relying on onset detection."""
    def __init__(self, source, path):
        self.source, self.path = source, Path(path)
        self.written = source.ring.total
        self.samples = 0
        self.peak = 0.0
        self.overrun = False
        self.file = sf.SoundFile(str(path), "w", source.sr, 1, subtype="FLOAT")

    def drain(self):
        ring = self.source.ring
        total = ring.total
        start = max(self.written, total - ring.size)
        self.overrun |= start > self.written
        if total > start:
            audio = ring.get_range(start, total)
            self.file.write(audio)
            self.samples += len(audio)
            self.peak = max(self.peak, float(np.max(np.abs(audio))))
        self.written = total

    def close(self):
        if self.file is not None:
            output = self.file
            try:
                self.drain()
            finally:
                self.file = None
                output.close()


class ExerciseRecorder(QWidget):
    busy = Signal(bool)

    def __init__(self, source, dataset_dir):
        super().__init__()
        self.source = source
        self.dataset_dir = Path(dataset_dir)
        self.plan, self.index = [], 0
        self.capture = None
        self.session_dir = None
        self.session_regimen = None
        self.saved_paths = []
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.regimen = QComboBox()
        for key, title in REGIMENS.items():
            self.regimen.addItem(title, key)
        form.addRow("Regimen", self.regimen)
        self.exercises = QListWidget()
        self.exercises.setMaximumHeight(130)
        form.addRow("Exercises", self.exercises)
        self.repetitions = QSpinBox()
        self.repetitions.setRange(1, 20)
        self.repetitions.setValue(3)
        form.addRow("Repetitions", self.repetitions)
        self.interval = QDoubleSpinBox()
        self.interval.setRange(.08, 3)
        self.interval.setSingleStep(.05)
        self.interval.setValue(1)
        self.interval.setSuffix(" seconds / note or strum")
        form.addRow("Pace", self.interval)
        self.technique = QComboBox()
        self.technique.addItems(["Fingers", "Pick", "Thumb"])
        form.addRow("Technique", self.technique)
        self.output = QLineEdit()
        self.output.setReadOnly(True)
        browse = QPushButton("Change folder…")
        browse.clicked.connect(self._browse)
        output_row = QHBoxLayout()
        output_row.addWidget(self.output, 1)
        output_row.addWidget(browse)
        form.addRow("Save exercises to", output_row)
        self.folder_button = browse
        layout.addLayout(form)
        self.notice = QLabel("Full WAV + expected sequence. Evaluation takes are separate from labels.csv. "
                            "Keep correctly played takes even if the model misses notes. No simultaneous plucks.")
        self.notice.setWordWrap(True)
        layout.addWidget(self.notice)
        self.start_button = QPushButton("Start exercise session")
        self.start_button.clicked.connect(self.start_session)
        layout.addWidget(self.start_button)
        self.title = QLabel("Choose a regimen and exercises")
        self.title.setFont(QFont("Segoe UI", 17, QFont.Bold))
        self.title.setWordWrap(True)
        layout.addWidget(self.title)
        self.instructions = QLabel()
        self.instructions.setWordWrap(True)
        layout.addWidget(self.instructions)
        self.chart = QLabel()
        self.chart.setFont(QFont("Consolas", 12))
        self.chart.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.chart)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        row = QHBoxLayout()
        self.record_button = QPushButton("Record take")
        self.finish_button = QPushButton("Finish recording")
        self.keep_button = QPushButton("Keep take")
        self.redo_button = QPushButton("Redo take")
        self.skip_button = QPushButton("Skip take")
        self.end_button = QPushButton("End session")
        for button, slot in [(self.record_button, self.record_take), (self.finish_button, self.finish_take),
                             (self.keep_button, self.keep_take), (self.redo_button, self.redo_take),
                             (self.skip_button, self.skip_take), (self.end_button, self.end_session)]:
            button.clicked.connect(slot)
            row.addWidget(button)
        layout.addLayout(row)
        layout.addStretch()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.regimen.currentIndexChanged.connect(self.change_regimen)
        self.change_regimen()
        self._buttons()

    def change_regimen(self):
        key = self.regimen.currentData()
        catalog = CHORD_EXERCISES if key == "chords" else REPEATS if key == "repeats" else EXERCISES
        self.exercises.clear()
        for name, (description, _) in catalog.items():
            item = QListWidgetItem(f"{name}: {description}")
            item.setData(Qt.UserRole, name)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked)
            self.exercises.addItem(item)
        validation = key in ("validation", "repeats")
        self.interval.setEnabled(not validation)
        self.repetitions.setValue(1 if validation else 3)
        folder = {"ringing": "exercises", "chords": "chord_exercises",
                  "validation": "cnn_validation", "repeats": "repeat_validation"}[key]
        self.output.setText(str(self.dataset_dir / folder))

    def _browse(self):
        path = QFileDialog.getExistingDirectory(self, "Exercise output folder", self.output.text())
        if path:
            self.output.setText(path)

    def _buttons(self):
        active = self.index < len(self.plan)
        recording = self.capture is not None and self.capture.file is not None
        review = self.capture is not None and not recording
        for w in [self.regimen, self.exercises, self.repetitions, self.technique, self.folder_button]:
            w.setEnabled(not active)
        self.interval.setEnabled(not active and self.regimen.currentData() not in ("validation", "repeats"))
        self.start_button.setEnabled(not active)
        self.record_button.setEnabled(active and self.capture is None)
        self.finish_button.setEnabled(recording)
        self.keep_button.setEnabled(review and not self.capture.overrun and self.capture.samples > 0)
        self.redo_button.setEnabled(review)
        self.skip_button.setEnabled(active and not recording)
        self.end_button.setEnabled(active)
        # The other recorder tab must not run while an exercise session is active.
        self.busy.emit(active)

    def start_session(self):
        names = [self.exercises.item(i).data(Qt.UserRole) for i in range(self.exercises.count())
                 if self.exercises.item(i).checkState() == Qt.Checked]
        self.session_regimen = self.regimen.currentData()
        self.plan = build_exercise_plan(self.session_regimen, names, self.repetitions.value(), self.interval.value())
        self.index, self.saved_paths = 0, []
        if not self.plan:
            self.status.setText("Select at least one exercise.")
            return
        self.session_dir = Path(self.output.text()) / (datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6])
        try:
            self.session_dir.mkdir(parents=True, exist_ok=False)
        except OSError as exc:
            self.plan = []
            self.status.setText(f"Could not create the recording folder: {exc}")
            self._buttons()
            return
        self._prompt()

    def _prompt(self):
        self._buttons()
        if self.index >= len(self.plan):
            self.title.setText("Exercise session complete")
            self.status.setText(f"{len(self.saved_paths)} takes saved in {self.session_dir}")
            return
        take = self.plan[self.index]
        self.title.setText(f"{take.exercise} · take {take.take} · {self.index + 1}/{len(self.plan)}")
        self.instructions.setText(f"{take.description}. {take.strength.upper()} playing, "
                                  f"one {'strum' if take.chords else 'note'} every {take.interval:g} s. "
                                  "Click Record; wait for the 2-second count-in. Let notes ring. "
                                  "Leave 2 seconds after the final note, then Finish recording.")
        self.chart.setText(ascii_chords(take.items) if take.chords else ascii_tab(take.items))
        self.status.setText("Ready. Record the chart in order; redo playing mistakes, not detector misses.")

    def record_take(self):
        if self.capture is not None or self.index >= len(self.plan):
            return
        take = self.plan[self.index]
        path = self.session_dir / f"{take.exercise}_t{take.take}.partial.wav"
        try:
            self.capture = ExerciseCapture(self.source, path)
        except (OSError, sf.LibsndfileError) as exc:
            self.status.setText(f"Could not open the recording file: {exc}")
            return
        self.started = time.monotonic()
        self.sim_note = 0
        self.timer.start(20)
        self._buttons()

    def tick(self):
        if self.capture is None or self.capture.file is None:
            return
        self.capture.drain()
        elapsed = self.capture.samples / self.source.sr
        take = self.plan[self.index]
        if elapsed < 2:
            self.status.setText(f"Count-in: {2 - elapsed:.1f} s — get ready")
        else:
            step = int((elapsed - 2) / take.interval)
            self.status.setText(f"RECORDING {elapsed:.1f} s · " +
                                (f"play item {step + 1}/{len(take.items)}" if step < len(take.items)
                                 else "let the last note fade, then Finish recording"))
            if hasattr(self.source, "request") and self.sim_note < len(take.items) and step >= self.sim_note:
                item = take.items[self.sim_note]
                shape = chord_shapes([item])[0] if take.chords else {6 - item[0]: item[1]}
                self.source.request(shape, {}, delay_s=0)
                self.sim_note += 1
        if elapsed >= 600 or self.capture.overrun:
            self.finish_take()

    def finish_take(self):
        if self.capture is None:
            return
        self.timer.stop()
        self.capture.close()
        peak_db = 20 * np.log10(self.capture.peak + 1e-9)
        message = f"Recorded {self.capture.samples / self.source.sr:.1f} s · peak {peak_db:.1f} dBFS. "
        if self.capture.overrun:
            message += "Audio buffer overflowed: redo this take."
        elif self.capture.peak >= .99:
            message += "WARNING: possible clipping. Lower gain and redo."
        else:
            message += "Keep if you played the chart correctly, even if notes were soft."
        self.status.setText(message)
        self._buttons()

    def keep_take(self):
        if self.capture is None or self.capture.file is not None or self.capture.overrun or not self.capture.samples:
            return
        take = self.plan[self.index]
        path = self.capture.path.with_name(f"{take.exercise}_t{take.take}.wav")
        meta = dict(exercise=take.exercise, take=take.take, sr=self.source.sr,
                    input=self.source.label, recorded_at=datetime.now().isoformat(timespec="seconds"),
                    regimen=self.session_regimen, condition=take.condition, strength=take.strength,
                    technique=self.technique.currentText(), interval_s=take.interval, count_in_s=2,
                    duration_s=self.capture.samples / self.source.sr, peak=self.capture.peak,
                    purpose="evaluation", source="gui_exercise_recorder")
        if take.chords:
            meta.update(chords=take.items, shapes=[{str(i): f for i, f in s.items()} for s in chord_shapes(take.items)])
        else:
            meta["notes"] = take.items
        temporary = path.with_suffix(".json.tmp")
        try:
            temporary.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
            self.capture.path.replace(path)
            self.capture.path = path
            temporary.replace(path.with_suffix(".json"))
        except OSError as exc:
            self.status.setText(f"Could not finish saving: {exc}. Audio is retained; retry Keep or end the session.")
            return
        self.saved_paths.append(path)
        self.capture = None
        self.index += 1
        self._prompt()

    def redo_take(self):
        if self.capture:
            self.capture.close()
            self.capture.path.unlink(missing_ok=True)
            self.capture = None
        self._prompt()

    def skip_take(self):
        self.redo_take()
        self.index += 1
        self._prompt()

    def end_session(self):
        self.timer.stop()
        if self.capture:
            self.capture.close()
            # Unconfirmed recordings remain identifiable for recovery, with no labels.
            self.capture = None
        self.index = len(self.plan)
        self._prompt()
