"""Record a take, then replay it through a fresh analyzer (not a frozen fretboard)."""
import threading
import time
import copy
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSlider,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from .review_files import REVIEW_DIR, read_audio, save_snapshot, trash_recording
from .sources import MemorySource
from .audio_preview import AudioPreview
from .recording_waveform import RecordingWaveform
from .ui import MainWindow

MAX_TAPE_S = 10 * 60
BTN = "QPushButton { background: #1f2937; border: 1px solid #334155; padding: 4px 10px; }"
BTN_REC = "QPushButton { background: #7f1d1d; border: 1px solid #ef4444; padding: 4px 10px; }"


class ReviewWindow(MainWindow):
    """Live capture with pause, then each Play rebuilds the analyzer on the tape."""

    def __init__(self, live, make_analyzer):
        self.live = live
        self.make_analyzer = make_analyzer
        self.tape_chunks = []
        self.tape_samples = 0
        self.capturing = False
        self._tape_lock = threading.Lock()
        self._tape_full = False
        self._dirty = False
        self._segments = []
        self._play_run = None
        self._saved_playback = None
        self.last_saved = None
        self.play_source = None
        self._preview = None
        self._playback_suspended = False
        self._wave_chunk_count = 0
        self._wave_updated_at = 0.
        super().__init__(live, make_analyzer(), sheet=False)
        self.setWindowTitle("Review / record audio")
        live.on_block = self._on_block
        bar = self._build_transport()
        self.centralWidget().layout().insertLayout(0, bar)
        self._build_waveform()
        for key, callback in (("R", self._toggle_record), ("P", self._play),
                              ("V", self._listen_section), ("L", self._label_plucks),
                              ("J", lambda: self._jump_detection(-1)),
                              ("K", lambda: self._jump_detection(1))):
            self._shortcut(key, callback)
        self._shortcut("Ctrl+O", self._open_recording, plain=False)
        self._shortcut("Ctrl+S", self._save_waveform, plain=False)
        self.preview_timer = QTimer(self)
        self.preview_timer.setInterval(16)
        self.preview_timer.timeout.connect(self._preview_tick)
        self._refresh_buttons()

    def _build_transport(self):
        bar = QVBoxLayout()
        bar.setSpacing(3)
        row = QHBoxLayout()
        self.open_btn = QPushButton("Open…")
        self.open_btn.setStyleSheet(BTN)
        self.open_btn.clicked.connect(self._open_recording)
        self.rec_btn = QPushButton("Record")
        self.rec_btn.setStyleSheet(BTN)
        self.rec_btn.clicked.connect(self._record)
        self.pause_rec_btn = QPushButton("Pause recording")
        self.pause_rec_btn.setStyleSheet(BTN)
        self.pause_rec_btn.clicked.connect(self._pause_recording)
        self.play_btn = QPushButton("Replay model [P]")
        self.play_btn.setToolTip("Start analysis from the beginning, including all preceding ringing context. Space pauses/resumes this run.")
        self.play_btn.setStyleSheet(BTN)
        self.play_btn.clicked.connect(self._play)
        self.pause_play_btn = QPushButton("Pause playback")
        self.pause_play_btn.setStyleSheet(BTN)
        self.pause_play_btn.clicked.connect(self._pause_playback)
        self.clear_btn = QPushButton("Clear tape")
        self.clear_btn.setStyleSheet(BTN)
        self.clear_btn.clicked.connect(self._clear)
        self.delete_btn = QPushButton("Delete tape…")
        self.delete_btn.setStyleSheet(BTN)
        self.delete_btn.setToolTip("Move this saved recording, notes and pluck labels to the Recycle Bin. Unsaved tapes are discarded after confirmation.")
        self.delete_btn.clicked.connect(self._delete_tape)
        self.save_btn = QPushButton("Save WAV + notes")
        self.save_btn.setStyleSheet(BTN)
        self.save_btn.clicked.connect(self._save_waveform)
        self.save_btn.setToolTip(f"Save the original audio and model details separately from training data: {REVIEW_DIR}")
        self.label_btn = QPushButton("Label actual plucks…")
        self.label_btn.setStyleSheet(BTN)
        self.label_btn.setToolTip("Mark actual attack times, strings and frets on a saved review copy")
        self.label_btn.clicked.connect(self._label_plucks)
        self.speakers = QCheckBox("Speakers")
        self.speakers.setChecked(True)
        self.speakers.setToolTip("Play the tape on the default output while the tab runs")
        self.speakers.toggled.connect(self._playback_settings_changed)
        self.speed = QSlider(Qt.Horizontal)
        self.speed.setRange(25, 200)
        self.speed.setValue(100)
        self.speed.setTickInterval(25)
        self.speed.setTickPosition(QSlider.TicksBelow)
        self.speed.setFixedWidth(180)
        self.speed.setToolTip(
            "Playback speed. The model always hears the original recording; "
            "slower/faster only changes how quickly you watch and listen "
            "(tape-style: pitch on the speakers follows speed)."
        )
        self.speed.valueChanged.connect(self._speed_label)
        self.speed_label = QLabel("1.00×")
        self.speed_label.setFixedWidth(48)
        self.progress = QLabel("Empty tape")
        self.progress.setStyleSheet("color: #38bdf8; font-family: Consolas;")
        self.status = QLabel("Open a recording or Record a new take, then Play through model.")
        self.status.setWordWrap(True)
        self.status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.status.setStyleSheet("color: #94a3b8;")
        self.status.setFont(QFont("Segoe UI", 11))
        for w in (self.open_btn, self.rec_btn, self.pause_rec_btn, self.play_btn,
                  self.pause_play_btn, self.save_btn, self.clear_btn, self.delete_btn):
            row.addWidget(w)
        row.addStretch()
        bar.addLayout(row)
        playback = QHBoxLayout()
        for w in (self.label_btn, self.speakers, QLabel("Speed"), self.speed, self.speed_label):
            playback.addWidget(w)
        playback.addWidget(self.progress, 1)
        bar.addLayout(playback)
        notes = QHBoxLayout()
        self.take_name = QLineEdit()
        self.take_name.setPlaceholderText("Recording name (optional)")
        self.take_name.setMinimumWidth(140)
        self.take_name.setMaximumWidth(180)
        self.test_notes = QLineEdit()
        self.test_notes.setPlaceholderText("What you played / what went wrong (e.g. low E ringing, soft G missed at 3 s)")
        for edit in (self.take_name, self.test_notes):
            edit.textChanged.connect(self._notes_changed)
            edit.setStyleSheet("background: #111827; color: #e2e8f0; padding: 4px;")
        notes.addWidget(self.take_name)
        notes.addWidget(self.test_notes, 1)
        bar.addLayout(notes)
        bar.addWidget(self.status)
        return bar

    def _build_waveform(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(4, 0, 4, 4)
        self.waveform = RecordingWaveform(self.live.sr)
        self.waveform.cursor_requested.connect(self._set_cursor)
        layout.addWidget(self.waveform, 1)
        row = QHBoxLayout()
        row.addWidget(QLabel("Cursor"))
        self.listen_cursor = QDoubleSpinBox()
        self.listen_cursor.setRange(0, MAX_TAPE_S)
        self.listen_cursor.setDecimals(3)
        self.listen_cursor.setSingleStep(.01)
        self.listen_cursor.setSuffix(" s")
        self.listen_cursor.valueChanged.connect(self._cursor_changed)
        row.addWidget(self.listen_cursor)
        self.listen_before, self.listen_after = QDoubleSpinBox(), QDoubleSpinBox()
        for title, spin, default in (("Before", self.listen_before, .15), ("After", self.listen_after, .45)):
            spin.setRange(.01, 10)
            spin.setDecimals(2)
            spin.setValue(default)
            spin.setSuffix(" s")
            spin.valueChanged.connect(self._cursor_changed)
            row.addWidget(QLabel(title))
            row.addWidget(spin)
        self.listen_button = QPushButton("Listen section [V]")
        self.listen_button.clicked.connect(self._listen_section)
        self.listen_button.setToolTip("Audition original audio around the yellow cursor. Pauses model playback without resetting its context.")
        row.addWidget(self.listen_button)
        self.loop_section = QCheckBox("Repeat")
        row.addWidget(self.loop_section)
        fit = QPushButton("Fit")
        fit.clicked.connect(lambda: self.waveform.fit_recording())
        row.addWidget(fit)
        zoom = QPushButton("Zoom")
        zoom.clicked.connect(lambda: self.waveform.zoom_to(self.listen_cursor.value(),
            self.listen_before.value(), self.listen_after.value()))
        row.addWidget(zoom)
        row.addStretch()
        layout.addLayout(row)
        self.waveform_tab_index = self.diagnostics.addTab(panel, "Recording waveform")
        self.diagnostics.setCurrentWidget(panel)
        self._cursor_changed()

    def _toggle_record(self):
        if self.capturing:
            self._pause_recording()
        else:
            self._record()

    def _space_action(self):
        if self._preview is not None:
            self._stop_listening()
        elif self.capturing:
            self._pause_recording()
        elif self.play_source and not self.play_source.finished:
            self._pause_playback()
        elif self.tape_samples:
            self._play()

    def _shortcut_help(self):
        QMessageBox.information(self, "Review / record shortcuts",
            "Space — pause recording, stop section listening, or pause/resume model playback\n"
            "R — record / pause recording (appends to the take)\n"
            "P — replay the entire take through a fresh model\n"
            "V — listen / stop the section at the yellow cursor\n"
            "J / K — previous / next detected pluck\n"
            "L — open Label actual plucks\n"
            "Ctrl+O / S / E — open / save WAV and notes / export detected tab\n"
            "F — follow latest / hold scrolling; analysis continues\n"
            "Ctrl+1 / 2 / 3 — toggle fretboard / tab / diagnostics\n\n"
            "Letter and Space shortcuts are disabled while typing.\n"
            "The yellow cursor selects listening audio, not the model start time.\n"
            "Detected plucks are predictions; verify actual attacks in the labeler.")

    def _inspect_time(self, seconds):
        super()._inspect_time(seconds)
        self._set_cursor(seconds)

    def _jump_detection(self, direction):
        cursor = self.listen_cursor.value()
        notes = self.analyzer.tab.notes
        candidates = [n.time for n in notes if (n.time - cursor) * direction > .001]
        if candidates:
            self._inspect_time(min(candidates) if direction > 0 else max(candidates))

    def _set_cursor(self, seconds):
        self.diagnostics.setCurrentIndex(self.waveform_tab_index)
        self.listen_cursor.setValue(min(self._tape_s(), max(0, seconds)))

    def _cursor_changed(self, *_):
        self._stop_listening()
        cursor = self.listen_cursor.value()
        self.waveform.cursor.setPos(cursor)
        self.waveform.region.setRegion((max(0, cursor - self.listen_before.value()),
            min(self._tape_s(), cursor + self.listen_after.value())))

    def _sync_waveform(self, reset=False, force=False):
        if reset:
            self.waveform.reset()
            self._wave_chunk_count = 0
        if not force and time.monotonic() - self._wave_updated_at < .1:
            return
        with self._tape_lock:
            chunks = self.tape_chunks[self._wave_chunk_count:]
            self._wave_chunk_count = len(self.tape_chunks)
        if chunks or reset:
            for chunk in chunks:
                self.waveform.append(chunk)
            self.waveform.refresh(fit=reset or self.capturing)
            self.listen_cursor.setMaximum(self._tape_s())
            if reset:
                self.listen_cursor.setValue(0)
                self._cursor_changed()
        self._wave_updated_at = time.monotonic()
        self.waveform.set_detections(n.time for n in self.analyzer.tab.notes)

    def _stop_listening(self):
        if self._preview is not None:
            self._preview.close()
            self._preview = None
        if hasattr(self, "preview_timer"):
            self.preview_timer.stop()
        if hasattr(self, "listen_button"):
            self.listen_button.setText("Listen section [V]")

    def _listen_section(self):
        if self._preview is not None:
            self._stop_listening()
            return
        if self.capturing or not self.tape_samples:
            return
        if self.play_source and not self.play_source.finished and not self._playback_suspended:
            self.play_source.pause(True)
            self.play_source.stop()  # Release the output device for the preview.
            self._playback_suspended = True
        self.live.stop()
        self._sync_waveform(force=True)
        cursor, sr = self.listen_cursor.value(), self.live.sr
        self._preview_start = max(0, round((cursor-self.listen_before.value())*sr))
        end = min(self.tape_samples, round((cursor+self.listen_after.value())*sr))
        if end <= self._preview_start:
            return
        self._preview = AudioPreview(self._tape()[self._preview_start:end], sr, self._speed_value())
        try:
            self._preview.start()
        except RuntimeError as exc:
            self._stop_listening()
            self.status.setText(f"Could not listen: {exc}")
            self._refresh_buttons()
            return
        self.listen_button.setText("Stop listening [V]")
        self.waveform.set_position(self._preview_start/sr, "Listening")
        self.diagnostics.setCurrentIndex(self.waveform_tab_index)
        self.preview_timer.start()
        self.status.setText("Listening to selected audio. Model playback is paused; Space stops listening.")
        self._refresh_buttons()

    def _preview_tick(self):
        if self._preview is None:
            return
        try:
            position = self._preview.position_samples()
        except RuntimeError as exc:
            self._stop_listening()
            self.status.setText(f"Listening stopped: {exc}")
            return
        self.waveform.set_position((self._preview_start + position)/self.live.sr, "Listening")
        if self._preview.finished:
            repeat = self.loop_section.isChecked()
            self._stop_listening()
            if repeat:
                self._listen_section()

    def start(self):
        # Opening a saved file must work without an available microphone.
        if not self.tape_samples:
            self.source_label.setText("Review audio — input starts when you press Record")
        self.timer.start(16)

    def _set_mode(self, index):
        super()._set_mode(index)
        if self.play_source and self._play_run:
            self._play_run["mode_changes"].append(dict(
                at_sample=self.play_source.ring.total, mode=self.analyzer.mode))
            self._dirty = True

    def _notes_changed(self, *_):
        if self.tape_samples:
            self._dirty = True

    def _open_recording(self):
        start = str(REVIEW_DIR if REVIEW_DIR.exists() else REVIEW_DIR.parent)
        path, _ = QFileDialog.getOpenFileName(self, "Open a recording", start, "Audio (*.wav *.flac)")
        if path:
            try:
                self.load_audio_file(path)
            except (OSError, ValueError, RuntimeError) as exc:
                QMessageBox.warning(self, "Could not open recording", str(exc))

    def load_audio_file(self, path):
        # Read first: a bad file must not destroy the current take.
        audio, origin, previous = read_audio(path, self.live.sr)
        original = Path(path).resolve()
        saved_local = bool(previous and original.is_relative_to(REVIEW_DIR.resolve())
            and previous.get('sample_rate') == self.live.sr)
        if not self._confirm_discard():
            return False
        self._stop_playback()
        self.live.stop()
        self.live.reset_ring()
        self.source = self.live
        with self._tape_lock:
            self.capturing = False
            self.tape_chunks = [audio]
            self.tape_samples = len(audio)
            self._tape_full = False
            self._segments = (copy.deepcopy(previous['segments']) if saved_local
                and isinstance(previous.get('segments'), list) else
                [dict(origin, start_sample=0, end_sample=len(audio))])
        self._play_run = None
        self._saved_playback = copy.deepcopy(previous.get('last_playback')) if saved_local else None
        self.analyzer = self.make_analyzer()
        self.analyzer.mode = self.mode_box.currentData()
        self._reset_display()
        self._sync_waveform(reset=True, force=True)
        self.listen_cursor.setValue(0)
        self.take_name.setText((previous or {}).get("name", ""))
        self.test_notes.setText((previous or {}).get("test_notes", ""))
        self._dirty = False  # The imported waveform already exists on disk.
        self.last_saved = original if saved_local else None
        self.rec_btn.setStyleSheet(BTN)
        self.source_label.setText(f"Opened: {Path(origin['path']).name}")
        self.source_label.setToolTip(origin["path"])
        self.status.setText(f"Loaded {self._tape_s():.1f} s. Play through model, or save a review copy.")
        self._refresh_buttons()
        return True

    def _review_metadata(self):
        run = self._play_run
        playback = copy.deepcopy(self._saved_playback)
        if run:
            analyzer, source = run["analyzer"], run["source"]
            playback = dict(started_at=run["started_at"], settings=run["settings"],
                            completed=run["completed"], speed=run["speed"],
                            speakers_requested=run["speakers"], output=source.label,
                            played_through_s=min(source.pos, self.tape_samples) / self.live.sr,
                            mode_changes=list(run["mode_changes"]),
                            playback_changes=list(run.get("playback_changes", [])),
                            predictions_are_ground_truth=False,
                            predicted_notes=[dict(time_s=float(n.time), end_s=n.end,
                                positions=[dict(string=6-int(i), fret=int(f)) for i, f in sorted(n.frets.items())])
                                for n in analyzer.tab.notes])
        with self._tape_lock:
            segments = [dict(s) for s in self._segments]
        return dict(test_notes=self.test_notes.text().strip(), segments=segments,
                    recording_pauses_omitted=True,
                    selected_analyzer=self._settings(self.analyzer), last_playback=playback)

    def _settings(self, analyzer):
        return dict(getattr(analyzer, "review_settings", {}), name=analyzer.name,
                    mode=analyzer.mode, sample_rate=self.live.sr)

    def _save_waveform(self):
        if not self.tape_samples:
            return False
        if self.capturing:
            self.status.setText("Pause recording before saving the WAV.")
            return False
        try:
            path = save_snapshot(self._tape(), self.live.sr, self._review_metadata(),
                                 name=self.take_name.text(), existing_path=self.last_saved)
        except (OSError, ValueError, RuntimeError) as exc:
            QMessageBox.warning(self, "Could not save recording", str(exc))
            return False
        self.last_saved = path
        self._dirty = False
        self.status.setText(f"Saved in review_recordings: {path.parent.name}")
        self.status.setToolTip(str(path.parent))
        self._log(f"Saved review: {path}", "#4ade80")
        self._refresh_buttons()
        return True

    def _label_plucks(self):
        if self.capturing or not self.tape_samples:
            return
        if (self.last_saved is None or self._dirty) and not self._save_waveform():
            return
        self._stop_playback()
        self.live.stop()
        try:
            from .annotation_editor import AnnotationEditor
            selected = getattr(self.analyzer, "review_settings", {}).get("kind")
            from .analyzer_options import CONTINUOUS_ANALYZERS, DEFAULT_ANALYZER
            suggestions = selected if selected in CONTINUOUS_ANALYZERS else DEFAULT_ANALYZER
            editor = AnnotationEditor(self.last_saved, self.test_notes.text(), self,
                                      suggestion_profile=suggestions)
            trimmed = []
            editor.trimmed_copy_saved.connect(trimmed.append)
            try:
                editor.exec()
            finally:
                editor.shutdown()
                editor.deleteLater()
            if trimmed:
                self.load_audio_file(trimmed[-1])
        except (OSError, ValueError, RuntimeError) as exc:
            QMessageBox.warning(self, "Could not open attack labels", str(exc))

    def _confirm_discard(self):
        if not self._dirty or not self.tape_samples:
            return True
        answer = QMessageBox.question(self, "Save this review?", "Save the recording and test notes before replacing or closing it?",
                                      QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel,
                                      QMessageBox.Save)
        if answer == QMessageBox.Save:
            return self._save_waveform()
        return answer == QMessageBox.Discard

    def _speed_value(self):
        return self.speed.value() / 100.0

    def _speed_label(self, *_):
        self.speed_label.setText(f"{self._speed_value():.2f}×")
        self._playback_settings_changed()

    def _playback_settings_changed(self, *_):
        self._stop_listening()
        source = self.play_source
        if not source or source.finished:
            return
        paused = source._paused or self._playback_suspended
        source.stop()
        source.speed = self._speed_value()
        source.speakers = self.speakers.isChecked()
        if self._play_run:
            self._play_run.setdefault("playback_changes", []).append(dict(
                at_sample=min(source.pos, self.tape_samples), speed=source.speed,
                speakers=source.speakers))
            self._dirty = True
        if paused:
            source.pause(True)
            self._playback_suspended = True
        else:
            source.start()  # Same source/ring and analyzer; no preceding context is lost.
            self.source_label.setText(source.label)

    def _on_block(self, x):
        # Audio thread: only mutate capture data. The UI timer handles notifications.
        with self._tape_lock:
            if not self.capturing:
                return
            remaining = max(0, int(MAX_TAPE_S * self.live.sr) - self.tape_samples)
            if remaining:
                chunk = x[:remaining].copy()
                self.tape_chunks.append(chunk)
                self.tape_samples += len(chunk)
                self._dirty = True
                if self._segments:
                    self._segments[-1]["end_sample"] = self.tape_samples
            if self.tape_samples >= MAX_TAPE_S * self.live.sr:
                self.capturing = False
                self._tape_full = True

    def _tape(self):
        with self._tape_lock:
            chunks = list(self.tape_chunks)
        return np.concatenate(chunks) if chunks else np.zeros(0, np.float32)

    def _tape_s(self):
        return self.tape_samples / max(self.live.sr, 1)

    def _record(self):
        self._stop_listening()
        if self.capturing or self.tape_samples >= MAX_TAPE_S * self.live.sr:
            return
        if self.source is not self.live or self.live._stream is None:
            self._stop_playback()
            try:
                self._start_live()
            except (OSError, RuntimeError) as exc:
                QMessageBox.warning(self, "Could not start recording", str(exc))
                return
        with self._tape_lock:
            self._play_run = None  # The tape is about to change; old predictions no longer match.
            self._saved_playback = None
            self.last_saved = None
            self._segments.append(dict(kind="live", device=self.live.label,
                channel=getattr(self.live, "channel", None),
                started_at=datetime.now().astimezone().isoformat(timespec="seconds"),
                start_sample=self.tape_samples, end_sample=self.tape_samples))
            self.capturing = True
        self.rec_btn.setStyleSheet(BTN_REC)
        self._refresh_buttons()
        self._log("Recording to tape…", "#f87171")

    def _pause_recording(self):
        with self._tape_lock:
            self.capturing = False
        self.rec_btn.setStyleSheet(BTN)
        self._sync_waveform(force=True)
        self.status.setText(f"Paused. {self._tape_s():.1f} s on tape.")
        self._refresh_buttons()
        self._log(f"Recording paused ({self._tape_s():.1f} s)", "#fbbf24")

    def _play(self):
        with self._tape_lock:
            self.capturing = False
        audio = self._tape()
        if not len(audio):
            self._log("Nothing on tape yet", "#fbbf24")
            return
        self.rec_btn.setStyleSheet(BTN)
        self._stop_playback()
        self.live.stop()
        self.live.reset_ring()
        self._reset_display()
        self.analyzer = self.make_analyzer()
        self.analyzer.mode = self.mode_box.currentData()
        self.analyzer_label.setText(f"Analyzer: {self.analyzer.name}")
        self.play_source = MemorySource(
            audio, self.live.sr, speed=self._speed_value(), speakers=self.speakers.isChecked()
        )
        self.source = self.play_source
        self._play_run = dict(analyzer=self.analyzer, source=self.play_source,
            settings=self._settings(self.analyzer), completed=False,
            started_at=datetime.now().astimezone().isoformat(timespec="seconds"),
            speed=self._speed_value(), speakers=self.speakers.isChecked(), mode_changes=[], playback_changes=[])
        self._dirty = True
        self.play_source.start()
        self.source_label.setText(self.play_source.label)
        self.status.setText(
            f"Playing {self._tape_s():.1f} s at {self._speed_value():.2f}× through a fresh analyzer"
        )
        self._log(f"Play {self._tape_s():.1f} s at {self._speed_value():.2f}× — new analyzer", "#4ade80")
        self._refresh_buttons()
        if not self.timer.isActive():
            self.timer.start(16)

    def _pause_playback(self):
        if not self.play_source or self.play_source.finished:
            return
        if self.play_source._paused:
            self._stop_listening()
            if self._playback_suspended:
                self.play_source.start()
                self._playback_suspended = False
            else:
                self.play_source.pause(False)
            self.status.setText("Playing through the model…")
        else:
            self.play_source.pause(True)
            self.status.setText("Playback paused. Resume continues this run; Play through model starts a new analysis.")
        self._refresh_buttons()

    def _clear(self):
        if not self._confirm_discard():
            return
        self._empty_tape()

    def _delete_tape(self):
        if self.capturing or not self.tape_samples:
            return False
        saved = self.last_saved
        message = (f"Move this recording folder to the Recycle Bin?\n\n{saved.parent}\n\n"
                   "This includes its WAV, notes and pluck labels. Unsaved changes will be discarded."
                   if saved else "Discard this unsaved tape without saving? Any imported source file will be kept.")
        answer = QMessageBox.question(self, "Delete tape?", message,
                                      QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Cancel)
        if answer != QMessageBox.Yes:
            return False
        self._stop_playback()
        self.live.stop()
        if saved is not None:
            try:
                trash_recording(saved, directory=REVIEW_DIR)
            except (OSError, ValueError, RuntimeError) as exc:
                QMessageBox.warning(self, "Could not delete recording", str(exc))
                self._refresh_buttons()
                return False
        self._empty_tape()
        self.source_label.setText("Review audio — no tape loaded")
        self.source_label.setToolTip('')
        self.status.setText("Recording moved to the Recycle Bin." if saved else "Unsaved tape discarded.")
        return True

    def _empty_tape(self):
        with self._tape_lock:
            self.capturing = False
            self.tape_chunks = []
            self.tape_samples = 0
            self._tape_full = False
            self._segments = []
            self._dirty = False
        self._play_run = None
        self.last_saved = None
        self._saved_playback = None
        self._stop_playback()
        self.live.stop()
        self.live.reset_ring()
        self.source = self.live
        self.analyzer = self.make_analyzer()
        self.analyzer.mode = self.mode_box.currentData()
        self.rec_btn.setStyleSheet(BTN)
        self._reset_display()
        self._sync_waveform(reset=True, force=True)
        self.listen_cursor.setValue(0)
        self.take_name.clear()
        self.test_notes.clear()
        self.status.setText("Empty tape. Open a recording or Record a new take.")
        self._refresh_buttons()

    def _stop_playback(self):
        self._stop_listening()
        self._playback_suspended = False
        if self.play_source:
            self.play_source.stop()
            self.play_source = None

    def _start_live(self):
        self._reset_display()
        self.live.reset_ring()
        self.source = self.live
        if self.live._stream is None:
            self.live.start()
        self.source_label.setText(self.live.label)
        self.analyzer = self.make_analyzer()
        self.analyzer.mode = self.mode_box.currentData()
        self.analyzer_label.setText(f"Analyzer: {self.analyzer.name}")

    def _reset_display(self):
        self.fretboard.reset_attacks()
        self.hist_t = deque(maxlen=self.hist_t.maxlen)
        self.hist_lv = deque(maxlen=self.hist_t.maxlen)
        for sid, (item, _) in list(self.strike_items.items()):
            self.timeline.removeItem(item)
        self.strike_items.clear()
        for note_id, (items, _, _) in list(self.tab_items.items()):
            for item in items:
                self.tab_plot.removeItem(item)
        self.tab_items.clear()
        self._detection_signature = None
        self.detected.setRowCount(0)
        self.diagnostics.setTabText(0, "Detected plucks · 0")
        for curve in self.curves:
            curve.setData([], [])
        self.follow.setChecked(True)
        self.log.clear()
        self.chord_label.setText("—")
        self.detail_label.setText("Play through model re-runs analysis on the tape from scratch.")

    def _refresh_buttons(self):
        playing = self.play_source is not None and not self.play_source.finished
        paused_play = playing and self.play_source._paused
        has_tape = self.tape_samples > 0
        self.rec_btn.setEnabled(not self.capturing and self.tape_samples < MAX_TAPE_S * self.live.sr)
        self.pause_rec_btn.setEnabled(self.capturing)
        self.play_btn.setEnabled(has_tape)
        self.pause_play_btn.setEnabled(playing)
        self.pause_play_btn.setText("Resume [Space]" if paused_play else "Pause playback")
        self.clear_btn.setEnabled(has_tape and not self.capturing)
        self.delete_btn.setEnabled(has_tape and not self.capturing)
        self.open_btn.setEnabled(not self.capturing)
        self.save_btn.setEnabled(has_tape and not self.capturing)
        self.label_btn.setEnabled(has_tape and not self.capturing)
        self.listen_button.setEnabled(has_tape and not self.capturing)
        if not has_tape:
            self.progress.setText("Empty tape")
        if self.capturing:
            self.status.setText(f"Recording… {self._tape_s():.1f} s")

    def _tick(self):
        if self._closed:
            return
        super()._tick()
        self._sync_waveform()
        position = min(self.play_source.pos/self.live.sr, self._tape_s()) if self.play_source else 0
        state = "REC" if self.capturing else ("Paused" if self.play_source and self.play_source._paused
            else "Model" if self.play_source else "Ready")
        self.progress.setText(f"{state} · {position:.1f} / {self._tape_s():.1f} s · "
            f"{len(self.analyzer.tab.notes)} plucks" + (" · Unsaved" if self._dirty else ""))
        if self.play_source and self._preview is None and not self._playback_suspended:
            self.waveform.set_position(position, "Model")
        if self._tape_full:
            self._tape_full = False
            self.rec_btn.setStyleSheet(BTN)
            self.status.setText("Tape full (10 min). Recording paused automatically.")
            self._refresh_buttons()
        if self.capturing:
            self.status.setText(f"Recording… {self._tape_s():.1f} s")
        if self.play_source:
            if self.play_source.audio_finished and not self.play_source.finished:
                self.status.setText("Finishing last notes…")
            elif self.play_source.finished:
                if self._play_run:
                    self._play_run["completed"] = True
                    self._dirty = True
                self.play_source.stop()
                self.status.setText(f"Done. {self._tape_s():.1f} s. Play through model to run it again.")
                self._log("Playback finished", "#94a3b8")
                self.play_source = None
                self._refresh_buttons()

    def closeEvent(self, event):
        if self._closed:
            super().closeEvent(event)
            return
        with self._tape_lock:
            self.capturing = False
        if not self._confirm_discard():
            event.ignore()
            self.rec_btn.setStyleSheet(BTN)
            self.status.setText(f"Recording paused. {self._tape_s():.1f} s on tape.")
            self._refresh_buttons()
            return
        super().closeEvent(event)

    def shutdown(self):
        if self._closed:
            return
        with self._tape_lock:
            self.capturing = False
        self.live.on_block = None
        self._stop_playback()
        if self.source is not self.live:
            self.live.stop()
        super().shutdown()
