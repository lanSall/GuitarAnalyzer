"""Listening and playhead updates for the annotation editor."""
from __future__ import annotations
from typing import TYPE_CHECKING
from PySide6.QtWidgets import QMessageBox

if TYPE_CHECKING:
    from .annotation_editor import AnnotationEditor


def listen(editor: AnnotationEditor, audio_factory) -> None:
    if editor._previewing:
        editor._stop_preview()
        return
    editor._stop_preview()
    try:
        lo, hi = editor._preview_bounds()
        if hi <= lo:
            return
        editor._preview = audio_factory(editor.audio[lo:hi], editor.sr,
                                     speed=editor.listen_speed.currentData())
        editor._preview.start()
        editor._preview_lo = lo
        editor._previewing = True
        editor.listen_btn.setText("Stop listening")
        for playhead in editor.playheads:
            playhead.setPos(lo / editor.sr)
            playhead.show()
        editor._preview_timer.start()
    except (OSError, RuntimeError) as exc:
        editor._stop_preview()
        QMessageBox.warning(editor, "Could not play this section", str(exc))

def update_preview(editor: AnnotationEditor) -> None:
    if editor._preview is None:
        return
    try:
        position = (editor._preview_lo + editor._preview.position_samples()) / editor.sr
        for playhead in editor.playheads:
            playhead.setPos(position)
        if editor._preview.finished:
            repeat = editor.loop_listen.isChecked()
            editor._stop_preview(hide=False)
            if repeat:
                editor._listen()
    except (OSError, RuntimeError) as exc:
        editor._stop_preview()
        QMessageBox.warning(editor, "Could not play this section", str(exc))

def stop_preview(editor: AnnotationEditor, *, hide: bool = True) -> None:
    editor._auto_listen_timer.stop()
    editor._preview_timer.stop()
    if editor._preview is not None:
        editor._preview.close()
        editor._preview = None
    editor._previewing = False
    if hasattr(editor, "listen_btn"):
        editor.listen_btn.setText("Listen around cursor")
    if hide:
        for playhead in getattr(editor, "playheads", []):
            playhead.hide()
