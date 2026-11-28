"""Explicit cleanup for owned audio streams and Qt graph widgets."""
from typing import Any, Callable


def close_audio_stream(stream: Any, *, abort: bool = False) -> None:
    """Always release a stream, including when a disconnected device rejects stop."""
    if stream is None:
        return
    import sounddevice as sd

    try:
        if abort:
            stream.abort()
        else:
            stream.stop()
    except (OSError, RuntimeError, sd.PortAudioError):
        pass
    finally:
        try:
            stream.close()
        except (OSError, RuntimeError, sd.PortAudioError):
            pass


def close_plot_widgets(owner: Any) -> None:
    """Run pyqtgraph's explicit teardown before Qt destroys parent widgets."""
    import pyqtgraph as pg

    for plot in owner.findChildren(pg.PlotWidget):
        # A parent window may own a modal label dialog, which has its own
        # playback/worker shutdown. Leave that dialog's graphs to its owner.
        if plot.window() is owner.window() and plot.plotItem is not None:
            item = plot.plotItem
            view = item.vb
            # PlotItem.close detaches these objects rather than deleting them.
            # Keep Python references until Qt can dispose them while still alive.
            menus = [menu for menu in (item.ctrlMenu, view.menu) if menu is not None]
            view.close()
            plot.close()
            for menu in menus:
                menu.deleteLater()
            view.deleteLater()
            plot.deleteLater()


def on_app_quit(callback: Callable[[], None]):
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    return app.aboutToQuit.connect(callback) if app is not None else None


def disconnect(connection: Any) -> None:
    if connection is not None:
        from PySide6.QtCore import QObject

        QObject.disconnect(connection)
