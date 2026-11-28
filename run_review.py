"""Open or record a take, replay through a fresh analyzer, save WAV + test notes.

    python run_review.py --device "USB Audio CODEC" --channel 1 --model --mode picking
    python run_review.py --file recording.wav --analyzer cnn_plucks_v6

Close the live monitor first; the UM2 input usually cannot be shared. Playback uses the
default speakers when possible. There is no sheet-music panel — only the scrolling tab.
"""
import argparse
import os
import sys
from pathlib import Path


def main():
    from guitar_hmi.diagnostics import initialize_logging
    initialize_logging('review')
    ap = argparse.ArgumentParser(description="Open, record, replay and save guitar review audio")
    ap.add_argument("--file", type=Path, help="open a WAV/FLAC recording (no microphone needed)")
    ap.add_argument("--cursor", type=float, default=0, help="initial listening cursor in recording seconds")
    ap.add_argument("--device", help="input device index or (partial) name")
    ap.add_argument("--channel", type=int, default=0, help="0-based input channel (UM2 instrument input is usually 1)")
    ap.add_argument("--sr", type=int, default=48000)
    ap.add_argument("--asio", action="store_true", help="enable ASIO devices")
    ap.add_argument("--model", nargs="?", const="", metavar="PATH",
                    help="use the trained string model (default models/string_model.pt)")
    ap.add_argument("--chords", choices=["auto", "model", "fit", "dsp"], default="auto")
    ap.add_argument("--mode", choices=["auto", "chords", "picking"], default="picking")
    from guitar_hmi.analyzer_options import ANALYZERS, DEFAULT_ANALYZER, describe_analyzer, make_analyzer as build_analyzer
    ap.add_argument("--analyzer", choices=list(ANALYZERS), help="explicit analyzer selection")
    args = ap.parse_args()
    if not 0 <= args.cursor <= 600:
        ap.error('Choose a listening cursor from 0 to 600 seconds')

    if args.asio:
        os.environ["SD_ENABLE_ASIO"] = "1"

    from PySide6.QtWidgets import QApplication

    from guitar_hmi.review import ReviewWindow
    from guitar_hmi.sources import LiveSource

    device = int(args.device) if args.device and args.device.isdigit() else args.device
    live = LiveSource(args.sr, device, args.channel)

    def make_analyzer():
        kind = args.analyzer or ("trained" if args.model is not None else DEFAULT_ANALYZER)
        try:
            analyzer = build_analyzer(kind, live.sr, args.model or None, args.chords)
        except (ValueError, OSError) as exc:
            ap.error(str(exc))
        analyzer.mode = "picking" if getattr(analyzer, "picking_only", False) else args.mode
        analyzer.review_settings = describe_analyzer(analyzer, kind, args.model or None, args.chords)
        return analyzer

    app = QApplication(sys.argv)
    window = ReviewWindow(live, make_analyzer)
    try:
        if args.file:
            try:
                window.load_audio_file(args.file)
                window.listen_cursor.setValue(args.cursor)
            except (OSError, ValueError, RuntimeError) as exc:
                ap.error(str(exc))
        window.resize(1400, 920)
        window.show()
        window.start()
        code = app.exec()
    finally:
        window.shutdown()
    sys.exit(code)


if __name__ == "__main__":
    main()
