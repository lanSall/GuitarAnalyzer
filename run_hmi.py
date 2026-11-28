"""Launch the real-time guitar string monitor.

    python run_hmi.py                         # built-in simulated guitar
    python run_hmi.py --source live --list-devices
    python run_hmi.py --source live --device "UM2" --channel 1
    python run_hmi.py --source file --file recording.wav
    python run_hmi.py --model                 # let the trained model pick the string (models/string_model.pt)
    python run_hmi.py --model --chords fit    # chord shapes from the template fit instead of the chord model
    python run_hmi.py --model --mode picking  # every pluck is one note (or --mode chords: every pluck a strum)
"""
import argparse
import os
import sys


def main():
    from guitar_hmi.diagnostics import initialize_logging
    initialize_logging('live-monitor')
    ap = argparse.ArgumentParser(description="Real-time per-string guitar monitor")
    ap.add_argument("--source", choices=["sim", "live", "file"], default="sim")
    ap.add_argument("--device", help="input device index or (partial) name, for --source live")
    ap.add_argument("--channel", type=int, default=0, help="0-based input channel (UM2 instrument input is usually 1)")
    ap.add_argument("--sr", type=int, default=48000, help="sample rate for live input")
    ap.add_argument("--asio", action="store_true", help="enable ASIO devices (lowest latency on Windows)")
    ap.add_argument("--list-devices", action="store_true")
    ap.add_argument("--json", action="store_true", help="with --list-devices: print input devices as JSON")
    ap.add_argument("--file", help="WAV/FLAC file for --source file")
    ap.add_argument("--seed", type=int, help="simulator random seed")
    ap.add_argument("--snapshot", help="save a screenshot to this path after --snapshot-after seconds, then exit")
    ap.add_argument("--snapshot-after", type=float, default=8.0)
    ap.add_argument("--model", nargs="?", const="", metavar="PATH",
                    help="use the trained string model (default models/string_model.pt)")
    ap.add_argument("--chords", choices=["auto", "model", "fit", "dsp"], default="auto",
                    help="with --model: chord shapes from the chord model, the template fit, or the DSP "
                         "(auto = model if models/chord_model.pt exists, else fit)")
    ap.add_argument("--mode", choices=["auto", "chords", "picking"], default="auto",
                    help="chords: every pluck is a strum; picking: every pluck is one note; "
                         "auto: decide from how many pitches are heard (can also be switched in the window)")
    from guitar_hmi.analyzer_options import ANALYZERS, DEFAULT_ANALYZER, make_analyzer
    ap.add_argument("--analyzer", choices=list(ANALYZERS), help="explicit analyzer selection; overrides legacy --model selection")
    args = ap.parse_args()

    if args.asio:
        os.environ["SD_ENABLE_ASIO"] = "1"
    if args.list_devices:
        import sounddevice as sd

        if args.json:
            import json

            apis = sd.query_hostapis()
            print(json.dumps([
                {"index": d["index"], "name": d["name"], "hostapi": apis[d["hostapi"]]["name"],
                 "channels": d["max_input_channels"]}
                for d in sd.query_devices() if d["max_input_channels"] > 0
            ]))
        else:
            print(sd.query_devices())
        return

    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    from guitar_hmi.sources import FileSource, LiveSource, SimulatedSource
    from guitar_hmi.ui import MainWindow

    if args.source == "live":
        device = int(args.device) if args.device and args.device.isdigit() else args.device
        source = LiveSource(args.sr, device, args.channel)
    elif args.source == "file":
        if not args.file:
            ap.error("--source file needs --file")
        source = FileSource(args.file, args.channel)
    else:
        source = SimulatedSource(48000, args.seed)

    kind = args.analyzer or ("trained" if args.model is not None else DEFAULT_ANALYZER)
    try:
        analyzer = make_analyzer(kind, source.sr, args.model or None, args.chords)
    except (ValueError, OSError) as exc:
        ap.error(str(exc))
    analyzer.mode = "picking" if getattr(analyzer, "picking_only", False) else args.mode
    if args.source == 'live':
        analyzer.diagnostic_history_limit = 4096

    app = QApplication(sys.argv)
    window = MainWindow(source, analyzer)
    try:
        window.resize(1400, 920)
        window.show()
        window.start()
        if args.snapshot:
            QTimer.singleShot(int(args.snapshot_after * 1000), lambda: (window.grab().save(args.snapshot), app.quit()))
        code = app.exec()
    finally:
        window.shutdown()
    sys.exit(code)


if __name__ == "__main__":
    main()
