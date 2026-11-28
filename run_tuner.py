"""Launch the chromatic tuner (separate from the live tab monitor).

    python run_tuner.py --device "USB Audio CODEC" --channel 1
"""
import argparse
import os
import sys


def main():
    from guitar_hmi.diagnostics import initialize_logging
    initialize_logging('tuner')
    ap = argparse.ArgumentParser(description="Chromatic guitar tuner")
    ap.add_argument("--device", help="input device index or (partial) name")
    ap.add_argument("--channel", type=int, default=0,
                    help="0-based input channel (UM2 instrument input is usually 1)")
    ap.add_argument("--sr", type=int, default=48000)
    ap.add_argument("--asio", action="store_true", help="enable ASIO devices")
    ap.add_argument("--list-devices", action="store_true")
    args = ap.parse_args()

    if args.asio:
        os.environ["SD_ENABLE_ASIO"] = "1"
    if args.list_devices:
        import sounddevice as sd
        print(sd.query_devices())
        return

    from PySide6.QtWidgets import QApplication

    from guitar_hmi.sources import LiveSource
    from guitar_hmi.tuner import TunerWindow

    device = int(args.device) if args.device and args.device.isdigit() else args.device
    source = LiveSource(args.sr, device, args.channel)
    app = QApplication(sys.argv)
    window = TunerWindow(source)
    try:
        window.resize(600, 540)
        window.show()
        window.start()
        code = app.exec()
    finally:
        window.shutdown()
    sys.exit(code)


if __name__ == "__main__":
    main()
