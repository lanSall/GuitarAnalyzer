"""Write local setup/device diagnostics without recording or opening an input stream."""
import argparse
from datetime import datetime
import json
from pathlib import Path

from guitar_hmi.diagnostics import diagnostic_report, initialize_logging, save_diagnostic_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analyzer', default='cnn_plucks_v6')
    parser.add_argument('--no-audio', action='store_true', help='skip device enumeration')
    parser.add_argument('--json', action='store_true', help='print the full report')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    from guitar_hmi.analyzer_options import PRESETS
    if args.analyzer not in PRESETS:
        parser.error('Unknown analyzer')
    initialize_logging('doctor')
    report = diagnostic_report(args.analyzer, audio=not args.no_audio)
    path = args.output or Path(__file__).parent / 'logs' / f'diagnostics-{datetime.now():%Y%m%d-%H%M%S}.json'
    save_diagnostic_report(report, path)
    print(json.dumps(report, indent=2) if args.json else f'Diagnostic report saved: {path.resolve()}')
    for error in report['errors']:
        print(error)
    return 0 if report['healthy'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
