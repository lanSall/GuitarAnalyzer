"""Compare selected guitar models on verified recordings or synthetic stress audio."""
if __name__ == '__main__':
    from guitar_hmi.diagnostics import initialize_logging
    initialize_logging('benchmark')

import argparse
from pathlib import Path
import sys

from guitar_hmi.analyzer_options import ANALYZERS, DEFAULT_ANALYZER
from guitar_hmi.benchmark import run_benchmark, save_report, scan_recordings
from guitar_hmi.review_files import REVIEW_DIR


def main():
    from guitar_hmi.diagnostics import initialize_logging
    initialize_logging('benchmark')
    if hasattr(sys.stdout,'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--analyzer',choices=list(ANALYZERS),default=DEFAULT_ANALYZER)
    ap.add_argument('--profiles',choices=list(ANALYZERS),nargs='+')
    ap.add_argument('--source',choices=['verified','synthetic'],default='verified')
    ap.add_argument('--dir',type=Path,default=REVIEW_DIR)
    ap.add_argument('--files',type=Path,nargs='+',help='headless: select these WAVs instead of scanning the folder')
    ap.add_argument('--partition',choices=['development','holdout'],default='development')
    ap.add_argument('--events',type=int,default=24,help='plucks per synthetic scenario (6–200)')
    ap.add_argument('--seed',type=int,default=1)
    ap.add_argument('--tolerance-ms',type=int,default=50)
    ap.add_argument('--headless',action='store_true',help='run immediately without opening the benchmark window')
    ap.add_argument('--report',type=Path,help='headless: new report filename; existing reports are preserved')
    args=ap.parse_args()
    if not 1 <= args.tolerance_ms <= 250 or not 6 <= args.events <= 200 or not 0 <= args.seed <= 2147483647:
        ap.error('Use 1–250 ms tolerance, 6–200 plucks per scenario, and a seed from 0–2147483647')
    profiles=args.profiles or [args.analyzer]
    if args.headless:
        if args.report and args.report.exists():
            ap.error('That report already exists; choose a new filename')
        try:
            scanned=scan_recordings(args.dir,args.partition) if args.source=='verified' and not args.files else None
            if scanned:
                print(f'Skipped {len(scanned["skipped"])} draft/other-partition labels; {len(scanned["invalid"])} invalid takes.')
                for invalid in scanned['invalid']:
                    print(f'Invalid: {invalid["path"]}: {invalid["error"]}')
            report=run_benchmark(profiles,paths=args.files or [x['path'] for x in (scanned or {}).get('takes',[])],
                partition=args.partition,synthetic=args.source=='synthetic',events=args.events,seed=args.seed,
                tolerance_ms=args.tolerance_ms,
                progress=lambda percent,text: print(f'{percent}% {text}',flush=True) if percent%10==0 else None)
            path=save_report(report,args.report)
            for profile,result in report['profiles'].items():
                c=result['counts']
                print(f'{profile}: {c["position_correct"]}/{c["expected"]} exact; '
                      f'{c["missed"]} missed, {c["extra"]} extra, {c["matched_wrong_pitch"]} wrong pitch, '
                      f'{c["correct_pitch_wrong_position"]} wrong position')
            print('Saved',path)
        except (OSError,ValueError,RuntimeError) as exc:
            ap.error(str(exc))
        return
    if args.files or args.report:
        ap.error('--files and --report require --headless')
    from PySide6.QtWidgets import QApplication
    from guitar_hmi.benchmark_window import BenchmarkWindow
    app=QApplication(sys.argv)
    window=BenchmarkWindow(profiles,args.dir,args.source,args.partition,args.events,args.seed,args.tolerance_ms)
    try:
        window.show()
        code = app.exec()
    finally:
        window.shutdown()
    sys.exit(code)


if __name__=='__main__':
    main()
