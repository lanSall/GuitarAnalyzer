"""Bounded local logs and a read-only, audio-free diagnostic report."""
from datetime import datetime
from importlib import metadata
import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import platform
import sys
import threading

from .file_io import atomic_write_json, file_hash

ROOT = Path(__file__).resolve().parents[1]
_configured = False


class _Tee:
    def __init__(self, original, logger, level):
        self.original, self.logger, self.level = original, logger, level
        self.pending = ''

    def write(self, text):
        if self.original is not None:
            self.original.write(text)
        self.pending += text
        while '\n' in self.pending:
            line, self.pending = self.pending.split('\n', 1)
            if line.strip():
                self.logger.log(self.level, line.rstrip())
        return len(text)

    def flush(self):
        if self.original is not None:
            self.original.flush()

    @property
    def encoding(self):
        return getattr(self.original, 'encoding', 'utf-8')

    def isatty(self):
        return self.original.isatty() if self.original is not None else False

    def __getattr__(self, name):
        return getattr(self.original, name)


def initialize_logging(role, *, capture_output=True):
    global _configured
    if _configured or os.environ.get('GUITAR_DISABLE_LOGGING') == '1':
        return None
    directory = Path(os.environ.get('GUITAR_LOG_DIR', ROOT / 'logs'))
    try:
        directory.mkdir(parents=True, exist_ok=True)
        # Each process owns its rotation; remove only older process logs.
        for old in sorted(directory.glob('*.log*'), key=lambda p: p.stat().st_mtime, reverse=True)[19:]:
            try:
                old.unlink()
            except OSError:
                pass
        path = directory / f'{role}-{os.getpid()}.log'
        handler = RotatingFileHandler(path, maxBytes=2_000_000, backupCount=2, encoding='utf-8')
    except OSError:
        # A read-only installation should still be usable.
        return None
    handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(name)s %(message)s'))
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    _configured = True
    logging.info('Starting %s; Python %s; %s', role, platform.python_version(), platform.platform())
    original_hook = sys.excepthook

    def unhandled(kind, value, traceback):
        logging.critical('Unhandled exception', exc_info=(kind, value, traceback))
        if sys.stderr is not None:
            original_hook(kind, value, traceback)

    sys.excepthook = unhandled
    threading.excepthook = lambda args: unhandled(args.exc_type, args.exc_value, args.exc_traceback)
    if capture_output:
        sys.stdout = _Tee(sys.stdout, logging.getLogger('stdout'), logging.INFO)
        sys.stderr = _Tee(sys.stderr, logging.getLogger('stderr'), logging.ERROR)
    return path


def diagnostic_report(kind='cnn_plucks_v6', *, audio=True):
    from .analyzer_options import PRESETS
    preset = PRESETS[kind]
    names = ('numpy', 'sounddevice', 'soundfile', 'PySide6', 'pyqtgraph', 'torch',
             'soxr', 'verovio', 'pymupdf')
    versions = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    weights = []
    for value in preset.checkpoints:
        path = Path(value)
        weights.append(dict(path=str(path.relative_to(ROOT)), exists=path.is_file(),
                            sha256=file_hash(path) if path.is_file() else None))
    report = dict(format='guitar-diagnostics-v1', created_at=datetime.now().astimezone().isoformat(),
                  python=dict(version=platform.python_version(), executable=sys.executable,
                              architecture=platform.machine()), platform=platform.platform(),
                  cpu_count=os.cpu_count(), versions=versions, analyzer=kind, checkpoints=weights,
                  logs=str(Path(os.environ.get('GUITAR_LOG_DIR', ROOT / 'logs'))),
                  audio_devices=None, errors=[])
    if audio:
        try:
            import sounddevice as sd
            apis = sd.query_hostapis()
            report['audio_devices'] = [dict(index=i, name=d['name'], hostapi=apis[d['hostapi']]['name'],
                inputs=d['max_input_channels'], outputs=d['max_output_channels'])
                for i, d in enumerate(sd.query_devices())]
        except Exception as exc:
            report['errors'].append(f'Audio enumeration: {exc}')
    if any(value is None for value in versions.values()):
        report['errors'].append('Runtime packages are missing. Run Guitar Analyzer.bat to repair setup.')
    if any(not weight['exists'] for weight in weights):
        report['errors'].append('Model checkpoint missing. Use the local demo package or select DSP.')
    report['healthy'] = not report['errors']
    return report


def save_diagnostic_report(report, path):
    atomic_write_json(path, report)
    return Path(path)
