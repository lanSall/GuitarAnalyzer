"""Recoverable Windows setup, using only the Python standard library."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
LOCK = 'requirements-cpu.lock.txt'
IMPORTS = ['numpy', 'sounddevice', 'soundfile', 'PySide6.QtWidgets', 'pyqtgraph',
           'torch', 'soxr', 'verovio', 'pymupdf']


def supported_python(version=None):
    version = tuple(version or sys.version_info[:3])
    return version[:2] in ((3, 12), (3, 13), (3, 14)) and version != (3, 14, 1)


def pins(root):
    return dict(re.findall(r'^([\w.-]+)==([^\s\\]+)',
                          (root / LOCK).read_text(encoding='utf-8'), re.MULTILINE))


def fingerprint(root):
    digest = hashlib.sha256()
    for name in (LOCK, 'requirements.txt'):
        digest.update((root / name).read_bytes())
    return digest.hexdigest()


def probe(python, root, runner=subprocess.run):
    code = '''import importlib.metadata as m,json,sys
def version(name):
    try: return m.version(name)
    except m.PackageNotFoundError: return None
print(json.dumps({"python":list(sys.version_info[:3]), "bits":64 if sys.maxsize>2**32 else 32,
                  "versions":{n:version(n) for n in json.loads(sys.argv[1])}}))'''
    result = runner([str(python), '-c', code, json.dumps(list(pins(root)))],
                    capture_output=True, text=True)
    if result.returncode:
        return None
    try:
        state = json.loads(result.stdout)
        return state
    except (ValueError, KeyError, TypeError):
        return None


def run_command(command, **kwargs):
    if kwargs.get('capture_output'):
        return subprocess.run(command, **kwargs)
    check = kwargs.pop('check', False)
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, encoding='utf-8', errors='replace', **kwargs)
    with process.stdout:
        for line in process.stdout:
            print(line, end='', flush=True)
    code = process.wait()
    if check and code:
        raise subprocess.CalledProcessError(code, command)
    return subprocess.CompletedProcess(command, code)


def prepare(root=ROOT, runner=run_command):
    """Retry missing/failed setup; write readiness only after imports succeed."""
    root = Path(root)
    python = root / '.venv/Scripts/python.exe'
    stamp = root / '.venv/guitar-runtime-ready.json'
    if not python.exists() or not python.with_name('pythonw.exe').exists():
        if not supported_python() or sys.maxsize <= 2**32:
            raise RuntimeError('Install 64-bit CPython 3.12, 3.13 or 3.14 (except 3.14.1), then retry.')
        runner([sys.executable, '-m', 'venv', str(root / '.venv')], check=True)
    state = probe(python, root, runner)
    if state is not None and (not supported_python(state['python']) or state.get('bits', 64) != 64):
        raise RuntimeError('This .venv uses an unsupported Python. Rename it, then retry with '
                           '64-bit CPython 3.12, 3.13 or 3.14 (except 3.14.1).')
    expected = pins(root)
    matching = state is not None and state['versions'] == expected
    if not matching:
        stamp.unlink(missing_ok=True)
        # An interrupted venv creation can leave the interpreter but no pip.
        runner([str(python), '-m', 'ensurepip', '--upgrade'], check=True, cwd=str(root))
        runner([str(python), '-m', 'pip', 'install', '--disable-pip-version-check',
                '-r', str(root / LOCK)], check=True, cwd=str(root))
        state = probe(python, root, runner)
        if state is None or state['versions'] != expected:
            raise RuntimeError('Runtime verification failed. Retry setup; see the setup log.')
    ready = dict(fingerprint=fingerprint(root), **state)
    try:
        previous = json.loads(stamp.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        previous = None
    if previous != ready:
        # Verify native imports too. Matching metadata alone cannot prove DLLs load.
        code = ';'.join(f'import {name}' for name in IMPORTS)
        code += ';assert torch.version.cuda is None, "A CPU PyTorch build is required"'
        runner([str(python), '-c', code], check=True, cwd=str(root))
        from guitar_hmi.file_io import atomic_write_json
        atomic_write_json(stamp, ready)
    print('CPU runtime ready.', flush=True)
    return python


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true', help='verify setup without launching')
    parser.add_argument('--entry', choices=['launcher.py', 'run_review.py'], default='launcher.py')
    parser.add_argument('entry_args', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    from guitar_hmi.diagnostics import initialize_logging
    initialize_logging('setup', capture_output=True)
    try:
        python = prepare()
        if not args.prepare:
            entry_args = args.entry_args
            if entry_args[:1] == ['--']:
                entry_args = entry_args[1:]
            subprocess.Popen([str(python.with_name('pythonw.exe')), str(ROOT / args.entry), *entry_args],
                             cwd=ROOT, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    except Exception as exc:
        import logging
        logging.exception('Setup failed; a later launch will retry.')
        print(f'Setup failed: {exc}. See logs/setup-*.log.', flush=True)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
