"""Build/verify a private, deterministic demo ZIP without bundling a virtualenv."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

from guitar_hmi.file_io import file_hash, json_bytes

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = {'guitar_hmi', 'Training', 'experiments', 'docs', 'tests', 'tools', '.github'}
EXTENSIONS = {'.py', '.md', '.txt', '.yml', '.yaml'}
WEIGHTS = ('models/string_model.pt', 'models/experiments/context_notes.pt',
           'models/experiments/pluck_cnn_v1.pt')
DEMO_AUDIO = 'review_recordings/demo/audio.wav'
DEMO_LABELS = 'review_recordings/demo/annotations.json'
DEMO_BAT = ('@echo off\ncall "%~dp0Guitar Analyzer.bat" --entry run_review.py -- '
            '--file "%~dp0review_recordings\\demo\\audio.wav" --analyzer cnn_plucks_v6 --mode picking\n')
DEMO_README = '''# Guitar Analyzer v6 local demo

Extract the whole ZIP into a writable folder. Install standard 64-bit CPython
3.12, 3.13 or 3.14 (except 3.14.1), then double-click **Run demo.bat**.
First setup downloads the hash-locked CPU runtime and needs internet access.
Later launches reuse the verified environment. No microphone is needed to open
the example; choose Replay through model in Review / record audio.

The package includes all three v6 checkpoints and one already-used Development
recording with checked labels. This is a repeatable demonstration, not an
independent accuracy test. Model weights and this recording remain local.

Verify every packaged file before setup with:

    python -m tools.build_demo --verify path-to-this.zip

Use Guitar Analyzer.bat for the normal launcher, or its Diagnostics button for
a local setup/device report. Failure logs are saved in logs/. Setup retries on
the next launch after an interrupted installation. See docs/reliability.md.
'''


def source_files(root):
    root = Path(root).resolve()
    candidates = list(root.iterdir())
    for folder in sorted(FOLDERS):
        if (root/folder).is_dir():
            candidates.extend((root/folder).rglob('*'))
    for path in sorted(candidates):
        relative = path.relative_to(root)
        parts = relative.parts
        if not path.is_file() or any(p in ('.venv', '__pycache__', '.git', '.label_drafts') for p in parts):
            continue
        accepted = ((len(parts)==1 and (path.suffix in ('.py','.bat') or path.name in
                     ('README.md','AGENTS.md','.gitignore') or path.name.startswith('requirements')))
                    or (parts[0] in FOLDERS and path.suffix in EXTENSIONS)
                    or relative.as_posix()=='experiments/archive/failed_models_20261128.zip')
        if accepted:
            if not path.resolve().is_relative_to(root):
                raise ValueError(f'Source link escapes the project: {relative}')
            yield relative.as_posix(),path


def git_state(root):
    try:
        head = subprocess.run(['git','rev-parse','HEAD'],cwd=root,capture_output=True,text=True,check=True)
        status = subprocess.run(['git','status','--porcelain'],cwd=root,capture_output=True,text=True,check=True)
        return dict(base_commit=head.stdout.strip(), local_changes=bool(status.stdout.strip()))
    except (OSError,subprocess.CalledProcessError):
        return dict(base_commit=None,local_changes=None)


def build(root, recording, output):
    from guitar_hmi.annotations import load_labels
    root, recording, output = Path(root).resolve(),Path(recording).resolve(),Path(output).resolve()
    if output.exists():
        raise ValueError('Choose a new ZIP filename; existing packages are preserved.')
    labels = load_labels(recording,require_verified=True)
    if labels is None or labels.get('partition','development')!='development':
        raise ValueError('The demonstration must be an already checked Development recording.')
    paths = dict(source_files(root))
    paths.update({name:root/name for name in WEIGHTS})
    paths.update({DEMO_AUDIO:recording, DEMO_LABELS:recording.with_name('annotations.json')})
    data = {name:path.read_bytes() for name,path in paths.items()}
    # Verify that the copied waveform and labels still describe the checked snapshot.
    if hashlib.sha256(data[DEMO_AUDIO]).hexdigest()!=labels['waveform_sha256']:
        raise ValueError('Recording changed during packaging; retry.')
    if json.loads(data[DEMO_LABELS])!=labels:
        raise ValueError('Labels changed during packaging; retry.')
    data.update({'Run demo.bat':DEMO_BAT.encode(), 'DEMO.md':DEMO_README.encode()})
    # A local review sidecar lets Label actual plucks open the bundled checked
    # labels directly, without creating another copy of the demo recording.
    data['review_recordings/demo/review.json'] = json_bytes(dict(
        format='guitar-review-v1', name='Checked Development demo', audio_file='audio.wav',
        sample_rate=labels['sample_rate'], samples=labels['samples'], channels=1,
        waveform_sha256=labels['waveform_sha256'],
        test_notes='Already used Development example; not an independent accuracy test.',
        segments=[dict(kind='development_demo',start_sample=0,end_sample=labels['samples'])],
        purpose='local_demonstration_not_independent_evaluation'))
    manifest = dict(format='guitar-demo-package-v1', analyzer='cnn_plucks_v6',
        source=git_state(root), example_partition='development',
        example_is_independent_test=False,
        files={name:dict(bytes=len(value),sha256=hashlib.sha256(value).hexdigest())
               for name,value in sorted(data.items())})
    data['DEMO-MANIFEST.json'] = json_bytes(manifest)
    output.parent.mkdir(parents=True,exist_ok=True)
    created = False
    try:
        with zipfile.ZipFile(output,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
            created = True
            for name,value in sorted(data.items()):
                info = zipfile.ZipInfo(name,date_time=(2026,11,28,0,0,0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                archive.writestr(info,value,compresslevel=9)
        verify(output)
    except Exception:
        if created:
            output.unlink(missing_ok=True)
        raise
    return dict(path=str(output), bytes=output.stat().st_size, sha256=file_hash(output),
                files=len(data), source=manifest['source'])


def verify(path):
    with zipfile.ZipFile(path) as archive:
        manifest = json.loads(archive.read('DEMO-MANIFEST.json'))
        if manifest.get('format')!='guitar-demo-package-v1':
            raise ValueError('Unrecognized demo manifest')
        if sorted(archive.namelist())!=sorted([*manifest['files'],'DEMO-MANIFEST.json']):
            raise ValueError('The ZIP contains missing, duplicate or unexpected files')
        for name,expected in manifest['files'].items():
            if name.startswith('/') or '..' in Path(name).parts or '\\' in name or ':' in name:
                raise ValueError(f'Unsafe package member: {name}')
            data = archive.read(name)
            if len(data)!=expected['bytes'] or hashlib.sha256(data).hexdigest()!=expected['sha256']:
                raise ValueError(f'Package integrity check failed: {name}')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recording',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--verify',type=Path)
    args = parser.parse_args()
    if args.verify:
        manifest = verify(args.verify)
        print(f"Verified {len(manifest['files'])} files.")
    elif args.recording and args.output:
        print(json.dumps(build(ROOT,args.recording,args.output),indent=2))
    else:
        parser.error('Use --recording and --output, or --verify.')


if __name__=='__main__':
    main()
