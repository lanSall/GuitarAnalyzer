"""Repeatable model comparisons on verified takes or a separate synthetic suite."""
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import uuid

import numpy as np
import soundfile as sf

from .annotations import load_labels
from .analyzer_options import ANALYZERS, CONTEXT_MODEL, MODEL, PLUCK_MODEL, ROOT
from .guitar import OPEN_MIDI, note_name
from .review_files import REVIEW_DIR
from .sources import synth_note
from experiments.evaluate_annotations import rates, replay, replay_audio

REPORT_DIR = ROOT/'models'/'benchmarks'
SCENARIOS = ('Normal', 'Soft', 'Fast string changes', 'Repeated notes', 'Ringing strings', 'Quiet')


class BenchmarkCancelled(RuntimeError):
    pass


def scan_recordings(directory=REVIEW_DIR, partition='development'):
    if partition not in ('development', 'holdout'):
        raise ValueError('Choose Development or Holdout')
    root = Path(directory)
    if not root.is_dir():
        raise ValueError('Choose an existing recording folder')
    found, skipped, invalid = [], [], []
    for sidecar in sorted(root.rglob('annotations.json')):
        try:
            raw = json.loads(sidecar.read_text(encoding='utf-8'))
            if not isinstance(raw, dict):
                raise ValueError('Invalid annotation object')
            if raw.get('partition', 'development') != partition or raw.get('status') == 'draft':
                skipped.append(str(sidecar))
                continue
            path = sidecar.with_name('audio.wav')
            labels = load_labels(path, require_verified=True)
            found.append(dict(path=str(path.resolve()), name=path.parent.name,
                              plucks=len(labels['events']), duration_s=labels['samples']/labels['sample_rate']))
        except (OSError, ValueError, RuntimeError) as exc:
            invalid.append(dict(path=str(sidecar), error=str(exc)))
    return dict(takes=found, skipped=skipped, invalid=invalid)


def _hash(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _pcm_hash(path, sr):
    digest = hashlib.sha256(int(sr).to_bytes(4,'little'))
    with sf.SoundFile(path) as stream:
        for block in stream.blocks(blocksize=65536, dtype='float32'):
            if not np.isfinite(block).all():
                raise ValueError(f'Invalid audio samples: {path}')
            digest.update(block.astype('<f4', copy=False).tobytes())
    return digest.hexdigest()


def _lineage(labels):
    offset, source = 0, labels['waveform_sha256']
    trim = labels.get('trim_source')
    while isinstance(trim, dict):
        offset += trim['start_sample']
        source = trim['waveform_sha256']
        trim = trim.get('parent_trim')
    return source, offset, offset+labels['samples']


def prepare_recordings(paths, partition='development', *, check=lambda: None):
    """Count decoded duplicates once; conflicting labels/overlapping crops need a choice."""
    takes, duplicates, seen = [], [], {}
    for item in paths:
        check()
        path = Path(item).resolve()
        annotation_path = path.with_name('annotations.json')
        annotation_hash = _hash(annotation_path)
        labels = load_labels(path, require_verified=True)
        if labels is None or labels.get('partition', 'development') != partition:
            raise ValueError(f'Select verified {partition} labels: {path.parent.name}')
        if _hash(annotation_path) != annotation_hash:
            raise ValueError(f'Labels changed while preparing {path.parent.name}; run it again')
        pcm = _pcm_hash(path, labels['sample_rate'])
        if pcm in seen:
            old = seen[pcm]
            if labels['events'] != old['labels']['events']:
                # Suggestion metadata can differ while checked ground truth agrees.
                truth = lambda data: [{k:e[k] for k in ('sample','string','fret','uncertain')} for e in data['events']]
                if truth(labels) != truth(old['labels']):
                    raise ValueError(f'Duplicate audio has conflicting labels: {old["name"]} / {path.parent.name}. '
                                     'Select one version or correct its labels.')
            duplicates.append(dict(path=str(path), kept=old['file']))
            continue
        lineage = _lineage(labels)
        for old in takes:
            root, lo, hi = old['lineage']
            if root == lineage[0] and max(lo,lineage[1]) < min(hi,lineage[2]):
                raise ValueError(f'Overlapping original/trimmed takes: {old["name"]} / {path.parent.name}. '
                                 'Uncheck one so the same playing is not counted twice.')
        take = dict(file=str(path), name=path.parent.name, labels=labels,
                    annotation_sha256=annotation_hash, pcm_sha256=pcm, lineage=lineage)
        seen[pcm] = take
        takes.append(take)
    if not takes:
        raise ValueError('No verified recordings selected. Check a take in Label actual plucks and Save labels first.')
    return takes, duplicates


def synthetic_cases(events=24, seed=1, sr=48000, *, check=lambda: None):
    """Fixed first-position scenes; same-string replucks stop the previous voice."""
    if type(events) is not int or not 6 <= events <= 200:
        raise ValueError('Choose 6–200 plucks per scenario')
    rng = np.random.default_rng(seed)
    order = rng.permutation(6).tolist()
    positions = [(s,(cycle+i)%6) for cycle in range(6) for i,s in enumerate(order)]
    cases = []
    for condition in SCENARIOS:
        check()
        gap = {'Fast string changes':.18, 'Repeated notes':.22, 'Ringing strings':.48}.get(condition,.7)
        count = 0 if condition == 'Quiet' else events
        length = round((1+max(0,count-1)*gap+1.5)*sr) if count else 6*sr
        audio = rng.normal(0,1e-5,length).astype(np.float32)
        entries = []
        for i in range(count):
            check()
            string, fret = positions[(i//4 if condition == 'Repeated notes' else i) % len(positions)]
            sample = round((1+i*gap)*sr)
            entries.append(dict(sample=sample, string=6-string, fret=fret, uncertain=False))
        for i, entry in enumerate(entries):
            check()
            string = 6-entry['string']
            note = synth_note(OPEN_MIDI[string]+entry['fret'], string, sr, rng, velocity=.8)
            end = min(length,entry['sample']+len(note))
            ringing = condition in ('Ringing strings','Fast string changes')
            later = next((e['sample'] for e in entries[i+1:]
                          if not ringing or e['string']==entry['string']), end)
            end = min(end,later)
            voice = note[:end-entry['sample']].copy()
            fade = min(len(voice),round(.005*sr))
            voice[-fade:] *= np.linspace(1,0,fade,dtype=np.float32)
            audio[entry['sample']:end] += voice*(.08 if condition=='Soft' else 1.)
        labels = dict(sample_rate=sr, samples=length, events=entries)
        digest = hashlib.sha256(audio.astype('<f4',copy=False).tobytes()).hexdigest()
        cases.append(dict(name=condition, audio=audio, labels=labels, pcm_sha256=digest, file=None))
    return cases


def _position(value):
    pitch=note_name(OPEN_MIDI[6-value['string']]+value['fret'])
    return f"s{value['string']} f{value['fret']} ({pitch})"


def summarize(takes):
    counts = {key:sum(t['counts'][key] for t in takes) for key in takes[0]['counts']}
    duration = sum(t['duration_s'] for t in takes)
    processing = sum(t['processing_s'] for t in takes)
    groups, errors, timing, delays = {}, [], [], []
    for take in takes:
        if take['audio_decision_delay_ms_mean'] is not None:
            delays.append((take['audio_decision_delay_ms_mean'],take['audio_decision_delay_count']))
        for record in take['records']:
            target, got = record['expected'], record['predicted']
            result = ('Missed pluck' if got is None else 'Wrong pitch' if not record['pitch_ok'] else
                      'Wrong string/fret' if not record['exact'] else 'Correct')
            key = (target['string'], target['fret'])
            group = groups.setdefault(key, dict(string=key[0],fret=key[1],
                note=note_name(OPEN_MIDI[6-key[0]]+key[1]), expected=0,correct=0,missed=0,wrong_pitch=0,wrong_position=0))
            group['expected'] += 1
            group['correct'] += record['exact']
            group['missed'] += got is None
            group['wrong_pitch'] += got is not None and not record['pitch_ok']
            group['wrong_position'] += record['pitch_ok'] and not record['exact']
            if got is not None:
                timing.append(abs(record['timing_error_ms']))
            if not record['exact']:
                errors.append(dict(take=take['name'],file=take['file'],time_s=record['expected_time_s'],
                    expected=_position(target),predicted=', '.join(_position(p) for p in got['positions']) if got else '—',
                    result=result))
        for extra in take['extra_predictions']:
            errors.append(dict(take=take['name'],file=take['file'],time_s=extra['time_s'],expected='—',
                predicted=', '.join(_position(p) for p in extra['positions']),result='Extra detection'))
    return dict(counts=counts,rates=rates(counts,duration),takes=takes,
        positions=[groups[k] for k in sorted(groups)],errors=errors,duration_s=duration,
        processing_s=processing, speed=duration/processing if processing else None,
        mean_absolute_timing_error_ms=float(np.mean(timing)) if timing else None,
        audio_decision_delay_ms=(sum(v*n for v,n in delays)/sum(n for _,n in delays)
                                if sum(n for _,n in delays) else None))


def run_benchmark(profiles, *, paths=None, partition='development', synthetic=False,
                  events=24, seed=1, tolerance_ms=50, progress=lambda percent,text: None,
                  cancelled=lambda: False):
    profiles = list(dict.fromkeys(profiles))
    if not profiles or any(p not in ANALYZERS for p in profiles):
        raise ValueError('Select at least one available model')
    if partition not in ('development','holdout') or not 0 < tolerance_ms <= 250:
        raise ValueError('Choose a valid partition and a timing tolerance from 1–250 ms')
    def check():
        if cancelled():
            raise BenchmarkCancelled('Benchmark cancelled; no report was saved')
    check()
    progress(0,'Preparing identical inputs for all selected models…')
    initial_weights = {str(p.resolve()):_hash(p) for p in (MODEL,PLUCK_MODEL,CONTEXT_MODEL) if p.exists()}
    duplicates = []
    if synthetic:
        cases = synthetic_cases(events,seed,check=check)
    else:
        cases, duplicates = prepare_recordings(paths or [],partition,check=check)
    total = sum(c['labels']['samples'] for c in cases)*len(profiles)
    done, last_percent, results = 0, -1, {}
    for profile in profiles:
        measured = []
        for case in cases:
            check()
            title = f'{profile} · {case["name"]}'
            def tick(sample, length):
                nonlocal last_percent
                check()
                percent = min(99,int(100*(done+sample)/total))
                if percent != last_percent:
                    progress(percent,title)
                    last_percent=percent
            tick(0,case['labels']['samples'])
            if synthetic:
                result = replay_audio(case['audio'],case['labels']['sample_rate'],case['labels'],profile,
                                      tolerance_ms/1000,on_tick=tick)
            else:
                path = Path(case['file'])
                if _hash(path) != case['labels']['waveform_sha256']:
                    raise ValueError(f'Recording changed during the benchmark: {case["name"]}')
                result = replay(path,case['labels'],profile,tolerance_ms/1000,on_tick=tick)
            result.update(name=case['name'],file=case['file'],pcm_sha256=case['pcm_sha256'])
            measured.append(result)
            done += case['labels']['samples']
        results[profile] = summarize(measured)
    check()
    for case in cases if not synthetic else []:
        if (_hash(case['file']) != case['labels']['waveform_sha256'] or
                _hash(Path(case['file']).with_name('annotations.json')) != case['annotation_sha256']):
            raise ValueError(f'Audio or labels changed during the benchmark: {case["name"]}. Run it again.')
    for result in results.values():
        for take in result['takes']:
            for model in take['analyzer']['model_files']:
                if (_hash(model['path']) != model['sha256'] or
                        initial_weights.get(str(Path(model['path']).resolve()),model['sha256']) != model['sha256']):
                    raise ValueError('Model weights changed during the benchmark; run it again')
    code = {str(p.relative_to(ROOT)):_hash(p) for folder in ('guitar_hmi','experiments')
            for p in sorted((ROOT/folder).rglob('*.py'))}
    report = dict(format='guitar-accuracy-benchmark-v1',created_at=datetime.now().astimezone().isoformat(),
        source='synthetic' if synthetic else 'verified_recordings',partition=None if synthetic else partition,
        tolerance_ms=tolerance_ms,mode='picking',seed=seed if synthetic else None,
        events_per_scenario=events if synthetic else None,skipped_duplicates=duplicates,
        input_manifest=[{k:v for k,v in c.items() if k not in ('audio','labels')} | dict(
            samples=c['labels']['samples'],sample_rate=c['labels']['sample_rate'],
            waveform_sha256=c['labels'].get('waveform_sha256')) for c in cases],
        profiles=results,code_files=code,
        limitations=('Synthetic stress test; additive guitar audio differs from real playing. ' if synthetic else
                     'Verified recording measurement; a Holdout label alone does not prove independence from training/tuning. ')+
            'Only verified labels are ground truth; model-assisted labels can retain suggestion bias. '
            'Single-note Picking only. Matching uses time alone; close attacks can be ambiguous. '
            'Extras are separate from correct/expected accuracy. Final tab entries are scored after revisions. '
            'Delay is audio decision time, excluding microphone/speaker/UI buffering. Speed excludes model loading. '
            'No training, model promotion, or recording/label edits occur.')
    progress(100,'Benchmark complete')
    return report


def save_report(report, path=None):
    path = Path(path) if path else REPORT_DIR/(
        datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8]+'.json')
    payload = json.dumps(report,indent=2,ensure_ascii=False)+'\n'
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as stream:
        try:
            stream.write(payload)
        except Exception:
            stream.close()
            path.unlink(missing_ok=True)
            raise
    return path


def export_errors(report, path):
    with Path(path).open('x',newline='',encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream,fieldnames=['model','take','time_s','expected','predicted','result','file'])
        writer.writeheader()
        for profile,result in report['profiles'].items():
            for error in result['errors']:
                writer.writerow(dict(model=profile,**error))
