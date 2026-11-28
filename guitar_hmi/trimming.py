"""Save a cropped review and rebased labels as one complete new recording."""
import copy
import json
from pathlib import Path
import tempfile

import soundfile as sf

from .annotations import FORMAT, audio_identity, save_labels, saved_trim_source, validate_labels
from .review_files import REVIEW_DIR, save_snapshot


def save_trimmed_review(audio_path, start, end, events, *, expected_hash,
                        partition='development', no_notes=False, suggestion_runs=None,
                        directory=REVIEW_DIR):
    source=Path(audio_path).resolve(strict=True)
    identity=audio_identity(source)
    if identity['waveform_sha256'] != expected_hash:
        raise ValueError('The source WAV changed; reopen it before trimming')
    if type(start) is not int or type(end) is not int or not 0 <= start < end <= identity['samples']:
        raise ValueError('Choose a nonempty trim range inside the recording')
    if start==0 and end==identity['samples']:
        raise ValueError('The trim range already includes the whole recording')
    validate_labels(dict(format=FORMAT,**identity,status='draft',events=events),identity)
    previous={}
    sidecar=source.with_name('review.json')
    if sidecar.exists():
        data=json.loads(sidecar.read_text(encoding='utf-8'))
        if isinstance(data,dict) and data.get('waveform_sha256')==expected_hash:
            previous=data
    parent_trim=saved_trim_source(source, identity) or {}
    provenance=dict(path=str(source),waveform_sha256=expected_hash,sample_rate=identity['sample_rate'],
                    source_samples=identity['samples'],start_sample=start,end_sample=end,
                    development_used=(source.with_name('analysis.json').exists() or
                                      bool(parent_trim.get('development_used'))))
    if parent_trim:
        provenance['parent_trim']=copy.deepcopy(parent_trim)
    if partition=='holdout' and provenance['development_used']:
        raise ValueError('This take already informed development; its trim cannot be a holdout')
    kept=[]
    for event in events:
        if start <= event['sample'] < end:
            label=copy.deepcopy(event)
            label['sample']-=start
            kept.append(label)
    with sf.SoundFile(source) as stream:
        stream.seek(start)
        audio=stream.read(end-start,dtype='float32')
    if audio_identity(source)!=identity:
        raise ValueError('The source WAV changed while trimming; please reopen it')
    metadata=copy.deepcopy(previous)
    metadata.update(trim_source=provenance,last_playback=None,
        segments=[dict(kind='trim',source_path=str(source),source_start_sample=start,
                       source_end_sample=end,start_sample=0,end_sample=end-start)])
    root=Path(directory).resolve()
    root.mkdir(parents=True,exist_ok=True)
    # Publish the folder only after both audio and annotations are complete.
    with tempfile.TemporaryDirectory(dir=root,prefix='.trim-') as staging:
        staged=save_snapshot(audio,identity['sample_rate'],metadata,staging,
                             name=(previous.get('name') or 'Recording')+' (trimmed)')
        save_labels(staged,kept,verified=False,no_notes=bool(no_notes and not kept),
                    partition=partition,suggestion_runs=copy.deepcopy(suggestion_runs or []),
                    trim_source=provenance)
        destination=root/staged.parent.name
        if not staged.resolve().is_relative_to(root) or destination.resolve().parent!=root:
            raise ValueError('Trim destination must stay inside the review recording directory')
        if destination.exists():
            raise FileExistsError('A recording already exists at the trim destination')
        staged.parent.rename(destination)
    return destination/'audio.wav'
