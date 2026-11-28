"""Headless live-stream soak; repeats development audio, not an accuracy test."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import psutil
import soundfile as sf

from guitar_hmi.analyzer_options import make_analyzer
from guitar_hmi.file_io import atomic_write_json, file_hash
from guitar_hmi.live_diagnostics import prune_detector_history
from guitar_hmi.sources import RingBuffer


def soak(path, minutes=30, limit=4096, progress=print):
    audio, sr = sf.read(path, dtype='float32')
    if audio.ndim != 1 or len(audio) == 0 or sr != 48000 or minutes <= 0:
        raise ValueError('Use a nonempty mono 48 kHz recording and positive duration.')
    original_hash = file_hash(path)
    analyzer = make_analyzer('cnn_plucks_v6', sr, chords='dsp')
    analyzer.mode = 'picking'
    analyzer.diagnostic_history_limit = limit
    ring = RingBuffer(sr)
    goal, hop = round(minutes*60*sr), round(.016*sr)
    process = psutil.Process()
    started, last_progress = time.perf_counter(), time.perf_counter()
    durations, maximum, slow, ticks = 0.,0.,0,0
    maxima, snapshots = dict(emitted=0, raw_candidates=0), []
    for offset in range(0, goal, hop):
        indices = np.arange(offset, min(offset+hop,goal)) % len(audio)
        ring.write(audio[indices])
        before = time.perf_counter()
        frame = analyzer.process(ring)
        elapsed = time.perf_counter()-before
        prune_detector_history(analyzer, frame.time)
        durations += elapsed
        maximum = max(maximum,elapsed)
        slow += elapsed > .016
        ticks += 1
        for name in maxima:
            maxima[name] = max(maxima[name],len(getattr(analyzer.onsets,name,[])))
        if time.perf_counter()-last_progress >= 15 or offset+hop>=goal:
            snapshot = dict(audio_s=ring.total/sr, rss_bytes=process.memory_info().rss,
                            tab_notes=len(analyzer.tab.notes),
                            histories={name:len(getattr(analyzer.onsets,name,[])) for name in maxima})
            snapshots.append(snapshot)
            progress(f"{ring.total/sr/60:.1f}/{minutes:g} audio minutes; {snapshot['tab_notes']} tab notes; "
                     f"histories {snapshot['histories']}")
            last_progress = time.perf_counter()
    return dict(format='guitar-live-soak-v1', purpose='repeated_development_audio_not_accuracy',
        waveform_sha256=original_hash, input_unchanged=file_hash(path)==original_hash,
        audio_s=ring.total/sr, wall_s=time.perf_counter()-started, limit=limit,
        ticks=ticks, process_mean_ms=durations/ticks*1000, process_max_ms=maximum*1000,
        process_ticks_over_16_ms=slow, detector_overruns=analyzer.onsets.overruns,
        history_maxima=maxima, diagnostic_dropped=getattr(analyzer.onsets,'diagnostic_dropped',{}),
        full_tab_notes=len(analyzer.tab.notes), snapshots=snapshots)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('file',type=Path)
    parser.add_argument('--minutes',type=float,default=30)
    parser.add_argument('--limit',type=int,default=4096)
    parser.add_argument('--report',type=Path,required=True)
    args = parser.parse_args()
    if args.report.exists() or args.limit<1:
        parser.error('Choose a new report path and a positive history limit.')
    result = soak(args.file,args.minutes,args.limit,lambda s:print(s,flush=True))
    atomic_write_json(args.report,result)
    print(json.dumps({k:v for k,v in result.items() if k!='snapshots'},indent=2))


if __name__=='__main__':
    main()
