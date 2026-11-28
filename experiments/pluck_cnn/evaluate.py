"""Compare continuous-pluck prototype with frozen timing labels and legacy regressions."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import soundfile as sf
import torch

from . import ROOT, DEFAULT_MODEL
from .detector import make_analyzer
from .model import PluckPredictor, SR
from experiments.evaluate_annotations import score_labels, rates
from experiments.evaluate_fresh import select_takes, score_take, summarize
from experiments.evaluate_cnn_live import evaluate
from guitar_hmi.annotations import load_labels, match_times
from guitar_hmi.sources import RingBuffer
from Training.eval_exercises import recorded_takes


def timed_case(audio_path, labels, path, threshold=None):
    audio,sr=sf.read(audio_path,dtype="float32")
    analyzer=make_analyzer(sr,path,threshold)
    ring=RingBuffer(sr)
    padded=np.r_[audio,np.zeros(round(.6*sr),np.float32)]
    start=time.perf_counter();delays=[]
    for i in range(0,len(padded),768):
        ring.write(padded[i:i+768])
        frame=analyzer.process(ring)
        delays.extend((e.detected_at-e.time)*1000 for e in frame.events if e.frets)
    predictions=[dict(time_s=n.time,positions=[dict(string=6-i,fret=f) for i,f in sorted(n.frets.items())]) for n in analyzer.tab.notes]
    scores=score_labels(labels,predictions,.05)
    onsets=analyzer.onsets.emitted
    pairs,extras=match_times([e['sample']/sr for e in labels['events']],[e['time'] for e in onsets],.05)
    matched=sum(j is not None for _,j in pairs)
    return dict(scores,file=str(audio_path),waveform_sha256=labels['waveform_sha256'],
        annotation_sha256=hashlib.sha256((audio_path.parent/'annotations.json').read_bytes()).hexdigest(),
        rates=rates(scores['counts'],len(audio)/sr),detector_counts=dict(analyzer.counts),
        diagnostics=list(analyzer.diagnostics),onset_events=onsets,
        detector_timing=dict(expected=len(pairs),matched=matched,missed=len(pairs)-matched,extras=len(extras)),
        processing_ratio=(time.perf_counter()-start)/(len(audio)/sr),
        audio_decision_delay_ms_mean=float(np.mean(delays)) if delays else None,
        audio_decision_delay_ms_max=max(delays,default=None))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model',type=Path,default=DEFAULT_MODEL)
    ap.add_argument('--report',type=Path,default=ROOT/'models/experiments/pluck_cnn_v1_results.json')
    ap.add_argument('--labels',type=Path,default=ROOT/'review_recordings')
    ap.add_argument('--skip-legacy',action='store_true')
    ap.add_argument('--threshold',type=float,help='explicit experimental confidence threshold (default: model selection)')
    args=ap.parse_args()
    if args.report.exists():ap.error('Choose a new report path; existing results are preserved')
    torch.set_num_threads(4)
    bundle=torch.load(args.model,map_location='cpu',weights_only=True)
    source_hashes={r['sha256'] for key in ['training_manifest','validation_manifest'] for r in bundle[key]}
    report=dict(model=str(args.model),model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
        classifier_files=[dict(file=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in
            [ROOT/'models/string_model.pt',ROOT/'models/experiments/context_notes.pt']],
        training_config=bundle['training_config'],threshold=bundle['threshold'] if args.threshold is None else args.threshold,
        threshold_source='synthetic validation' if args.threshold is None else 'explicit development experiment',timed=[],legacy=None,fresh=None,
        limitations='Synthetic held-session validation selected weights/threshold. Review recordings were not optimizer inputs. '
            'The labeled recordings are development data. Legacy/fresh chart alignment lacks manual attack timing. '
            'Audio latency excludes hardware/UI; CPU ratio excludes model loading. Existing models/presets are unchanged.')
    for label_path in sorted(args.labels.rglob('annotations.json')):
        raw=json.loads(label_path.read_text())
        if raw.get('status')!='verified' or raw.get('partition','development')!='development':continue
        wave=label_path.parent/'audio.wav';labels=load_labels(wave,require_verified=True)
        if labels['waveform_sha256'] in source_hashes:raise ValueError('Labeled evaluation was used as a source clip')
        result=timed_case(wave,labels,args.model,args.threshold);report['timed'].append(result)
        print('TIMED',wave.parent.name,result['counts'],'detector',result['detector_timing'],flush=True)
    if not args.skip_legacy:
        takes=select_takes(ROOT/'dataset')
        for path,_ in takes:
            if hashlib.sha256(path.with_suffix('.wav').read_bytes()).hexdigest() in source_hashes:
                raise ValueError('Fresh evaluation was used as a source clip')
        scores=[]
        for path,meta in takes:
            result=score_take(path,meta,make_analyzer(SR,args.model,args.threshold));scores.append(result)
            print('FRESH',meta['exercise'],meta['condition'],result['exact'],result['extras'],flush=True)
        report['fresh']=dict(summary=summarize(scores),takes=scores)
        old=recorded_takes(ROOT/'dataset/exercises',[3])
        report['legacy']=evaluate(old,lambda sr:make_analyzer(sr,args.model,args.threshold))
        print('FRESH TOTAL',report['fresh']['summary']['all'],flush=True)
        print('LEGACY',{k:v for k,v in report['legacy'].items() if k!='records'},flush=True)
    args.report.parent.mkdir(parents=True,exist_ok=True)
    with args.report.open('x',encoding='utf-8') as output:output.write(json.dumps(report,indent=2)+'\n')
    print('Saved',args.report,flush=True)


if __name__=='__main__':
    main()
