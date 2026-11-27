"""True-pitch diagnostic; no new attack/pitch accuracy is claimed here."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import soundfile as sf
import torch

from . import ROOT
from .model import TimbrePredictor, baseline_strings
from experiments.attack_pitch.screen import source_files
from experiments.compare_pitch import aligned_window
from guitar_hmi.annotations import load_labels
from data import OPEN_MIDI


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True)
    args = parser.parse_args()
    if args.report.exists():
        parser.error('Choose an unused report')
    torch.set_num_threads(1)
    predictor = TimbrePredictor()
    counts,records = {},[]
    for wave in source_files():
        audio,sr = sf.read(wave,dtype='float32')
        for event in load_labels(wave,require_verified=True)['events']:
            time = event['sample']/sr
            midi = OPEN_MIDI[event['string']]+event['fret']
            clip = aligned_window(audio,time,sr)
            x = torch.from_numpy(clip).reshape(1,-1)
            _,views = predictor.encoder.encode(x,torch.tensor([midi]))
            baseline = int(baseline_strings(views)[0])+1
            head = predictor.predict(clip,midi)
            string = head['string'] if head else baseline
            use = head and head['score'] >= predictor.policy['minimum_score'] and head['raw_score'] < predictor.policy['raw_limit']
            chosen = string if use else baseline
            for name,value in [('baseline',baseline),('head',string),('policy',chosen)]:
                counts.setdefault(name,Counter()).update(expected=1,correct=int(value==event['string']))
            records.append(dict(take=wave.parent.name,time_s=time,midi=midi,truth=event['string'],baseline=baseline,head=head,chosen=chosen))
    output = dict(method=__doc__,totals=counts,records=records,policy=predictor.policy,
        inputs=[dict(file=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                     annotation_sha256=hashlib.sha256(p.with_name('annotations.json').read_bytes()).hexdigest()) for p in source_files()])
    with args.report.open('x') as f:
        f.write(json.dumps(output,indent=2)+'\n')
    print(json.dumps(counts),flush=True)


if __name__ == '__main__':
    main()
