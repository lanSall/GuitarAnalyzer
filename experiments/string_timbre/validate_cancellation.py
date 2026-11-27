"""Balanced synthetic held-source test including fretted alternatives to open notes."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import torch

from . import ROOT
from .data import StringMixer
from .model import FeatureEncoder,baseline_strings
from .cancellation import cancel_ringing
from experiments.context_notes.data import split_sources
from data import training_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True)
    parser.add_argument('--count',type=int,default=512)
    args = parser.parse_args()
    if args.report.exists():
        parser.error('Choose a new report name')
    torch.set_num_threads(1)
    encoder = FeatureEncoder()
    _,held = split_sources(ROOT/'dataset','20261117_123244')
    mixer = StringMixer(held,encoder.predictor.board,pre_s=.2)
    rng = torch.Generator().manual_seed(20000)
    records,totals = [],{}
    for start in range(0,args.count,32):
        audio,midi,targets = mixer.batch(min(32,args.count-start),rng)
        _,views = encoder.encode(audio[:,4800:],midi)
        base = baseline_strings(views)
        for i,(clip,m,target) in enumerate(zip(audio,midi,targets)):
            raw_score = float(views[i,0].max())
            raw_string = int(views[i,0].argmax())+1
            clean_score,clean_string = raw_score,int(base[i])+1
            alternate_string = clean_string
            evidence = {}
            if raw_score < .95:
                cleaned,evidence = cancel_ringing(clip.numpy(),strength=1.)
                scores = encoder.predictor.string_probs(cleaned[4800:],int(m))
                clean_string = max(scores,key=scores.get)
                clean_score = scores[clean_string]
                # Same waveform estimate; compare a partial rather than full
                # subtraction without fitting a second background model.
                partial = clip.numpy()*.2 + cleaned*.8
                alternate = encoder.predictor.string_probs(partial[4800:],int(m))
                alternate_string = max(alternate,key=alternate.get)
            target = int(target)+1
            baseline = int(base[i])+1
            for minimum in (.55,.6,.75,.85):
                use = raw_score < .95 and clean_score >= minimum
                chosen = clean_string if use else baseline
                totals.setdefault(str(minimum),Counter()).update(expected=1,baseline=int(baseline==target),
                    correct=int(chosen==target),fixed=int(chosen==target and baseline!=target),
                    broken=int(chosen!=target and baseline==target))
            stable = raw_score < .95 and clean_score >= .55 and (clean_score >= .75 or clean_string==alternate_string)
            chosen = clean_string if stable else baseline
            totals.setdefault('stable',Counter()).update(expected=1,baseline=int(baseline==target),
                correct=int(chosen==target),fixed=int(chosen==target and baseline!=target),
                broken=int(chosen!=target and baseline==target))
            protected = (raw_score < .95 and raw_string == baseline and clean_score >= .55 and
                         evidence.get('explained_pre_energy',0) >= .95)
            chosen = clean_string if protected else baseline
            totals.setdefault('protected',Counter()).update(expected=1,baseline=int(baseline==target),
                correct=int(chosen==target),fixed=int(chosen==target and baseline!=target),
                broken=int(chosen!=target and baseline==target))
            records.append(dict(midi=int(m),target=target,baseline=baseline,raw_score=raw_score,
                raw_string=raw_string,cleaned=clean_string,cleaned_score=clean_score,partial_string=alternate_string,evidence=evidence))
        print(start+len(audio),'/',args.count,flush=True)
    output = dict(method=__doc__,seed=20000,totals=totals,records=records,
        sources=training_manifest(held),encoder_sha256=hashlib.sha256((ROOT/'models/string_model.pt').read_bytes()).hexdigest(),
        limitations='Source audio is held out from the new string-head optimizer; legacy encoder training provenance is incomplete. '
        'Synthetic mixtures are not independent real playing. All 12 ambiguous positions sampled evenly in expectation.')
    with args.report.open('x') as f:
        f.write(json.dumps(output,indent=2)+'\n')
    print(json.dumps(totals),flush=True)


if __name__ == '__main__':
    main()
