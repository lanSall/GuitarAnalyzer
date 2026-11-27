"""True-pitch string-only diagnostic of phase-coherent background cancellation."""
import argparse
from collections import Counter
import json
from pathlib import Path

import soundfile as sf
import torch

from . import ROOT
from .cancellation import cancel_ringing
from experiments.attack_pitch.screen import source_files, attack_clip
from experiments.compare_pitch import aligned_window
from guitar_hmi.annotations import load_labels
from data import OPEN_MIDI
from predictor import StringPredictor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True)
    args = parser.parse_args()
    if args.report.exists():
        parser.error('Choose a new report name')
    torch.set_num_threads(1)
    predictor = StringPredictor(ROOT/'models/string_model.pt')
    records,totals = [],{}
    for wave in source_files():
        audio,sr = sf.read(wave,dtype='float32')
        for event in load_labels(wave,require_verified=True)['events']:
            time = event['sample']/sr
            midi = OPEN_MIDI[event['string']]+event['fret']
            raw = predictor.string_probs(aligned_window(audio,time,sr),midi)
            predictions = dict(raw=raw)
            if len(raw)>1:
                clip = attack_clip(audio,time,sr)
                for strength in (.6,.8,1.):
                    cleaned,evidence = cancel_ringing(clip,strength=strength)
                    # The source window has 200 ms prehistory; shared inputs use100.
                    predictions[str(strength)] = predictor.string_probs(cleaned[4800:],midi)
            else:
                predictions.update({str(s):raw for s in (.6,.8,1.)})
            for name,scores in predictions.items():
                string = max(scores,key=scores.get)
                totals.setdefault(name,Counter()).update(expected=1,correct=int(string==event['string']))
            records.append(dict(take=wave.parent.name,time_s=time,midi=midi,truth=event['string'],predictions=predictions))
    with args.report.open('x') as f:
        f.write(json.dumps(dict(method=__doc__,totals=totals,records=records),indent=2)+'\n')
    print(json.dumps(totals),flush=True)


if __name__ == '__main__':
    main()
