"""Classify at frozen human attack times; diagnostic, not end-to-end accuracy."""
import argparse,hashlib,json
from pathlib import Path
from collections import Counter
import numpy as np,soundfile as sf,torch

from . import ROOT,DEFAULT_MODEL
from .model import AttackPitchPredictor
from .dictionary import AttackDictionary
from experiments.context_decisions.evaluate import original_snapshot
from guitar_hmi.annotations import load_labels
from data import OPEN_MIDI
from predictor import StringPredictor


def source_files():
    return [original_snapshot(),*sorted((ROOT/'models/experiments/new_patterns_20261126_confirmed_inputs').rglob('audio.wav')),
            *sorted((ROOT/'models/experiments/annotated_takes_20261126_corrected_g_inputs_v2').rglob('audio.wav'))]


def attack_clip(audio,onset,sr):
    start=round(onset*sr)-round(.2*sr);length=round(.45*sr)
    out=np.zeros(length,np.float32);lo=max(0,start);hi=min(len(audio),start+length)
    if hi>lo:out[lo-start:hi-start]=audio[lo:hi]
    return out


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--neural',type=Path)
    ap.add_argument('--report',type=Path,required=True);args=ap.parse_args()
    if args.report.exists():ap.error('Choose an unused report name')
    torch.set_num_threads(1)
    dictionary=AttackDictionary(ROOT/'models/experiments/attack_dictionary_v1.npz')
    network=AttackPitchPredictor(args.neural) if args.neural else None
    shared=StringPredictor(ROOT/'models/string_model.pt');records=[];totals={}
    files=source_files()
    for wave in files:
        labels=load_labels(wave,require_verified=True);audio,sr=sf.read(wave,dtype='float32')
        for i,event in enumerate(labels['events'],1):
            t=event['sample']/sr;clip=attack_clip(audio,t,sr);found=dictionary.predict(clip)
            if network:found['neural']=network.predict(clip)
            midi=OPEN_MIDI[event['string']]+event['fret']
            for method,prediction in found.items():
                # Shared string model expects 100 ms before /250 ms after.
                from experiments.compare_pitch import aligned_window
                probabilities=shared.string_probs(aligned_window(audio,t,sr),prediction['midi'])
                string=max(probabilities,key=probabilities.get) if probabilities else None
                values=totals.setdefault(method,Counter());values.update(expected=1,pitch_correct=int(prediction['midi']==midi),
                    position_correct=int(prediction['midi']==midi and string==event['string']))
                prediction['shared_string']=string
            records.append(dict(take=wave.parent.name,note=i,time_s=t,truth_midi=midi,
                expected={'string':event['string'],'fret':event['fret']},predictions=found))
    report=dict(method='Diagnostic classification at supplied verified times; does not measure onset recall, false events or acceptance gates.',
        totals=totals,records=records,inputs=[dict(file=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),annotation_sha256=hashlib.sha256(p.with_name('annotations.json').read_bytes()).hexdigest()) for p in files])
    with args.report.open('x') as f:f.write(json.dumps(report,indent=2)+'\n')
    print(json.dumps(totals),flush=True)


if __name__=='__main__':main()
