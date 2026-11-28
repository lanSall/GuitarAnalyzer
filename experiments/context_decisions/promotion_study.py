"""Development-only sensitivity sweep; never changes the promoted v4 policy."""
import json
import hashlib
from pathlib import Path
import torch
from experiments.context_notes import ROOT
from experiments.evaluation_inputs import source_files
from experiments.context_decisions.evaluate import timed
from experiments.evaluate_fresh import select_takes, score_take, summarize
from experiments.evaluate_cnn_live import evaluate
from Training.eval_exercises import recorded_takes
from guitar_hmi.analyzer_options import make_analyzer

def main():
    torch.set_num_threads(4)
    target = ROOT/'models/experiments/main_v4_sensitivity_20261126.json'
    if target.exists():
        raise ValueError('Report already exists')
    variants = dict(main={}, detector55=dict(threshold=.55), detector60=dict(threshold=.6),
        detector80=dict(threshold=.8), rise4=dict(rise=4), quiet78=dict(quiet=-78),
        context60=dict(context=.6))
    waves = source_files()
    fresh = select_takes(ROOT/'dataset')
    old = recorded_takes(ROOT/'dataset/exercises',[3])
    paths = [*waves,*(w.with_name('annotations.json') for w in waves),
             *(p for p,_ in fresh),*(p.with_suffix('.wav') for p,_ in fresh)]
    identities = {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    report = dict(variants={},inputs=identities,limitations='Reused development takes; chart alignment is not timed onset truth. No training or policy promotion.')
    for name,config in variants.items():
        def factory(sr):
            a=make_analyzer('cnn_plucks_v4',sr,chords='dsp')
            if 'threshold' in config:a.onsets.threshold=config['threshold']
            if 'rise' in config:a.min_rise_db=config['rise']
            if 'quiet' in config:a.min_attack_db=config['quiet']
            if 'context' in config:a.agreement_context_min_score=config['context']
            return a
        scores=[timed(w,factory) for w in waves]
        totals={k:sum(s['counts'][k] for s in scores) for k in scores[0]['counts']}
        broader=[score_take(p,m,factory(48000)) for p,m in fresh]
        legacy=evaluate(old,factory)
        report['variants'][name]=dict(config=config,timed=scores,total=totals,
            fresh=dict(takes=broader,summary=summarize(broader)),legacy=legacy)
        target.write_text(json.dumps(report,indent=2)+'\n')
        print(name,totals,'fresh',dict(summarize(broader)['all']),
              'legacy',legacy['exact'],legacy['expected'],'extras',len(legacy['extras']),flush=True)
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in identities.items())

if __name__=='__main__':main()
