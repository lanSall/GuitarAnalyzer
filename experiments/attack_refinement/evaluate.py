"""Reproducible policy screen or full validation; never edits labels/checkpoints."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path
import torch
import numpy as np

from experiments.context_notes import ROOT
from experiments.attack_pitch.screen import source_files
from experiments.context_decisions.evaluate import timed
from experiments.evaluate_fresh import select_takes, score_take, summarize
from experiments.evaluate_cnn_live import evaluate
from eval_exercises import recorded_takes
from guitar_hmi.analyzer_options import make_analyzer,describe_analyzer
from .analyzer import AttackRefinementAnalyzer

POLICIES = dict(v4=dict(threshold=.7), v5=dict(threshold=.6), v6=dict(selected_checkpoint=2),
    threshold65=dict(threshold=.65), threshold50=dict(threshold=.5),
    early8=dict(frames=8), early12=dict(frames=12),
    first_gate=dict(context_gate='first'), no_note_gate=dict(context_gate='no_note'),
    strong_gate=dict(context_gate='strong_no_note'),
    peaks45=dict(peak_gap=.045),peaks60=dict(peak_gap=.06),peaks80=dict(peak_gap=.08),
    peaks60_gate=dict(peak_gap=.06,context_gate='first'),
    early8_peaks60=dict(frames=8,peak_gap=.06),early8_peaks80=dict(frames=8,peak_gap=.08),
    accepted_pitch100=dict(pitch_review='accepted'),
    all_pitch100=dict(pitch_review='all'),accepted_pitch170=dict(pitch_review='accepted',spectral_s=.17),
    pitch8=dict(frames=8,pitch_only=True),
    pitch8_peaks80=dict(frames=8,pitch_only=True,peak_gap=.08),
    pitch8_peaks80_gate=dict(frames=8,pitch_only=True,peak_gap=.08,context_gate='no_note'),
    pitch8_peaks60=dict(frames=8,pitch_only=True,peak_gap=.06),
    pitch8_peaks80_55=dict(frames=8,pitch_only=True,peak_gap=.08,threshold=.55),
    pitch8_peaks80_50=dict(frames=8,pitch_only=True,peak_gap=.08,threshold=.5),
    pitch8_peaks80_45=dict(frames=8,pitch_only=True,peak_gap=.08,threshold=.45),
    pitch8_peaks80_55_gate=dict(frames=8,pitch_only=True,peak_gap=.08,threshold=.55,context_gate='no_note'),
    pitch8_peaks80_pitch=dict(frames=8,pitch_only=True,peak_gap=.08,pitch_review='accepted'),
    warm8_peaks80=dict(frames=8,pitch_only=True,warm_pitch=True,peak_gap=.08),
    warm8_peaks60=dict(frames=8,pitch_only=True,warm_pitch=True,peak_gap=.06),
    warm8_peaks80_55=dict(frames=8,pitch_only=True,warm_pitch=True,peak_gap=.08,threshold=.55),
    warm8_peaks80_50=dict(frames=8,pitch_only=True,warm_pitch=True,peak_gap=.08,threshold=.5),
    warm6_peaks80_50=dict(frames=6,pitch_only=True,warm_pitch=True,peak_gap=.08,threshold=.5),
    warm10_peaks80_50=dict(frames=10,pitch_only=True,warm_pitch=True,peak_gap=.08,threshold=.5),
    safe8_peaks80_50=dict(frames=8,pitch_only=True,pitch_min_score=.5,peak_gap=.08,threshold=.5),
    safe8_peaks80_55=dict(frames=8,pitch_only=True,pitch_min_score=.5,peak_gap=.08,threshold=.55),
    warm55_weak=dict(frames=8,pitch_only=True,warm_pitch=True,peak_gap=.08,threshold=.55,context_gate='weak_agreement'),
    warm50_weak=dict(frames=8,pitch_only=True,warm_pitch=True,peak_gap=.08,threshold=.5,context_gate='weak_agreement'),
    warm50_weak_none=dict(frames=8,pitch_only=True,warm_pitch=True,peak_gap=.08,threshold=.5,context_gate='weak_no_note'),
    weak55_rise4=dict(frames=8,pitch_only=True,warm_pitch=True,peak_gap=.08,threshold=.55,weak_min_rise=4.),
    weak50_rise4=dict(frames=8,pitch_only=True,warm_pitch=True,peak_gap=.08,threshold=.5,weak_min_rise=4.),
    weak55_gap70=dict(frames=8,pitch_only=True,warm_pitch=True,peak_gap=.07,threshold=.55,weak_min_rise=4.),
    weak55_pitch10=dict(frames=10,pitch_only=True,warm_pitch=True,peak_gap=.08,threshold=.55,weak_min_rise=4.),
    phase50=dict(frames=8,pitch_only=True,warm_pitch=True,peak_gap=.08,threshold=.5,weak_min_rise=4.,low_phase=True),
    phase45=dict(frames=8,pitch_only=True,warm_pitch=True,peak_gap=.08,threshold=.45,weak_min_rise=4.,low_phase=True),
    ambiguous30=dict(frames=8,pitch_only=True,warm_pitch=True,peak_gap=.08,threshold=.55,weak_min_rise=4.,ambiguous_score=.3),
    ambiguous50=dict(frames=8,pitch_only=True,warm_pitch=True,peak_gap=.08,threshold=.55,weak_min_rise=4.,ambiguous_score=.5),
    weak55_centroid=dict(frames=8,pitch_only=True,warm_pitch=True,peak_gap=.08,threshold=.55,weak_min_rise=4.,time_centroid=True),
    weak55_pitch4=dict(frames=4,pitch_only=True,warm_pitch=True,peak_gap=.08,threshold=.55,weak_min_rise=4.),
    weak55_pitch6=dict(frames=6,pitch_only=True,warm_pitch=True,peak_gap=.08,threshold=.55,weak_min_rise=4.),
    residual8=dict(frames=8,pitch_only=True,warm_pitch=True,peak_gap=.08,threshold=.55,weak_min_rise=4.,residual_pitch=True),
    residual16=dict(frames=16,pitch_only=True,warm_pitch=True,peak_gap=.08,threshold=.55,weak_min_rise=4.,residual_pitch=True))

def json_scalar(value):
    if isinstance(value,np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def factory(name):
    if name in ('v4','v5','v6'):
        return lambda sr: make_analyzer('cnn_plucks_'+name,sr,chords='dsp')
    return lambda sr: AttackRefinementAnalyzer(sr,**POLICIES[name])


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--policies',nargs='+',choices=list(POLICIES),default=list(POLICIES))
    ap.add_argument('--full',action='store_true')
    ap.add_argument('--report',type=Path,required=True)
    args=ap.parse_args()
    torch.set_num_threads(4)
    if args.report.exists():ap.error('Choose a new report path')
    frozen=json.loads((ROOT/'models/experiments/ringing_cancellation_final_v1.json').read_text())
    identities=frozen['inputs']+frozen['models']
    def check():
        for e in identities:
            if hashlib.sha256(Path(e['file']).read_bytes()).hexdigest()!=e['sha256']:
                raise ValueError('Frozen input changed: '+e['file'])
    check()
    # Use the frozen manifest even if the user records more takes during a run.
    fresh=[]
    for e in frozen['inputs']:
        p=Path(e['file'])
        if p.suffix=='.json' and any(folder in p.parts for folder in ('cnn_validation','repeat_validation')):
            fresh.append((p,json.loads(p.read_text(encoding='utf-8'))))
    fresh.sort(key=lambda item:(item[0].parts[-3],item[1]['exercise'],item[1]['take']))
    if len(fresh)!=20:
        raise ValueError('Expected the twenty frozen exercise recordings')
    frozen_paths={str(Path(e['file']).resolve()) for e in identities}
    if any(str(p.resolve()) not in frozen_paths for p,_ in fresh):
        raise ValueError('Latest exercise selection differs from frozen inputs')
    cases=fresh if args.full else [(p,m) for p,m in fresh if
        (m['exercise'] in ('open_strings','c_arpeggio') and 'fast' in m['condition'])
        or m['exercise']=='repeat_g']
    report=dict(mode='full' if args.full else 'development screen',policies={},inputs=identities,
        commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        code={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
              for p in [*sorted((ROOT/'experiments/attack_refinement').glob('*.py')),
                        ROOT/'experiments/cnn_analyzer.py',ROOT/'guitar_hmi/analyzer_options.py']},
        limitations='Reused development recordings. Chart alignment is not timed onset truth. No optimizer training.')
    args.report.parent.mkdir(exist_ok=True,parents=True)
    for name in args.policies:
        build=factory(name)
        scores=[]
        for p,m in cases:
            a=build(48000)
            s=score_take(p,m,a)
            s['context_observations']=getattr(a,'context_observations',[])
            scores.append(s)
        item=dict(config=POLICIES[name],fresh=dict(takes=scores,summary=summarize(scores)))
        if name in ('v4','v5','v6'):
            item['profile']=describe_analyzer(build(48000),'cnn_plucks_'+name,chords='dsp')
        if args.full:
            item['timed']=[timed(p,build) for p in source_files()]
            item['total']={k:sum(s['counts'][k] for s in item['timed']) for k in item['timed'][0]['counts']}
            item['legacy']=evaluate(recorded_takes(ROOT/'dataset/exercises',[3]),build)
        report['policies'][name]=item
        check()
        report['inputs_unchanged']=True
        args.report.write_text(json.dumps(report,indent=2,default=json_scalar)+'\n')
        print(name,'FRESH',dict(item['fresh']['summary']['all']),
            'TIMED',item.get('total'),'OLD',item.get('legacy',{}).get('exact'),flush=True)

if __name__=='__main__':main()
