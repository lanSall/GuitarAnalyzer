"""Complete frozen recording replays; never use true pitch for runtime decisions."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from . import ROOT, DEFAULT_MODEL
from .analyzer import StringReviewAnalyzer
from experiments.attack_pitch.screen import source_files
from experiments.context_decisions.evaluate import timed
from experiments.evaluate_fresh import select_takes,score_take,summarize
from experiments.evaluate_cnn_live import evaluate
from eval_exercises import recorded_takes
from guitar_hmi.analyzer_options import make_analyzer,describe_analyzer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variants',nargs='+',choices=['baseline','timbre','phase55','phase60','phase75','combined','stable','protected','selected'],
                        default=['baseline','timbre','phase55','phase60','phase75'])
    parser.add_argument('--fresh',action='store_true')
    parser.add_argument('--report',type=Path,required=True)
    args = parser.parse_args()
    if args.report.exists():
        parser.error('Choose a new report name')
    torch.set_num_threads(2)
    from experiments.context_decisions.phase import RingingCancellationAnalyzer
    factories = dict(baseline=lambda sr:make_analyzer('cnn_plucks_v3',sr,chords='dsp'),
        timbre=lambda sr:StringReviewAnalyzer(sr,timbre_path=DEFAULT_MODEL),
        phase55=lambda sr:StringReviewAnalyzer(sr,cancel_min_score=.55),
        phase60=lambda sr:StringReviewAnalyzer(sr,cancel_min_score=.60),
        phase75=lambda sr:StringReviewAnalyzer(sr,cancel_min_score=.75),
        combined=lambda sr:StringReviewAnalyzer(sr,timbre_path=DEFAULT_MODEL,cancel_min_score=.55),
        stable=lambda sr:StringReviewAnalyzer(sr,cancel_min_score=.55,stable=True),
        protected=lambda sr:RingingCancellationAnalyzer(sr),
        selected=lambda sr:make_analyzer('cnn_plucks_v4',sr,chords='dsp'))
    waves = source_files()
    legacy = recorded_takes(ROOT/'dataset/exercises',[3])
    fresh = select_takes(ROOT/'dataset') if args.fresh else []
    paths = [*waves,*(p.with_name('annotations.json') for p in waves),
             *(ROOT/'dataset/exercises'/(t[0]+'.wav') for t in legacy),
             *(ROOT/'dataset/exercises'/(t[0]+'.json') for t in legacy),
             *(p.with_suffix('.wav') for p,_ in fresh),*(p for p,_ in fresh)]
    models = [ROOT/'models/string_model.pt',ROOT/'models/experiments/context_notes.pt',
              ROOT/'models/experiments/pluck_cnn_v1.pt']
    if any(v in ('timbre','combined') for v in args.variants):
        models.append(DEFAULT_MODEL)
    report = dict(variants={},inputs=[dict(file=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in paths],
        models=[dict(file=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in models],
        code_files={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
            for d in ('guitar_hmi','Training','experiments') for p in sorted((ROOT/d).rglob('*.py'))},
        limitations='Development selection on reused mostly G-pattern recordings. Same-session/model-assisted timed labels. '
        'Fresh/older chart scores are sequence alignment, not independently verified event times. No review/exercise optimizer sources.')
    report['selected_profiles'] = {name:describe_analyzer(factories[name](48000),
        'cnn_plucks_v3' if name=='baseline' else 'cnn_plucks_v4',chords='dsp')
        for name in args.variants if name in ('baseline','selected')}
    for name in args.variants:
        factory = factories[name]
        results = [timed(w,factory) for w in waves]
        totals = {k:sum(r['counts'][k] for r in results) for k in results[0]['counts']}
        old = evaluate(legacy,factory)
        item = dict(timed=results,total=totals,legacy=old)
        if args.fresh:
            scores = [score_take(p,info,factory(48000)) for p,info in fresh]
            item['fresh'] = dict(takes=scores,summary=summarize(scores))
        report['variants'][name] = item
        print(name,'TIMED',totals,'OLD',old['exact'],'/',old['expected'],'extras',len(old['extras']),flush=True)
        if args.fresh:
            print('FRESH',dict(item['fresh']['summary']['all']),flush=True)
    with args.report.open('x') as f:
        f.write(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    main()
