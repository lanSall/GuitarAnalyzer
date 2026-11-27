"""Replay frozen timed labels and separate chart-aligned regression recordings."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from . import ROOT
from .screen import source_files
from .analyzer import AttackReviewAnalyzer
from experiments.context_decisions.evaluate import timed
from experiments.evaluate_fresh import select_takes, score_take, summarize
from experiments.evaluate_cnn_live import evaluate
from guitar_hmi.analyzer_options import make_analyzer
from eval_exercises import recorded_takes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--neural', type=Path)
    parser.add_argument('--variants', nargs='+', choices=['baseline', 'earlier_strings', 'attack', 'attack_early', 'attack_solo', 'consensus', 'consensus_early', 'selected'],
                        default=['baseline', 'earlier_strings'])
    parser.add_argument('--fresh', action='store_true')
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():
        parser.error('Choose an unused report name')
    if any(v.startswith('attack') for v in args.variants) and not args.neural:
        parser.error('Attack variants need --neural')
    torch.set_num_threads(2)
    factories = dict(baseline=lambda sr: make_analyzer('cnn_plucks_v2', sr, chords='dsp'),
        earlier_strings=lambda sr: AttackReviewAnalyzer(sr, early_strings=True),
        attack=lambda sr: AttackReviewAnalyzer(sr, network_path=args.neural),
        attack_early=lambda sr: AttackReviewAnalyzer(sr, network_path=args.neural, early_strings=True),
        attack_solo=lambda sr: AttackReviewAnalyzer(sr, network_path=args.neural, agreement=False),
        consensus=lambda sr: AttackReviewAnalyzer(sr, spectral_review=True),
        consensus_early=lambda sr: AttackReviewAnalyzer(sr, spectral_review=True, early_strings=True),
        selected=lambda sr: make_analyzer('cnn_plucks_v3', sr, chords='dsp'))
    waves = source_files()
    old = recorded_takes(ROOT / 'dataset/exercises', [3])
    fresh = select_takes(ROOT / 'dataset') if args.fresh else []
    paths = [*waves, *(p.with_name('annotations.json') for p in waves),
             *(ROOT / 'dataset/exercises' / (t[0] + '.wav') for t in old),
             *(p.with_suffix('.wav') for p, _ in fresh)]
    model_paths = [ROOT/'models/string_model.pt', ROOT/'models/experiments/context_notes.pt',
                   ROOT/'models/experiments/pluck_cnn_v1.pt'] + ([args.neural] if args.neural else [])
    report = dict(variants={}, inputs=[dict(file=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in paths],
        models=[dict(file=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in model_paths],
        limitations='Development recordings already used for policy selection; not independent accuracy. '
        '70 verified timed notes in five unique takes; excludes unresolved labels and duplicate audio. '
        'The older/fresh chart suites use pitch/order alignment, not verified attack times.',
        code_files={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                    for d in ('guitar_hmi','Training','experiments') for p in sorted((ROOT/d).rglob('*.py'))})
    for name in args.variants:
        factory = factories[name]
        results = [timed(p, factory) for p in waves]
        totals = {key: sum(r['counts'][key] for r in results) for key in results[0]['counts']}
        legacy = evaluate(old, factory)
        item = dict(timed=results, total=totals, legacy=legacy)
        if args.fresh:
            scores = [score_take(p, m, factory(48000)) for p, m in fresh]
            item['fresh'] = dict(takes=scores, summary=summarize(scores))
        report['variants'][name] = item
        print(name, 'TIMED', totals, 'OLD', {k:legacy[k] for k in ('expected','exact','extras')}, flush=True)
        if args.fresh:
            print('FRESH', dict(item['fresh']['summary']['all']), flush=True)
    with args.report.open('x') as f:
        f.write(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
