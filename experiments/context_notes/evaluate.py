"""Evaluate context model on real development recordings and old ghost regressions."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from . import ROOT, DEFAULT_MODEL
from .analyzer import ContextAnalyzer, ContextFallbackAnalyzer
from experiments.evaluate_fresh import select_takes, score_take, summarize
from experiments.evaluate_cnn_live import evaluate
from experiments.cnn_analyzer import CnnAnalyzer
from Training.eval_exercises import recorded_takes, check_training_overlap


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--report", type=Path, default=ROOT / "models/experiments/context_notes_results.json")
    args = ap.parse_args()
    torch.set_num_threads(4)
    takes = select_takes(ROOT / "dataset")
    old = recorded_takes(ROOT / "dataset/exercises", [3])
    names = [f"{p.parent.name}/{p.stem}" for p, _ in takes] + [t[0] for t in old]
    check_training_overlap(args.model, names)
    saved = torch.load(args.model, weights_only=True)
    trained_hashes = {r['sha256'] for key in ['training_manifest', 'validation_manifest'] for r in saved[key]}
    inputs = [dict(file=str(p.with_suffix('.wav')), sha256=hashlib.sha256(p.with_suffix('.wav').read_bytes()).hexdigest())
              for p, _ in takes]
    if any(i['sha256'] in trained_hashes for i in inputs):
        raise ValueError("Evaluation contains a training or synthetic-validation source file")
    report = dict(model=str(args.model), model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
                  shared_model=str(ROOT / 'models/string_model.pt'),
                  shared_model_sha256=hashlib.sha256((ROOT / 'models/string_model.pt').read_bytes()).hexdigest(),
                  training_config=saved['training_config'], inputs=inputs,
                  legacy_inputs=[dict(file=str(ROOT / 'dataset/exercises' / (t[0]+'.wav')),
                                      sha256=hashlib.sha256((ROOT / 'dataset/exercises' / (t[0]+'.wav')).read_bytes()).hexdigest())
                                 for t in old], variants={})
    factories = {
        "current_repluck": lambda sr: CnnAnalyzer(sr, onset_delta=1, min_attack_db=-72, local_repeat=True),
        "context_with_gate": lambda sr: ContextAnalyzer(sr, args.model),
        "context_learned_rejection_only": lambda sr: ContextAnalyzer(sr, args.model, use_rise_gate=False),
        "context_fallback": lambda sr: ContextFallbackAnalyzer(sr, args.model),
    }
    for name, factory in factories.items():
        scores = [score_take(p, m, factory(48000)) for p, m in takes]
        summary = summarize(scores)
        legacy = evaluate(old, factory)
        report['variants'][name] = dict(summary=summary, takes=scores, legacy=legacy)
        print(name, dict(summary['all']), flush=True)
        print('old', {k:v for k,v in legacy.items() if k!='records'}, flush=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
