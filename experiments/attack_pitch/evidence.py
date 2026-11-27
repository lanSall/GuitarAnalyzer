"""Collect independent pitch evidence for all detector candidates in frozen takes."""
import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from .screen import source_files, attack_clip
from .spectral import matched_evidence
from experiments.context_decisions.evaluate import timed
from experiments.compare_pitch import aligned_window
from guitar_hmi.analyzer_options import make_analyzer
from guitar_hmi.annotations import load_labels, match_times
from data import OPEN_MIDI


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():
        parser.error('Use an unused report name')
    torch.set_num_threads(1)
    records = []
    for wave in source_files():
        models = []
        def factory(sr):
            analyzer = make_analyzer('cnn_plucks_v2', sr, chords='dsp')
            models.append(analyzer)
            return analyzer
        result = timed(wave, factory)
        analyzer = models[0]
        audio, sr = sf.read(wave, dtype='float32')
        labels = load_labels(wave, require_verified=True)
        candidates = list(analyzer.onsets.emitted)
        pairs, _ = match_times([e['sample']/sr for e in labels['events']], [e['time'] for e in candidates], .05)
        truth = {j: labels['events'][i] for i, j in pairs if j is not None}
        diagnostics = {round(d['time'], 5): d for d in result['diagnostics']}
        for j, event in enumerate(candidates):
            time = event['time']
            context = analyzer.context.predict(aligned_window(audio, time, sr))
            spectral = matched_evidence(attack_clip(audio, time, sr))
            target = truth.get(j)
            records.append(dict(take=wave.parent.name, time_s=time,
                truth_midi=OPEN_MIDI[target['string']]+target['fret'] if target else None,
                onset_score=event['score'], context=context, spectral=spectral,
                decision=diagnostics.get(round(time, 5))))
    with args.report.open('x') as f:
        f.write(json.dumps(records, indent=2)+'\n')
    for r in records:
        if r['truth_midi'] is not None and r['decision'] and r['decision']['stage']=='rise_rejected':
            print(json.dumps(r), flush=True)


if __name__ == '__main__':
    main()
