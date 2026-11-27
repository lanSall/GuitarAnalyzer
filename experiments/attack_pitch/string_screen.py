"""Conditional string diagnostics at verified times, not end-to-end scores."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from . import ROOT
from .screen import source_files, attack_clip
from .dictionary import AttackDictionary, spectrum, window, SR
from experiments.compare_pitch import aligned_window
from experiments.cross_string_study import new_energy_spectrogram
from guitar_hmi.annotations import load_labels
from predictor import StringPredictor
from features import spectrogram, standardized_harmonics
from data import OPEN_MIDI


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():
        parser.error('Choose a new report name')
    torch.set_num_threads(1)
    predictor = StringPredictor(ROOT / 'models/string_model.pt')
    dictionary = AttackDictionary(ROOT / 'models/experiments/attack_dictionary_v1.npz')
    records, counts = [], {}
    for wave in source_files():
        audio, sr = sf.read(wave, dtype='float32')
        labels = load_labels(wave, require_verified=True)
        for event in labels['events']:
            time = event['sample'] / sr
            midi = OPEN_MIDI[event['string']] + event['fret']
            x = torch.from_numpy(aligned_window(audio, time, sr)).reshape(1, -1)
            x = x / x.abs().max().clamp(min=1e-6)
            pitch = torch.tensor([midi])
            allowed = predictor.board.allowed[predictor.board.pitch_ids[midi]]
            with torch.inference_mode():
                harmonic = standardized_harmonics(x, pitch, predictor.stats)
                cropped = x.clone()
                cropped[:, 4800 + 7680:] = 0
                early_harmonic = standardized_harmonics(cropped, pitch, predictor.stats)
                raw = spectrogram(x, predictor.bank)
                residual = new_energy_spectrogram(x, predictor.bank, 4800)
                views = dict(raw=(raw, harmonic), residual=(residual, harmonic),
                    early=(raw[..., :8], harmonic), early_harmonic=(raw[..., :8], early_harmonic),
                    residual_early=(residual[..., :8], harmonic),
                    residual_early_harmonic=(residual[..., :8], early_harmonic))
                found = {}
                for name, (spec, h) in views.items():
                    scores = predictor.model.string_logits(predictor.model.embed(spec), h)[0]
                    probabilities = scores.masked_fill(~allowed, float('-inf')).softmax(0)
                    string = int(probabilities.argmax()) + 1
                    found[name] = dict(string=string, score=float(probabilities.max()),
                                       probabilities=probabilities.tolist())
            clip = attack_clip(audio, time, sr)
            onset = round(.2 * SR)
            positive = np.maximum(spectrum(window(clip, onset + 480)) -
                                  spectrum(window(clip, onset - 4320)), 0) * dictionary.weight
            ids = [i for i, (s, f) in enumerate(dictionary.positions) if OPEN_MIDI[s] + f == midi]
            scores = [float(dictionary.position_basis[:, i] @ positive) for i in ids]
            string = dictionary.positions[ids[int(np.argmax(scores))]][0]
            found['template'] = dict(string=string, score=max(scores) / max(sum(scores), 1e-12))
            for name, p in found.items():
                counts.setdefault(name, Counter()).update(expected=1, correct=int(p['string'] == event['string']))
            records.append(dict(take=wave.parent.name, time_s=time, midi=midi,
                                truth=event['string'], predictions=found))
    output = dict(method=__doc__, totals=counts, records=records,
        inputs=[dict(file=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                     annotation_sha256=hashlib.sha256(p.with_name('annotations.json').read_bytes()).hexdigest())
                for p in source_files()])
    with args.report.open('x') as f:
        f.write(json.dumps(output, indent=2) + '\n')
    print(json.dumps(counts), flush=True)


if __name__ == '__main__':
    main()
