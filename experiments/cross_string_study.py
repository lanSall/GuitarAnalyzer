"""Offline test of suppressing pre-pluck ringing in the CNN spectrogram input."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from .cnn_analyzer import CnnAnalyzer, ROOT
from .evaluate_fresh import select_takes, score_take, summarize
from .evaluate_cnn_live import evaluate
from eval_exercises import recorded_takes, check_training_overlap
from features import N_FFT, HOP


def new_energy_spectrogram(audio, bank, pre_samples, subtraction=.8):
    """Suppress steady pre-onset FFT magnitudes; preserve the existing feature dimensions."""
    window = torch.hann_window(N_FFT)
    before = torch.stft(audio[:, :pre_samples], N_FFT, HOP, window=window,
                        center=False, return_complex=True).abs().mean(dim=2)
    after = torch.stft(audio[:, pre_samples:], N_FFT, HOP, window=window,
                       center=False, return_complex=True).abs()
    remaining = (after - subtraction * before[:, :, None]).clamp(min=0)
    db = 20 * torch.log10(bank @ remaining + 1e-8)
    db -= db.amax(dim=(1, 2), keepdim=True)
    return (db.clamp(min=-80) / 80 + 1).unsqueeze(1)


class NewEnergyAnalyzer(CnnAnalyzer):
    name = "OFFLINE: pre-pluck spectrum suppression"

    def _input_spectrogram(self, audio):
        return new_energy_spectrogram(audio, self.predictor.bank, self.pre)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, default=ROOT / "models/string_model.pt")
    ap.add_argument("--report", type=Path, default=ROOT / "models/experiments/cross_string_study.json")
    args = ap.parse_args()
    torch.set_num_threads(4)
    takes = select_takes(ROOT / "dataset")
    check_training_overlap(args.model, [f"{p.parent.name}/{p.stem}" for p, _ in takes])
    report = dict(model=str(args.model), model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
                  inputs=[dict(file=str(p.with_suffix('.wav')), sha256=hashlib.sha256(p.with_suffix('.wav').read_bytes()).hexdigest())
                          for p, _ in takes], variants={})
    for name, cls in [("current_repluck", CnnAnalyzer), ("new_energy", NewEnergyAnalyzer)]:
        results = [score_take(p, m, cls(48000, args.model, onset_delta=1, min_attack_db=-72, local_repeat=True))
                   for p, m in takes]
        summary = summarize(results)
        legacy = evaluate(recorded_takes(ROOT / "dataset/exercises", [3]),
                          lambda sr: cls(sr, args.model, onset_delta=1, min_attack_db=-72, local_repeat=True))
        report["variants"][name] = dict(summary=summary, takes=results, legacy=legacy)
        print(name, dict(summary['all']), flush=True)
        print('legacy', {k:v for k,v in legacy.items() if k!='records'}, flush=True)
        for t in results:
            if not t['exercise'].startswith('repeat_'):
                print(t['exercise'],t['condition'],f"{t['exact']}/{t['expected']}",t['extras'], flush=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
