"""Frozen development inputs shared by retained policy comparison scripts."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def source_files():
    # Loading the historical snapshot belongs to offline evaluation only.
    from experiments.context_decisions.evaluate import original_snapshot
    return [original_snapshot(),
            *sorted((ROOT/'models/experiments/new_patterns_20261126_confirmed_inputs').rglob('audio.wav')),
            *sorted((ROOT/'models/experiments/annotated_takes_20261126_corrected_g_inputs_v2').rglob('audio.wav'))]


def attack_clip(audio, onset, sr):
    start = round(onset*sr)-round(.2*sr)
    length = round(.45*sr)
    out = np.zeros(length, np.float32)
    lo, hi = max(0, start), min(len(audio), start+length)
    if hi > lo:
        out[lo-start:hi-start] = audio[lo:hi]
    return out
