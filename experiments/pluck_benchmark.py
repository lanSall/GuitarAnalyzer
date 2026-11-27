"""Controlled soft isolated/repeated-note tests; synthetic probes, not held-out accuracy."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .cnn_analyzer import CnnAnalyzer, ROOT
from .soft_plucks import mixes
from data import load_rows
import soundfile as sf
from guitar_hmi.sources import RingBuffer
from guitar_hmi.analysis import FluxOnsetDetector


class ShortLocate(FluxOnsetDetector):
    def __init__(self, sr, **kwargs):
        super().__init__(sr, **kwargs)
        self.lookahead = round(.02 * sr)


def cases():
    rows = load_rows(ROOT / "dataset")
    sources = {}
    for string, fret in [(6, 0), (3, 0), (1, 2)]:
        row = next(r for r in rows if r["string"] == string and r["fret"] == fret)
        clip, sr = sf.read(row["path"], dtype="float32", always_2d=True)
        clip = clip.mean(axis=1)[round(float(row["onset_s"]) * sr):]
        clip = clip / (max(abs(clip)) + 1e-9)
        sources[(string, fret)] = clip
        for peak_db in [-18, -36, -48, -60]:
            audio = np.zeros(144000, np.float32)
            start = round(.3 * sr)
            n = min(len(clip), len(audio) - start)
            audio[start:start + n] = clip[:n] * 10 ** (peak_db / 20)
            yield dict(kind="isolated", string=string, fret=fret, peak_db=peak_db,
                       times=[.3]), audio
        for gap in [.07, .12, .18, .3]:
            audio = np.zeros(144000, np.float32)
            for k, onset in enumerate([.3, .3 + gap]):
                start = round(onset * sr)
                n = min(len(clip), len(audio) - start)
                # Same-string repluck: previous vibration stops at the second attack.
                if k == 0:
                    n = min(n, round(gap * sr))
                audio[start:start + n] += clip[:n] * .1
            yield dict(kind="repeat", string=string, fret=fret, gap=gap,
                       times=[.3, .3 + gap]), audio
    for first, second in [((6, 0), (1, 2)), ((3, 0), (1, 2)), ((1, 2), (6, 0))]:
        for gap in [.12, .18, .3]:
            audio = np.zeros(144000, np.float32)
            for position, onset in zip([first, second], [.3, .3 + gap]):
                clip = sources[position]
                start = round(onset * 48000)
                n = min(len(clip), len(audio) - start)
                audio[start:start + n] += clip[:n] * .1
            yield dict(kind="transition", string=first[0], fret=first[1], gap=gap,
                       positions=[list(first), list(second)], times=[.3, .3 + gap]), audio


def run_case(meta, audio, profile):
    analyzer = CnnAnalyzer(48000, onset_delta=1 if profile != "current" else 2,
                          repeat_attacks=profile == "repeat_attack",
                          min_attack_db=-72 if profile == "soft" else -62)
    if profile == "short_locate":
        analyzer.onsets = ShortLocate(48000, delta_db=1)
    ring = RingBuffer(48000)
    for i in range(0, len(audio), 768):
        ring.write(audio[i:i + 768])
        analyzer.process(ring)
    # Time-only one-to-one matching; a neighboring event cannot count twice.
    used = set()
    detected = correct = 0
    for k, onset in enumerate(meta["times"]):
        candidates = [(abs(d["time"] - onset), i) for i, d in enumerate(analyzer.diagnostics)
                      if i not in used and abs(d["time"] - onset) < .035]
        if candidates:
            _, i = min(candidates)
            used.add(i)
            detected += 1
            d = analyzer.diagnostics[i]
            target = tuple(meta["positions"][k]) if "positions" in meta else (meta["string"], meta["fret"])
            correct += d["stage"] == "accepted" and (d["string"], d["fret"]) == target
    return dict(**meta, profile=profile, expected=len(meta["times"]), detected=detected,
                correct=correct, accepted=len(analyzer.tab.notes), diagnostics=list(analyzer.diagnostics))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--report", type=Path, default=ROOT / "models/experiments/pluck_benchmark.json")
    args = ap.parse_args()
    torch.set_num_threads(4)
    results = []
    for meta, audio in cases():
        for profile in ["current", "sensitive", "short_locate", "repeat_attack", "soft"]:
            result = run_case(meta, audio, profile)
            results.append(result)
    for profile in ["current", "sensitive", "short_locate", "repeat_attack", "soft"]:
        for kind in ["isolated", "repeat", "transition"]:
            selected = [r for r in results if r["profile"] == profile and r["kind"] == kind]
            print(profile, kind, {key: sum(r[key] for r in selected) for key in ["expected", "detected", "correct", "accepted"]}, flush=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
