"""Replay recordings through complete experimental and original live analyzers."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .cnn_analyzer import CnnAnalyzer, ROOT
from Training.data import midi_of
from Training.eval_exercises import recorded_takes, align, check_training_overlap, BLOCK_S, TAIL_S
from guitar_hmi.model_analyzer import ModelAnalyzer
from guitar_hmi.sources import RingBuffer


def evaluate(takes, factory):
    records, extras, latencies = [], [], []
    for name, audio, sr, expected, _ in takes:
        analyzer = factory(sr)
        analyzer.mode = "picking"
        ring = RingBuffer(sr)
        audio = np.concatenate([audio, np.zeros(round(TAIL_S * sr), np.float32)])
        for i in range(0, len(audio), round(BLOCK_S * sr)):
            ring.write(audio[i:i + round(BLOCK_S * sr)])
            frame = analyzer.process(ring)
            for ev in frame.events:
                if ev.kind == "note" and ev.frets:
                    latencies.append((ev.detected_at - ev.time) * 1000)
        notes = analyzer.tab.notes
        found = [(6 - next(iter(n.frets)), next(iter(n.frets.values()))) for n in notes]
        pairs, _ = align(expected, found)
        used = set()
        for i, j in pairs:
            if j is not None:
                used.add(j)
            records.append(dict(take=name, note=i + 1, expected=list(expected[i]),
                                found=list(found[j]) if j is not None else None,
                                pitch_ok=j is not None and midi_of(*expected[i]) == midi_of(*found[j]),
                                exact=j is not None and expected[i] == found[j]))
        extras.extend(dict(take=name, time=notes[j].time, position=list(p))
                      for j, p in enumerate(found) if j not in used)
    return dict(expected=len(records), found=sum(r["found"] is not None for r in records),
                pitch_correct=sum(r["pitch_ok"] for r in records),
                exact=sum(r["exact"] for r in records), extras=extras,
                event_latency_ms_mean=float(np.mean(latencies)) if latencies else None,
                event_latency_ms_max=max(latencies, default=None), records=records)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", type=Path, nargs="+", default=[ROOT / "models/string_model.pt"])
    ap.add_argument("--dir", type=Path, default=ROOT / "dataset/exercises")
    ap.add_argument("--takes", type=int, nargs="+", default=[3])
    ap.add_argument("--report", type=Path, default=ROOT / "models/experiments/cnn_live_results.json")
    args = ap.parse_args()
    torch.set_num_threads(4)
    takes = recorded_takes(args.dir, args.takes)
    if not takes:
        ap.error("No takes found")
    results = {}
    for path in args.models:
        check_training_overlap(path, [t[0] for t in takes])
        results[str(path)] = {}
        for name, factory in (("cnn", lambda sr: CnnAnalyzer(sr, path)),
                              ("original", lambda sr: ModelAnalyzer(sr, path, None, None))):
            result = evaluate(takes, factory)
            results[str(path)][name] = result
            print(path.name, name, {k: v for k, v in result.items() if k != "records"}, flush=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(dict(takes=args.takes, results=results), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
