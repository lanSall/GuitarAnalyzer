"""Evaluate fresh GUI validation takes, selecting the latest saved take per exercise/condition."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from .cnn_analyzer import ROOT, CnnAnalyzer
from Training.data import midi_of
from Training.eval_exercises import align, check_training_overlap, BLOCK_S, TAIL_S
from guitar_hmi.sources import RingBuffer


def select_takes(root):
    """Skip earlier speed retries by recorded_at, retaining explicit source identities."""
    selected = {}
    for folder, exercises in [("cnn_validation", {"open_strings", "c_arpeggio"}),
                              ("repeat_validation", {"repeat_low_e", "repeat_g", "repeat_high_fs"})]:
        for path in (root / folder).rglob("*.json"):
            info = json.loads(path.read_text(encoding="utf-8"))
            if info.get("exercise") not in exercises or not info.get("condition") or info.get("take") not in (1, 2, 3, 4):
                continue
            if not path.with_suffix(".wav").exists():
                raise ValueError(f"Missing WAV: {path}")
            key = (folder, info["exercise"], info["take"])
            previous = selected.get(key)
            if previous is None or info["recorded_at"] > previous[1]["recorded_at"]:
                selected[key] = (path, info)
        for exercise in exercises:
            for take in range(1, 5):
                if (folder, exercise, take) not in selected:
                    raise ValueError(f"Missing {folder}/{exercise} take {take}")
    return [selected[key] for key in sorted(selected)]


def score_take(path, info, analyzer):
    audio, sr = sf.read(path.with_suffix(".wav"), dtype="float32", always_2d=True)
    if sr != analyzer.sr or audio.shape[1] != 1:
        raise ValueError(f"Expected mono {analyzer.sr} Hz: {path}")
    audio = np.concatenate([audio[:, 0], np.zeros(round(TAIL_S * sr), np.float32)])
    ring = RingBuffer(sr)
    latencies = []
    for i in range(0, len(audio), round(BLOCK_S * sr)):
        ring.write(audio[i:i + round(BLOCK_S * sr)])
        for event in analyzer.process(ring).events:
            if event.frets:
                latencies.append((event.detected_at - event.time) * 1000)
    notes = analyzer.tab.notes
    found = [(6 - next(iter(n.frets)), next(iter(n.frets.values()))) for n in notes]
    expected = [tuple(n) for n in info["notes"]]
    pairs, extra_count = align(expected, found)
    records, used = [], set()
    for i, j in pairs:
        if j is not None:
            used.add(j)
        got = found[j] if j is not None else None
        records.append(dict(note=i + 1, expected=expected[i], found=got,
                            onset=notes[j].time if j is not None else None,
                            pitch_ok=got is not None and midi_of(*expected[i]) == midi_of(*got),
                            exact=got == expected[i]))
    return dict(exercise=info["exercise"], condition=info["condition"],
                file=str(path.with_suffix(".wav")), expected=len(expected),
                aligned=sum(r["found"] is not None for r in records),
                pitch=sum(r["pitch_ok"] for r in records), exact=sum(r["exact"] for r in records),
                extras=extra_count, counts=dict(analyzer.counts),
                records=records, diagnostics=list(analyzer.diagnostics),
                extra_events=[dict(time=notes[j].time, position=p) for j, p in enumerate(found) if j not in used],
                event_latency_mean_ms=float(np.mean(latencies)) if latencies else None)


def summarize(results):
    groups = {}
    for r in results:
        group = ("repeats/" if r["exercise"].startswith("repeat_") else "sequences/") + r["condition"]
        for key in (group, "all"):
            values = groups.setdefault(key, Counter())
            values.update({k: r[k] for k in ("expected", "aligned", "pitch", "exact", "extras")})
            values.update({"candidate_" + k: v for k, v in r["counts"].items()})
    return dict(groups)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path, default=ROOT / "dataset")
    ap.add_argument("--models", type=Path, nargs="+", default=[ROOT / "models/string_model.pt"])
    ap.add_argument("--report", type=Path, default=ROOT / "models/experiments/fresh_20261126.json")
    ap.add_argument("--profiles", nargs="+", choices=["cnn", "cnn_soft", "cnn_repluck"],
                    default=["cnn", "cnn_soft"])
    args = ap.parse_args()
    torch.set_num_threads(4)
    takes = select_takes(args.dataset)
    names = [f"{p.parent.name}/{p.stem}" for p, _ in takes]
    report = dict(inputs=[dict(json=str(p), condition=m["condition"],
                               sha256=hashlib.sha256(p.with_suffix(".wav").read_bytes()).hexdigest())
                          for p, m in takes], models={},
                  limitations="Sequence alignment uses pitch/order, not independently annotated attack times. "
                  "Aligned is not onset recall; repeated-pitch ghosts can substitute for missed attacks. "
                  "Candidate rejection counts are not assigned ground-truth error causes. "
                  "Latest saved takes replace earlier retries; actual pace differs from metadata target.")
    for model in args.models:
        check_training_overlap(model, names)
        model_results = dict(sha256=hashlib.sha256(model.read_bytes()).hexdigest(), profiles={})
        for profile in args.profiles:
            print(model.name, profile, flush=True)
            scores = []
            for path, info in takes:
                analyzer = CnnAnalyzer(48000, model, onset_delta=2 if profile == "cnn" else 1,
                                       min_attack_db=-62 if profile == "cnn" else -72,
                                       local_repeat=profile == "cnn_repluck")
                result = score_take(path, info, analyzer)
                scores.append(result)
                print(info["exercise"], info["condition"],
                      f"{result['exact']}/{result['expected']} exact; {result['extras']} extras; {result['counts']}", flush=True)
            summary = summarize(scores)
            model_results["profiles"][profile] = dict(summary=summary, takes=scores)
            print("TOTAL", json.dumps(summary["all"]), flush=True)
        report["models"][str(model)] = model_results
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.report}")


if __name__ == "__main__":
    main()
