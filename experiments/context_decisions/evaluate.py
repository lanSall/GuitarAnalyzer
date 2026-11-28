"""Frozen-input decision ablations; no training, labels or weight writes."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import zipfile

import numpy as np
import soundfile as sf
import torch

from .analyzer import ContextDecisionAnalyzer, SelectiveContextAnalyzer
from experiments.pluck_cnn.detector import make_analyzer
from experiments.context_notes import ROOT
from experiments.evaluate_annotations import score_labels
from experiments.evaluate_cnn_live import evaluate
from experiments.evaluate_fresh import select_takes, score_take, summarize
from guitar_hmi.annotations import load_labels
from guitar_hmi.sources import RingBuffer
from guitar_hmi.analyzer_options import make_analyzer as selected_analyzer, describe_analyzer
from Training.eval_exercises import recorded_takes


FACTORIES = {
    "baseline": lambda sr: selected_analyzer("cnn_plucks", sr, chords="dsp"),
    "context_shared_gate": lambda sr: ContextDecisionAnalyzer(sr, gate=True),
    "context_shared": lambda sr: ContextDecisionAnalyzer(sr),
    "context_own_strings": lambda sr: ContextDecisionAnalyzer(sr, shared_strings=False),
    "selective": lambda sr: SelectiveContextAnalyzer(sr),
    "selective_strings": lambda sr: selected_analyzer("cnn_plucks_v2", sr, chords="dsp"),
}


def original_snapshot():
    folder = ROOT / "models/experiments/context_decisions_original_input"
    folder.mkdir(exist_ok=True)
    with zipfile.ZipFile(ROOT / "models/experiments/annotated_baseline_v1_archive.zip") as archive:
        for name in ("audio.wav", "annotations.json"):
            data = archive.read("take/" + name)
            target = folder / name
            if target.exists():
                if target.read_bytes() != data:
                    raise ValueError("Frozen original input changed")
            else:
                with target.open("xb") as f:
                    f.write(data)
    return folder / "audio.wav"


def timed(wave, factory):
    labels = load_labels(wave, require_verified=True)
    audio, sr = sf.read(wave, dtype="float32")
    analyzer = factory(sr)
    ring = RingBuffer(sr)
    padded = np.r_[audio, np.zeros(round(.6 * sr), np.float32)]
    start = time.perf_counter()
    delays = []
    for i in range(0, len(padded), 768):
        ring.write(padded[i:i+768])
        frame = analyzer.process(ring)
        delays.extend((e.detected_at-e.time)*1000 for e in frame.events if e.frets)
    predictions = [dict(time_s=n.time, positions=[dict(string=6-i, fret=f)
        for i, f in sorted(n.frets.items())]) for n in analyzer.tab.notes]
    return dict(score_labels(labels, predictions), file=str(wave),
        waveform_sha256=labels["waveform_sha256"],
        annotation_sha256=hashlib.sha256(wave.with_name("annotations.json").read_bytes()).hexdigest(),
        diagnostics=list(analyzer.diagnostics), processing_s=time.perf_counter()-start,
        detector_counts=dict(analyzer.counts),
        audio_delay_ms_mean=float(np.mean(delays)) if delays else None,
        audio_delay_ms_max=max(delays, default=None))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variants", nargs="+", choices=list(FACTORIES), default=list(FACTORIES))
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--report", type=Path, required=True)
    args = ap.parse_args()
    if args.report.exists():
        ap.error("Choose a new report name; prior results are preserved")
    torch.set_num_threads(4)
    labeled = sorted((ROOT / "models/experiments/new_patterns_20261126_confirmed_inputs").rglob("audio.wav"))
    original = original_snapshot()
    old = recorded_takes(ROOT / "dataset/exercises", [3])
    fresh = select_takes(ROOT / "dataset") if args.fresh else []
    report = dict(variants={}, models=[dict(file=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        for p in (ROOT/"models/string_model.pt", ROOT/"models/experiments/context_notes.pt",
                  ROOT/"models/experiments/pluck_cnn_v1.pt")],
        limitations="Development ablation. Model-assisted timing labels; old/fresh scores use chart alignment. No independent generalization claims.")
    report["inputs"] = [dict(file=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        for p in [*labeled, original, *(p.with_suffix('.wav') for p,_ in fresh),
                  *(ROOT/'dataset/exercises'/(t[0]+'.wav') for t in old)]]
    report["code_files"] = {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
        for d in ('guitar_hmi','Training','experiments') for p in sorted((ROOT/d).rglob('*.py'))}
    report["selected_presets"] = {kind:describe_analyzer(selected_analyzer(kind,48000,chords="dsp"),kind,chords="dsp")
        for kind in ('cnn_plucks','cnn_plucks_v2')}
    for name in args.variants:
        factory = FACTORIES[name]
        results = [timed(p, factory) for p in labeled]
        total = {k:sum(r["counts"][k] for r in results) for k in results[0]["counts"]}
        initial = timed(original, factory)
        legacy = evaluate(old, factory)
        data = dict(timed=results, total=total, original=initial, legacy=legacy)
        if args.fresh:
            scores = [score_take(p, m, factory(48000)) for p, m in fresh]
            data["fresh"] = dict(takes=scores, summary=summarize(scores))
        report["variants"][name] = data
        print(name, "NEW", total, "ORIGINAL", initial["counts"],
              "OLD", {k:legacy[k] for k in ("expected", "exact", "extras")}, flush=True)
        if args.fresh:
            print("FRESH", dict(data["fresh"]["summary"]["all"]), flush=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("x", encoding="utf-8") as f:
        f.write(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
