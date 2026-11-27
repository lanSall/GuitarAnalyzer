"""Offline comparison of current DSP pitch and the existing shared CNN pitch head.

Run from the repository root: python -m experiments.compare_pitch
No training, production model writes, or changes to live detection.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Training"))
from data import ONSET_S, SAMPLE_RATE, STORE_SAMPLES, load_rows, load_audio, midi_of
from features import spectrogram
from predictor import StringPredictor
from eval_exercises import recorded_takes, replay_notes, align, check_training_overlap
from guitar_hmi.analysis import DspAnalyzer, detect_pitches, ANALYSIS_WINDOW_S, PRE_ONSET_S
from guitar_hmi.guitar import note_name


def aligned_window(audio, onset, sr=SAMPLE_RATE):
    """Fixed pre/post window, zero-padded at either recording boundary."""
    start = round((onset - ONSET_S) * sr)
    out = np.zeros(STORE_SAMPLES, np.float32)
    lo, hi = max(0, start), min(len(audio), start + STORE_SAMPLES)
    if hi > lo:
        out[lo - start:hi - start] = audio[lo:hi]
    return out


def cnn_pitch(predictor, audio):
    x = torch.as_tensor(np.asarray(audio, np.float32).copy()).reshape(1, -1)
    x = x / x.abs().max().clamp(min=1e-6)
    with torch.inference_mode():
        scores = predictor.model.pitch_head(predictor.model.embed(spectrogram(x, predictor.bank)))[0]
        probs = scores.softmax(dim=0)
        ids = probs.topk(min(3, len(probs))).indices.tolist()
    return [(predictor.board.pitches[i], float(probs[i])) for i in ids]


def comparison_counts(records):
    paired = [r for r in records if r["cnn"] is not None]
    return dict(expected=len(records), paired=len(paired),
                dsp_correct=sum(r["dsp"] == r["truth"] for r in records),
                cnn_correct=sum(r["cnn"] == r["truth"] for r in records),
                cnn_top3=sum(r["truth"] in r["cnn_top3"] for r in paired),
                cnn_fixes_dsp=sum(r["dsp"] != r["truth"] == r["cnn"] for r in paired),
                cnn_breaks_dsp=sum(r["dsp"] == r["truth"] != r["cnn"] for r in paired),
                both_wrong=sum(r["dsp"] != r["truth"] and r["cnn"] != r["truth"] for r in paired))


def describe(record):
    def label(midi):
        return note_name(midi) if midi is not None else "missed"
    return (f"{record['take']} note {record['note']}: expected {label(record['truth'])}; "
            f"DSP {label(record['dsp'])}; CNN {label(record['cnn'])}")


def compare_replay(takes, predictor):
    records, extra_records, inference_ms = [], [], []
    for name, audio, sr, expected, _ in takes:
        if sr != SAMPLE_RATE:
            raise ValueError(f"{name}: expected {SAMPLE_RATE} Hz, got {sr}")
        dsp = DspAnalyzer(sr)
        dsp.mode = "picking"
        found = replay_notes(audio, sr, dsp)
        # One shared alignment for both methods. Never independently realign CNN
        # predictions: doing so could hide regressions by matching different events.
        pairs, _ = align(expected, [position for _, position in found])
        predictions = []
        for onset, _ in found:
            started = time.perf_counter()
            predictions.append(cnn_pitch(predictor, aligned_window(audio, onset, sr)))
            inference_ms.append((time.perf_counter() - started) * 1000)
        used = set()
        for i, j in pairs:
            ranked = predictions[j] if j is not None else []
            if j is not None:
                used.add(j)
            records.append(dict(take=name, note=i + 1, truth=midi_of(*expected[i]),
                                position=list(expected[i]), onset=found[j][0] if j is not None else None,
                                dsp=midi_of(*found[j][1]) if j is not None else None,
                                cnn=ranked[0][0] if ranked else None,
                                cnn_confidence=ranked[0][1] if ranked else None,
                                cnn_top3=[p for p, _ in ranked]))
        for j, (onset, pos) in enumerate(found):
            if j not in used:
                extra_records.append(dict(take=name, onset=onset, dsp=midi_of(*pos),
                                          cnn=predictions[j][0][0]))
    return dict(counts=comparison_counts(records), records=records, extras=extra_records,
                cnn_inference_ms_mean=float(np.mean(inference_ms)) if inference_ms else None,
                cnn_inference_ms_max=max(inference_ms, default=None))


def compare_clips(rows, predictor):
    records = []
    start = round((ONSET_S - PRE_ONSET_S) * SAMPLE_RATE)
    length = round(ANALYSIS_WINDOW_S * SAMPLE_RATE)
    for row in rows:
        audio = load_audio(row).numpy()
        dsp = detect_pitches(audio[start:start + length], SAMPLE_RATE)
        ranked = cnn_pitch(predictor, audio)
        records.append(dict(take=row["file"], note=1, truth=midi_of(row["string"], row["fret"]),
                            dsp=dsp[0] if dsp else None, cnn=ranked[0][0],
                            cnn_top3=[p for p, _ in ranked]))
    return dict(counts=comparison_counts(records), records=records)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", type=Path, nargs="+", default=[ROOT / "models" / "string_model.pt"])
    ap.add_argument("--dir", type=Path, default=ROOT / "dataset" / "exercises")
    ap.add_argument("--clips", type=Path, default=ROOT / "dataset_ringing")
    ap.add_argument("--takes", type=int, nargs="+", default=[3])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--report", type=Path, default=ROOT / "models" / "experiments" / "pitch_comparison.json")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    takes = recorded_takes(args.dir, args.takes)
    if not takes:
        ap.error("No recordings for the selected takes")
    rows = [r for r in load_rows(args.clips)
            if r.get("exercise") and int(r.get("take") or 0) in args.takes]
    results = {}
    for path in args.models:
        print(f"\nModel: {path}", flush=True)
        check_training_overlap(path, [t[0] for t in takes])
        predictor = StringPredictor(path)
        replay = compare_replay(takes, predictor)
        clips = compare_clips(rows, predictor)
        results[str(path)] = dict(replay=replay, extracted_clips=clips)
        print("Recorded replay:", replay["counts"], "extras:", len(replay["extras"]), flush=True)
        print("Extracted clips:", clips["counts"], flush=True)
        for record in replay["records"]:
            if record["dsp"] != record["truth"] or record["cnn"] != record["truth"]:
                print("  " + describe(record), flush=True)
    report = dict(takes=args.takes, results=results, methodology={
        "replay": "DSP picking event times; one DSP pitch-based alignment shared by both methods. CNN cannot recover missing onsets.",
        "clips": "DSP top candidate on 100 ms raw attack versus CNN 250 ms spectrogram; no ringing subtraction in standalone DSP clip check.",
        "selection_bias": "Extracted clips retain notes previously recognized at correct pitch by DSP. Recordings are previously used development exercises.",
        "latency": "CNN needs 250 ms post-onset; DSP uses 95 ms post-onset. Reported CNN timing is offline compute only, not live latency."})
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.report}")


if __name__ == "__main__":
    main()
