"""Replay manually verified single-note attacks; pair by time, never by pitch/order."""
import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from guitar_hmi.annotations import load_labels, match_times
from guitar_hmi.analyzer_options import ANALYZERS, DEFAULT_ANALYZER, describe_analyzer, make_analyzer
from guitar_hmi.guitar import OPEN_MIDI
from guitar_hmi.review_files import REVIEW_DIR
from guitar_hmi.sources import RingBuffer
from guitar_hmi.records import TimedPrediction


def score_labels(labels: dict[str, Any], predictions: list[TimedPrediction],
                 tolerance_s: float = .05) -> dict[str, Any]:
    sr = labels["sample_rate"]
    truth = labels["events"]
    pairs, extras = match_times([e["sample"] / sr for e in truth],
                                [p["time_s"] for p in predictions], tolerance_s)
    records = []
    for i, j in pairs:
        expected = truth[i]
        got = predictions[j] if j is not None else None
        target = dict(string=expected["string"], fret=expected["fret"])
        midi = OPEN_MIDI[6 - expected["string"]] + expected["fret"]
        pitch_ok = got is not None and any(OPEN_MIDI[6-p["string"]]+p["fret"] == midi for p in got["positions"])
        exact = got is not None and got["positions"] == [target]
        records.append(dict(expected_time_s=expected["sample"] / sr, expected=target,
            predicted=got, timing_error_ms=(got["time_s"]-expected["sample"]/sr)*1000 if got else None,
            pitch_ok=pitch_ok, exact=exact))
    matched = sum(j is not None for _, j in pairs)
    pitch = sum(r["pitch_ok"] for r in records)
    exact = sum(r["exact"] for r in records)
    counts = dict(expected=len(truth), predicted=len(predictions), timing_matched=matched,
                  missed=len(truth)-matched, extra=len(extras), pitch_correct=pitch,
                  position_correct=exact, correct_pitch_wrong_position=pitch-exact,
                  matched_wrong_pitch=matched-pitch)
    return dict(counts=counts, records=records, extra_predictions=[predictions[k] for k in extras])


def rates(counts, duration_s):
    def ratio(a, b):
        return a / b if b else None
    return dict(onset_precision=ratio(counts["timing_matched"], counts["predicted"]),
                onset_recall=ratio(counts["timing_matched"], counts["expected"]),
                position_precision=ratio(counts["position_correct"], counts["predicted"]),
                position_recall=ratio(counts["position_correct"], counts["expected"]),
                pitch_accuracy_on_matched=ratio(counts["pitch_correct"], counts["timing_matched"]),
                position_accuracy_given_correct_pitch=ratio(counts["position_correct"], counts["pitch_correct"]),
                extra_per_minute=ratio(counts["extra"]*60, duration_s))


def replay_audio(audio, sr, labels, profile, tolerance_s=.05, *, on_tick=None):
    """Score final tab entries, after revisions, using the same streaming path."""
    analyzer = make_analyzer(profile, sr, chords="dsp")
    analyzer.mode = "picking"
    identity = describe_analyzer(analyzer, profile, chords="dsp")
    ring = RingBuffer(sr)
    padded = np.r_[audio, np.zeros(round(.6*sr), np.float32)]
    started = time.perf_counter()
    latencies = []
    for i in range(0, len(padded), round(.016*sr)):
        if on_tick is not None:
            on_tick(min(i, len(audio)), len(audio))
        ring.write(padded[i:i+round(.016*sr)])
        frame = analyzer.process(ring)
        latencies += [(e.detected_at-e.time)*1000 for e in frame.events if e.frets]
    wall = time.perf_counter() - started
    predictions = [dict(time_s=float(n.time), positions=[dict(string=6-int(i), fret=int(f))
        for i, f in sorted(n.frets.items())]) for n in sorted(analyzer.tab.notes, key=lambda n:n.time)]
    scored = score_labels(labels, predictions, tolerance_s)
    return dict(scored, analyzer=identity,
                duration_s=len(audio)/sr, rates=rates(scored["counts"], len(audio)/sr),
                detector_counts=dict(getattr(analyzer, "counts", {})),
                diagnostics=list(getattr(analyzer, "diagnostics", [])),
                processing_s=wall, processing_to_audio_ratio=wall/(len(audio)/sr),
                audio_decision_delay_count=len(latencies),
                audio_decision_delay_ms_mean=float(np.mean(latencies)) if latencies else None,
                audio_decision_delay_ms_max=max(latencies, default=None))


def replay(audio_path, labels, profile, tolerance_s, *, on_tick=None):
    audio, sr = sf.read(audio_path, dtype="float32")
    return dict(replay_audio(audio, sr, labels, profile, tolerance_s, on_tick=on_tick),
                file=str(audio_path.resolve()),
                waveform_sha256=labels["waveform_sha256"],
                annotation_sha256=hashlib.sha256((audio_path.parent/"annotations.json").read_bytes()).hexdigest(),
                annotation_method=labels.get("annotation_method", "manual_waveform_and_listening"),
                suggestion_runs=labels.get("suggestion_runs", []))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", type=Path, default=REVIEW_DIR)
    ap.add_argument("--profiles", choices=list(ANALYZERS), nargs="+", default=[DEFAULT_ANALYZER])
    ap.add_argument("--partition", choices=["development", "holdout"], default="development")
    ap.add_argument("--tolerance-ms", type=float, default=50)
    ap.add_argument("--report", type=Path,
        default=Path("models/experiments/annotated_baseline.json"))
    args = ap.parse_args()
    if args.report.exists():
        ap.error("That report already exists; use a new --report name to preserve the previous baseline")
    if not 0 < args.tolerance_ms <= 250:
        ap.error("Use a tolerance above 0 and at most 250 ms")
    takes, drafts, other_partition = [], [], []
    try:
        for path in sorted(args.dir.rglob("annotations.json")):
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and raw.get("partition", "development") != args.partition:
                other_partition.append(str(path))
                continue
            if isinstance(raw, dict) and raw.get("status") == "draft":
                drafts.append(str(path))
                continue
            audio_path = path.parent/"audio.wav"
            takes.append((audio_path, load_labels(audio_path, require_verified=True)))
    except (ValueError, OSError, RuntimeError) as exc:
        ap.error(str(exc))
    if not takes:
        ap.error("No verified labels yet. Open Review / record audio → Label actual plucks, check a take and save its labels.")
    results = {}
    try:
        for profile in args.profiles:
            scores = [replay(path, labels, profile, args.tolerance_ms/1000) for path, labels in takes]
            counts = {key:sum(s["counts"][key] for s in scores) for key in scores[0]["counts"]}
            duration = sum(s["duration_s"] for s in scores)
            results[profile] = dict(counts=counts, rates=rates(counts, duration), takes=scores)
            print(profile, json.dumps(counts), flush=True)
    except (ValueError, OSError, RuntimeError) as exc:
        ap.error(str(exc))
    root = Path(__file__).resolve().parents[1]
    code_files = {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
        for directory in ("guitar_hmi", "Training", "experiments") for p in sorted((root/directory).rglob("*.py"))}
    report = dict(format="guitar-timed-evaluation-v1", tolerance_ms=args.tolerance_ms,
        partition=args.partition, skipped_drafts=drafts, skipped_other_partition=other_partition,
        code_files=code_files, profiles=results,
        limitations="Development benchmark. Human labels require actual listening/inspection, not just intended charts. "
            "Matching uses onset time only, not pitch. Closely spaced events can remain ambiguous within tolerance. "
            "Decision delay is audio time, not microphone/UI latency. Processing ratio excludes model loading. "
            "Partition is a user declaration; source/training history still requires review before independent claims. "
            "These files are not automatically training data.")
    report["limitations"] += " Model-assisted labels require human correction and can retain suggestion bias; annotation method and suggestion model identities are recorded per take."
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("x", encoding="utf-8") as output:
        output.write(json.dumps(report, indent=2)+"\n")
    print("Saved", args.report)


if __name__ == "__main__":
    main()
