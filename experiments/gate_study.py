"""Offline gate ablation using frozen CNN decisions and explicit recording sources."""
import argparse
import hashlib
import json
from pathlib import Path

import soundfile as sf
import torch

from .cnn_analyzer import ROOT, CnnAnalyzer
from .evaluate_fresh import score_take
from .attack_gate import attack_evidence, validate_repeat
from Training.eval_exercises import align
from Training.data import midi_of


def rescore(take, threshold):
    candidates = [d for d in take["diagnostics"] if d["stage"] != "quiet"
                  and (threshold is None or d["rise_db"] >= threshold)]
    found = [(d["string"], d["fret"]) for d in candidates]
    truth = [tuple(r["expected"]) for r in take["records"]]
    pairs, extras = align(truth, found)
    return dict(expected=len(truth), exact=sum(j is not None and found[j] == truth[i] for i, j in pairs),
                pitch=sum(j is not None and midi_of(*found[j]) == midi_of(*truth[i]) for i, j in pairs),
                extras=extras, accepted=len(found))


def rescore_local(take):
    candidates = []
    for d in take["diagnostics"]:
        if d["stage"] == "quiet":
            continue
        previous = candidates[-1] if candidates else None
        if d["rise_db"] >= 6 or (previous and validate_repeat(
                d["midi"], previous["midi"], d["time"] - previous["time"], d["local_rms_rise_db"])):
            candidates.append(d)
    copy = dict(take, diagnostics=candidates)
    return rescore(copy, None)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--report", type=Path, default=ROOT / "models/experiments/gate_study.json")
    args = ap.parse_args()
    torch.set_num_threads(4)
    fresh = json.loads((ROOT / "models/experiments/fresh_20261126.json").read_text())
    model = ROOT / "models/string_model.pt"
    frozen = fresh["models"][str(model)]
    if frozen["sha256"] != hashlib.sha256(model.read_bytes()).hexdigest():
        raise ValueError("Weights changed since frozen baseline; rerun fresh evaluation")
    takes = frozen["profiles"]["cnn_soft"]["takes"]
    cases = [{**t, "suite": "fresh"} for t in takes]
    folder = ROOT / "dataset/exercises/20261116_210743"
    for p in sorted(folder.glob("*_t3.json")):
        info = json.loads(p.read_text())
        info["condition"] = "legacy"
        t = score_take(p, info, CnnAnalyzer(48000, onset_delta=1, min_attack_db=-72))
        cases.append(dict(t, suite="legacy"))
    for take in cases:
        hashes = {str(Path(item["json"]).with_suffix(".wav").resolve()): item["sha256"]
                  for item in fresh["inputs"]}
        expected_hash = hashes.get(str(Path(take["file"]).resolve()))
        if expected_hash and hashlib.sha256(Path(take["file"]).read_bytes()).hexdigest() != expected_hash:
            raise ValueError(f"Recording changed since frozen baseline: {take['file']}")
        audio, sr = sf.read(take["file"], dtype="float32")
        for d in take["diagnostics"]:
            d.update(attack_evidence(audio, sr, d["time"]))
    report = dict(model=str(model), sha256=frozen["sha256"], cases=cases, ablation={},
                  inputs=[dict(file=t["file"], sha256=hashlib.sha256(Path(t["file"]).read_bytes()).hexdigest())
                          for t in cases])
    for threshold in [6, 3, 0, None]:
        key = str(threshold) if threshold is not None else "disabled"
        summary = {}
        for take in cases:
            group = take["suite"]
            result = rescore(take, threshold)
            target = summary.setdefault(group, dict(expected=0, exact=0, pitch=0, extras=0, accepted=0))
            for k, v in result.items():
                target[k] += v
        report["ablation"][key] = summary
        print(key, summary, flush=True)
    local = {}
    for take in cases:
        values = local.setdefault(take["suite"], dict(expected=0, exact=0, pitch=0, extras=0, accepted=0))
        for k, v in rescore_local(take).items():
            values[k] += v
    report["ablation"]["local_repeat"] = local
    print("local_repeat", local, flush=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
