"""Compare existing CNN pitch predictions on 250/160 ms windows without retraining."""
import json
from pathlib import Path
import hashlib

import soundfile as sf
import torch

from .cnn_analyzer import ROOT
from .compare_pitch import aligned_window
from Training.features import spectrogram
from Training.predictor import StringPredictor
from Training.data import midi_of


def main():
    torch.set_num_threads(4)
    report = json.loads((ROOT / "models/experiments/gate_study.json").read_text())
    predictor = StringPredictor(report["model"])
    if report["sha256"] != hashlib.sha256(Path(report["model"]).read_bytes()).hexdigest():
        raise ValueError("Checkpoint differs from gate study")
    output = []
    for take in report["cases"]:
        if take["suite"] != "fresh" or take["exercise"].startswith("repeat_"):
            continue
        audio, sr = sf.read(take["file"], dtype="float32")
        candidates = take["diagnostics"]
        details = []
        for k, d in enumerate(candidates):
            if d["stage"] == "quiet":
                continue
            clip = aligned_window(audio, d["time"], sr)
            tensor = torch.from_numpy(clip).reshape(1, -1)
            tensor = tensor / tensor.abs().max().clamp(min=1e-6)
            predictions = {}
            for seconds in [.25, .16]:
                length = round((.1 + seconds) * sr)
                with torch.inference_mode():
                    scores = predictor.model.pitch_head(predictor.model.embed(spectrogram(tensor[:, :length], predictor.bank)))
                    values, ids = scores.softmax(dim=1)[0].topk(3)
                predictions[str(seconds)] = [dict(midi=predictor.board.pitches[i], score=float(v))
                                              for v, i in zip(values.tolist(), ids.tolist())]
            details.append(dict(onset=d["time"], stage=d["stage"], rise_db=d["rise_db"],
                                position=[d["string"], d["fret"]], predictions=predictions,
                                next_candidate_gap=(candidates[k+1]["time"]-d["time"])
                                if k+1 < len(candidates) else None))
        changed = sum(d["predictions"]["0.25"][0]["midi"] != d["predictions"]["0.16"][0]["midi"] for d in details)
        matched = {n["onset"]: n for n in take["records"] if n["onset"] is not None}
        summary = {"matched_entries": len(matched), "pitch_correct_250ms": 0, "pitch_correct_160ms": 0,
                   "candidates_with_next_within_250ms": sum(d["next_candidate_gap"] is not None
                    and d["next_candidate_gap"] < .25 for d in details)}
        strings = []
        for d in details:
            if d["onset"] in matched:
                record = matched[d["onset"]]
                truth = midi_of(*record["expected"])
                summary["pitch_correct_250ms"] += d["predictions"]["0.25"][0]["midi"] == truth
                summary["pitch_correct_160ms"] += d["predictions"]["0.16"][0]["midi"] == truth
                if record["pitch_ok"] and not record["exact"]:
                    strings.append(dict(onset=d["onset"], expected=record["expected"],
                                        predicted=record["found"], probabilities=predictor.string_probs(
                                            aligned_window(audio, d["onset"], sr), truth)))
        print(take["exercise"], take["condition"], "candidates", len(details), "changed", changed, flush=True)
        output.append(dict(file=take["file"], exercise=take["exercise"], condition=take["condition"],
                           summary=summary, string_errors=strings, records=take["records"], details=details))
    (ROOT / "models/experiments/window_study.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
