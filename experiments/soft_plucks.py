"""Diagnose soft upper notes over bass using synthetic mixes of existing recordings."""
import argparse
import json

import numpy as np
import soundfile as sf
import torch

from .cnn_analyzer import CnnAnalyzer, ROOT
from Training.data import load_rows
from guitar_hmi.sources import RingBuffer


def mixes():
    rows = load_rows(ROOT / "dataset")
    def note(string, fret):
        row = next(r for r in rows if r["string"] == string and r["fret"] == fret)
        x, sr = sf.read(row["path"], dtype="float32", always_2d=True)
        if sr != 48000:
            raise ValueError("Expected 48 kHz clips")
        x = x.mean(axis=1)[round(float(row["onset_s"]) * sr):]
        return x / (np.max(abs(x)) + 1e-9) * .2
    bass = note(6, 0)
    for string, fret in [(1, 2), (2, 0), (3, 0)]:
        upper = note(string, fret)
        for db in [0, -6, -12, -18]:
            audio = np.zeros(144000, np.float32)
            for onset, values in [(.3, bass), (.8, upper * 10 ** (db / 20))]:
                start = round(onset * 48000)
                n = min(len(values), len(audio) - start)
                audio[start:start + n] += values[:n]
            yield string, fret, db, audio


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--report", default=str(ROOT / "models/experiments/soft_plucks.json"))
    args = ap.parse_args()
    torch.set_num_threads(4)
    results = []
    for string, fret, db, audio in mixes():
        for delta, rise in [(2, 6), (1, 6), (1, 3)]:
            analyzer = CnnAnalyzer(48000, onset_delta=delta, min_rise_db=rise)
            ring = RingBuffer(48000)
            for i in range(0, len(audio), 768):
                ring.write(audio[i:i + 768])
                analyzer.process(ring)
            candidates = [d for d in analyzer.diagnostics if abs(d["time"] - .8) < .12]
            correct = any(abs(n.time - .8) < .12 and n.frets == {6 - string: fret}
                          for n in analyzer.tab.notes)
            outside = [n.time for n in analyzer.tab.notes
                       if min(abs(n.time - .3), abs(n.time - .8)) >= .12]
            record = dict(string=string, fret=fret, relative_db=db, delta=delta, rise=rise,
                          upper_correct=correct, diagnostics=candidates, outside_events=outside,
                          counts=dict(analyzer.counts))
            results.append(record)
            print({k: v for k, v in record.items() if k not in ("counts",)}, flush=True)
    from pathlib import Path
    path = Path(args.report)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
