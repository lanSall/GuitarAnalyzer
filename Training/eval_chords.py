"""Compare the template fitter and the chord model on the same strums.

    python Training\\eval_chords.py
    python Training\\eval_chords.py --folds piezo      only the own-guitar test
    python Training\\eval_chords.py --recorded         replay record_exercise.py --chords takes
    python Training\\eval_chords.py --recorded --takes 3

Folds:
- each Hugging Face guitar held out: neither method has heard that guitar (fitter templates and
  model training come from the other guitars); test strums are mixed from its clips.
- piezo: the realistic case for the monitor. Piezo takes are split in half per position; the
  fitter's piezo templates and the model's piezo strums come from one half, test strums from
  the other.
- real strums: labeled chords in labels.csv, with the saved templates and chord model.
- recorded: wav+json from record_exercise.py --chords, replayed through the live analyzer in
  chords mode. Reports found / extras / exact shape / chord name.
"""
if __name__ == "__main__" and not __package__:
    from _cli import run
    run("eval_chords")

import argparse
import collections
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from .chords import StrumMixer, frets_of, predict_shapes, score_shapes, train_chord_model
from .data import ONSET_S, ROOT, SAMPLE_RATE
from .templates import DEFAULT_PATH as TEMPLATES, build_templates
from .train_chords import DEFAULT_MODEL, add_training_args, load_notes, real_strums, report, test_strums

from guitar_hmi.analysis import DspAnalyzer
from guitar_hmi.chord_fit import ChordFitter
from guitar_hmi.model_analyzer import ModelAnalyzer, chord_name
from guitar_hmi.sources import RingBuffer

HF_FOLDS = ["hf_ele", "hf_ele_natural", "hf_eqm", "hf_eqm2"]  # the electric ones only with --include-electric
PRE_SAMPLES = int(ONSET_S * SAMPLE_RATE)
BLOCK_S = 0.016
TAIL_S = 0.8  # silence so the 250 ms chord model still runs after the last strum
DEFAULT_CHORD_DIR = ROOT / "dataset" / "chord_exercises"


def fit_all(fitter, audio):
    out = []
    for a in audio.numpy():
        fit = fitter.fit(a, PRE_SAMPLES)
        out.append(fit.frets if fit else {})
    return out


def fitter_for(rows, clips, group):
    templates = build_templates(rows, clips[[r["idx"] for r in rows]],
                                pooled_from={r["group"] for r in rows if r["group"] != "piezo"})
    fitter = ChordFitter(TEMPLATES, group=group)
    fitter.set_templates(templates.get(group, templates["pooled"])[0].T)
    return fitter


def run_fold(name, train_rows, test_rows, test_group, fitter_group, clips, args):
    train_mixer = StrumMixer(train_rows, clips, {r["group"] for r in train_rows})
    test_mixer = StrumMixer(test_rows, clips, {test_group})
    audio, truth = test_strums(test_mixer, test_group, args.test_strums, args.seed + 1)

    started = time.perf_counter()
    fitter = fitter_for(train_rows, clips, fitter_group)
    report(f"{name}: template fit", score_shapes(truth, fit_all(fitter, audio)))
    model = train_chord_model(train_mixer, train_mixer.groups, args.epochs, args.steps, args.batch_size,
                              args.lr, args.seed)
    predicted = [frets_of(t.tolist()) for t in predict_shapes(model, audio)[0]]
    report(f"{name}: chord model", score_shapes(truth, predicted))
    print(f"    ({len(truth)} test strums, {time.perf_counter() - started:.0f} s)")


def recorded_takes(folder, take_numbers=None):
    takes = []
    for meta in sorted(Path(folder).rglob("*.json")):
        info = json.loads(meta.read_text(encoding="utf-8"))
        if "chords" not in info:
            continue
        if take_numbers and info["take"] not in take_numbers:
            continue
        wav = meta.with_suffix(".wav")
        if not wav.exists():
            continue
        audio, sr = sf.read(wav, dtype="float32", always_2d=True)
        shapes = [{int(k): int(v) for k, v in s.items()} for s in info["shapes"]]
        takes.append((f"{meta.parent.name}/{meta.stem}", audio[:, 0], sr, info["chords"], shapes))
    return takes


def replay_chords(audio, sr, analyzer):
    """{string index: fret} of every tab event, in order, after chords-mode analysis."""
    ring = RingBuffer(sr)
    block = int(BLOCK_S * sr)
    audio = np.concatenate([audio, np.zeros(int(TAIL_S * sr), np.float32)])
    for i in range(0, len(audio), block):
        ring.write(audio[i:i + block])
        analyzer.process(ring)
    return [dict(note.frets) for note in analyzer.tab.notes]


def align_names(expected, found):
    """Pairs (i expected, j found or None) from an edit-distance alignment on chord names."""
    cost = np.zeros((len(expected) + 1, len(found) + 1))
    cost[:, 0] = np.arange(len(expected) + 1)
    cost[0, :] = np.arange(len(found) + 1)
    for i in range(1, len(expected) + 1):
        for j in range(1, len(found) + 1):
            cost[i, j] = min(cost[i - 1, j - 1] + (expected[i - 1] != found[j - 1]),
                             cost[i - 1, j] + 1, cost[i, j - 1] + 1)
    pairs, i, j = [], len(expected), len(found)
    while i > 0:
        if j > 0 and cost[i, j] == cost[i - 1, j - 1] + (expected[i - 1] != found[j - 1]):
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif j > 0 and cost[i, j] == cost[i, j - 1] + 1:
            j -= 1
        else:
            pairs.append((i - 1, None))
            i -= 1
    extras = len(found) - sum(j is not None for _, j in pairs)
    return pairs[::-1], extras


def make_chord_analyzer(kind, sr, string_model, chord_model):
    if kind == "dsp":
        analyzer = DspAnalyzer(sr)
    else:
        analyzer = ModelAnalyzer(sr, model_path=string_model, chord_model_path=chord_model)
    analyzer.mode = "chords"
    return analyzer


def score_recorded(takes, args):
    found = exact = named = extras = 0
    notes = 0
    for label, audio, sr, names, shapes in takes:
        analyzer = make_chord_analyzer(args.analyzer, sr, args.model, args.chord_model)
        predicted = replay_chords(audio, sr, analyzer)
        want_names = list(names)
        got_names = [chord_name(p) for p in predicted]
        pairs, n_extra = align_names(want_names, got_names)
        extras += n_extra
        mistakes = []
        for i, j in pairs:
            notes += 1
            want, want_name = shapes[i], want_names[i]
            if j is None:
                mistakes.append(f"{want_name} missed")
                continue
            found += 1
            got, got_name = predicted[j], got_names[j]
            if got == want:
                exact += 1
            if got_name == want_name:
                named += 1
            if got != want:
                mistakes.append(f"{want_name} heard as {got_name}")
        if args.verbose:
            print(f"{label}: {len(shapes)} expected, {len(predicted)} tabbed"
                  + (f"; {'; '.join(mistakes)}" if mistakes else "; all correct"))

    def pct(a, b):
        return f"{100 * a / b:5.1f}%" if b else "    -"

    print(f"\n{len(takes)} recorded takes, analyzer: {args.analyzer}"
          + (f", chord {Path(args.chord_model).name}" if args.analyzer == "model" else ""))
    print(f"{'strums':>8}  {'found':>6}  {'exact':>6}  {'name':>6}  extras")
    print(f"{notes:8d}  {pct(found, notes)}  {pct(exact, notes)}  {pct(named, notes)}  {extras}")
    print("found = one tab event lined up with an expected strum; extras = splits or ghosts; "
          "exact = every string/fret; name = library (or pitch-class) name.")


def main():
    ap = argparse.ArgumentParser(description="Compare the template fitter and the chord model")
    add_training_args(ap)
    ap.add_argument("--folds", nargs="+", help="default: every Hugging Face development guitar loaded, and piezo")
    ap.add_argument("--recorded", action="store_true",
                    help="replay record_exercise.py --chords takes through the live analyzer (skips mixed folds)")
    ap.add_argument("--dir", default=str(DEFAULT_CHORD_DIR), help="recorded chord exercises")
    ap.add_argument("--takes", type=int, nargs="+", help="only these take numbers")
    ap.add_argument("--analyzer", choices=["model", "dsp"], default="model")
    ap.add_argument("--model", default=str(ROOT / "models" / "string_model.pt"))
    ap.add_argument("--chord-model", default=str(DEFAULT_MODEL))
    ap.add_argument("--verbose", action="store_true", help="print every take's mistakes")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    if args.recorded:
        takes = recorded_takes(args.dir, args.takes)
        if not takes:
            sys.exit(f"No chord exercises in {args.dir}; record some with "
                     "python record_exercise.py --chords")
        score_recorded(takes, args)
        return

    rows, clips = load_notes(args.dataset, args.include_electric)
    groups = {r["group"] for r in rows}
    args.folds = args.folds or [g for g in HF_FOLDS if g in groups] + ["piezo"]
    print(f"{len(rows)} single-note clips; {args.epochs} epochs x {args.steps} batches of {args.batch_size} strums")
    for fold in args.folds:
        if fold == "piezo":
            seen = collections.Counter()
            half = {}
            for r in rows:
                if r["group"] == "piezo":
                    key = (r["string"], r["fret"])
                    half[r["idx"]] = seen[key] % 2
                    seen[key] += 1
            train_rows = [r for r in rows if half.get(r["idx"], 0) == 0]
            test_rows = [r for r in rows if half.get(r["idx"]) == 1]
            run_fold("piezo, other takes", train_rows, test_rows, "piezo", "piezo", clips, args)
        else:
            train_rows = [r for r in rows if r["group"] != fold]
            test_rows = [r for r in rows if r["group"] == fold]
            run_fold(f"{fold} held out", train_rows, test_rows, fold, "pooled", clips, args)

    real, real_clips = real_strums(args.dataset)
    if not real:
        print("No isolated labeled strums in labels.csv (optional: recorder Chords mode).")
    else:
        truth = [r["frets"] for r in real]
        report(f"real strums ({len(real)}): template fit",
               score_shapes(truth, fit_all(ChordFitter(TEMPLATES, group="piezo"), real_clips)))
        if DEFAULT_MODEL.exists():
            from .chords import ChordPredictor

            model = ChordPredictor(DEFAULT_MODEL).model
            predicted = [frets_of(t.tolist()) for t in predict_shapes(model, real_clips)[0]]
            report(f"real strums ({len(real)}): chord model", score_shapes(truth, predicted))

    takes = recorded_takes(args.dir, args.takes)
    if takes:
        score_recorded(takes, args)
    else:
        print(f"No recorded chord progressions in {args.dir}; "
              "python record_exercise.py --chords then eval_chords.py --recorded")


if __name__ == "__main__":
    main()
