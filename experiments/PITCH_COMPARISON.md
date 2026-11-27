# DSP versus existing shared-model pitch head

Offline experiment, 2026-11-20. Production inference and model files are unchanged.
Run from the project root:

```powershell
.venv\Scripts\python.exe -m experiments.compare_pitch
```

The script now defaults to `models/string_model.pt`. The separately trained
`models/experiments/shared_matched.pt` was deleted during the November 26 dead-end
cleanup. Results below retain the historical two-model comparison. Use
`--models PATH ...` for other available checkpoints.
Results, including every expected note, disagreements, top-three CNN candidates,
confidence, extra events, and offline inference timing, are written to
`models/experiments/pitch_comparison.json` (gitignored).

## Recorded replay results

Four take-3 exercises, 37 expected notes. Both models gave the same results:

| Method | Correct pitch | Missed events | Extra events |
|---|---:|---:|---:|
| Current DSP picking pipeline | 34/37 (91.9%) | 0 | 0 |
| Existing CNN pitch head at those same event times | 37/37 (100%) | 0 | 0 |

| Played | DSP | CNN |
|---|---|---|
| F♯4, string 1 fret 2 | F♯2 | F♯4 |
| G3, string 3 open | G2 | G3 |
| E2, string 6 open | D♯3 | E2 |

The CNN corrected three DSP errors and introduced no pitch regressions on these
recordings. Both methods share the DSP event times and one DSP-based sequence
alignment; the CNN results are never realigned separately to improve their score.
The script cannot recover plucks DSP failed to detect. String/fret classification
is not part of this comparison.

## Extracted clips

On 66 aligned take-3 clips, the standalone DSP attack check got 56/66 pitches
correct and the CNN got 66/66 with either checkpoint. This DSP check uses the
first 100 ms attack without the live pipeline's pre-onset ringing subtraction;
its score should not be substituted for the full replay score above. Extracted
clips were selected by an earlier DSP success check, making them a biased subset.

## Interpretation and limitations

The production checkpoint lacks provenance, so its results are unverified
regression scores. The matched checkpoint's saved training manifest excludes
these source takes; the overlap check passed. These recordings have nevertheless
been used repeatedly during project development. Fresh recordings are needed
before claiming generalization.

DSP currently uses approximately 95 ms after onset for its pitch window; the CNN
uses 250 ms. Reported CNN timing is feature extraction plus inference on CPU with
four threads, not complete live latency. No neural onset detector, hybrid rule,
or live CNN pitch path was introduced. Confidence values are softmax scores,
not calibrated probabilities of correctness. The head predicts only pitches
represented in its training fretboard.

Three regression tests verify boundary padding, separate counts for fixes and
regressions, and preservation of shared event alignment. All passed, as did
`git diff --check`. This offline experiment requires no UI or audio hardware.
