# Conditional string research — 2026-11-26

Separate local/uncommitted experiments for the remaining same-pitch string errors.
The learned head did not transfer well to real playing and is not a launcher
model. The useful waveform-cancellation path is exposed as `cnn_plucks_v4`;
see [results, design and limitations](../context_decisions/RINGING_CANCELLATION.md).

`train.py` extracts features through the frozen shared encoder, builds balanced
ambiguous-position mixtures, trains a small conditional head and selects its
policy on a fixed whole-source-session validation set. Review/exercise audio is
excluded. Existing output models and incompatible caches are protected. Exact
input hashes, encoder identity, optimizer/schedule, random states and best weights
are saved. Default clip and feature caches are separate from original datasets.

```powershell
.\.venv\Scripts\python.exe -m experiments.string_timbre.train --out models/experiments/string_timbre_trial2.pt --cache models/experiments/string_timbre_features_v1.pt --epochs 40 --threads 2
```

An interrupted run resumes with the same arguments plus
`--resume models/experiments/string_timbre_trial2.checkpoint.pt`. Completed epochs
resume exactly; incomplete steps are replayed. Output weights and source manifests
must match their original encoder. No existing production weights are overwritten.

`screen.py` and `cancellation_screen.py` supply verified pitch/times for conditional
diagnostics. `evaluate.py` replays complete live decisions and separates timed
labels from chart alignment. `validate_cancellation.py` tests equivalent-pitch
positions using held-source mixtures. These diagnostics are not independent
generalization tests. `cancellation.py` retains the original trial implementation;
the exposed helper/policy live in `context_decisions/cancellation.py` and `phase.py`.
