# Experimental CNN pitch and string in the launcher

The original `cnn` launcher/CLI preset was retired on 2026-11-26, together
with the later `cnn_soft` and `cnn_repluck` intermediate presets. Select
**Experimental: before/after-context rescue** or **Experimental: always-listening
pluck CNN** for current live/review use. Saved preferences migrate to context.
The shared `CnnAnalyzer` implementation remains: it is a dependency of those
current analyzers and an offline baseline, not an unused model.

The historical baseline uses `models/string_model.pt` without changing weights.
DSP spectral flux finds the pluck; the model hears 100 ms before and 250 ms after
it, predicts pitch, then chooses a permitted string. It emits one position per
onset without provisional DSP placement/fingering. Its 6 dB predicted-pitch rise
check rejects unchanged ringing notes. Chords and simultaneous pinches are out
of scope. The newer modes retain this implementation and add soft/repeat checks,
context rescue and, for `cnn_plucks`, continuous neural attack detection.

The offline replay below remains available and now defaults only to the active
shared checkpoint. The separate `shared_matched.pt` comparison weights were
removed with the unsuccessful pitch specialists. The results below document the
original two-checkpoint study, not a fresh independent evaluation.

## Full pipeline results — 2026-11-20

Run the repeatable offline replay:

```powershell
.venv\Scripts\python.exe -m experiments.evaluate_cnn_live
```

The production model and separately trained shared baseline both produced:

| Picking pipeline, take 3 (37 notes) | Detected expected notes | Correct pitch and position | Extras |
|---|---:|---:|---:|
| Original DSP pitch + trained string/fingering | 37/37 | 34/37 | 0 |
| Experimental CNN pitch + string | 37/37 | 37/37 | 0 |

The initial CNN implementation added one low E event at 4.909 seconds in the
open-strings exercise. Its pitch level fell approximately 0.5 dB across the onset;
reusing the existing rise check rejected it without losing expected notes on this
set. This change was developed against take 3, so the final score is a development
regression result, not an untouched test-set result.

Experimental results appeared approximately 258 ms after the estimated onset on
average, maximum 264 ms, in 16 ms replay blocks. These timestamps exclude hardware
input/output buffering and are not measurements of native UI display latency.
All queued decisions are drained using appended silence at the end of each take.

The production model's training provenance is unknown; the separate baseline
manifest excludes the scored source takes. The same development recordings have
been inspected repeatedly. New recordings with fingers/pick, soft attacks, same
pitch on alternate strings, fast picking, and ringing strings are the next useful
validation. No model weights were changed for this integration.

Machine-readable details: `models/experiments/cnn_live_results.json`. Tests cover
launcher migration/persistence, forced Picking, model routing, missing models,
delayed inference without DSP pitch assignment, and rejection of unchanged ringing
pitches. Launcher and file monitor were exercised offscreen; actual live UM2 input
and native display timing remain unverified.
