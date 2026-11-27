# Repeated-note gate experiment — 2026-11-26

## Current availability

The separate `cnn_repluck` launcher/CLI preset was retired on 2026-11-26 as
superseded. Its successful local-repeat rule remains in **Experimental:
before/after-context rescue** (`cnn_context`) and **Experimental: always-listening
pluck CNN** (`cnn_plucks`). Select either current option in the launcher.
Historical results below describe the original repeat-rule experiment; its shared
implementation and offline controls are retained. No active weights were changed.

## Rule

The normal 6 dB sustained pitch-level rise check remains. When that check fails,
the new option makes an exception only when:

- The predicted pitch equals the most recently accepted note's pitch.
- That note started 80–750 ms earlier.
- The new onset has at least a 3 dB local full-band RMS attack rise.

Attack evidence uses 16 ms RMS frames: the largest frame from 16 ms before to
48 ms after onset versus the median of frames 96–16 ms before it. It tests a new
local amplitude attack instead of requiring a re-pluck to be 6 dB louder than the
previous sustained pitch. All this audio is already available by the existing
250 ms decision time. It does not add a new classification delay.

The old derivative-transient bypass (`repeat_attacks`) stays disabled. The new
option is `local_repeat=True`. Different pitches, stale notes, and close bounce
events do not qualify for this exception. No note-specific overrides or
hardcoded fingering corrections were introduced.

## Gate comparison

The study freezes the original soft-preset CNN predictions and quiet rejections,
then varies acceptance. It checks weight and fresh-source hashes before using
cached decisions. Four old take-3 exercises are included to catch the previous
low-E ghost regressions.

| Gate | Fresh exact positions / 172 | Fresh extra sequence entries | Old exact / 37 | Old extras |
|---|---:|---:|---:|---:|
| Sustained rise ≥6 dB (baseline) | 127 | 0 | 37 | 0 |
| Sustained rise ≥3 dB | 130 | 2 | 37 | 0 |
| Sustained rise ≥0 dB | 139 | 5 | 37 | 2 |
| Gate disabled | 145 | 8 | 37 | 10 |
| 6 dB plus local repeat exception | **137** | **0** | **37** | **0** |

The local exception was also replayed through the complete live analyzer code;
the production checkpoint reproduced **137/172 (79.7%)** versus baseline
127/172 (73.8%). Rapid low-E repeats improved from **3/16 to 11/16**: 6/8 normal
and 5/8 soft. It rescued 12 candidates in total, producing 10 additional exact
positions. Not every newly accepted candidate was a correctly classified note.
It did not recover all weak repeats or solve rapid changing-note sequences.

The separately trained matched checkpoint improved from 124/172 with one extra
sequence entry to 134/172 with two. These extra events included earlier off-chart
predictions; sequence alignment can expose more extras when a formerly missing
correct note is recovered. The count still represents a tradeoff, so this mode
remains an explicit experiment. Both checkpoints kept the old set at 37/37 with
zero extra sequence entries.

## Window and string-placement inspection

An offline pitch-only comparison used the same CNN weights on 250 ms and 160 ms
spectrograms. On already-aligned accepted changing-note entries, shortening did
not increase correct pitch counts. In the normal-fast open-string take, one wrong
prediction changed from B2 to B3 while the expected note was D3: it remained wrong.
Several candidate windows are separated by less than 250 ms, but these are
detector candidates, not manually verified physical attack times. Neighboring-note
interference remains possible; this probe does not establish it as the sole cause.
The 160 ms version was not enabled in the launcher. String harmonic extraction
was not shortened or retrained.

The three open-G string errors remain: string 3 fret 0 was classified as string 4
fret 5 despite correct G3 pitch. The wrong-string softmax scores were approximately
86%, 69%, and 61%. These scores are uncalibrated and do not justify forcing the
expected open string. The expected labels rely on the recorded chart; the actual
physical string was not independently verified. No targeted retraining or label
editing was performed.

## Reproduce

```powershell
.venv\Scripts\python.exe -m experiments.gate_study
.venv\Scripts\python.exe -m experiments.inspect_windows
.venv\Scripts\python.exe -m experiments.evaluate_fresh --profiles cnn_repluck --report models/experiments/repluck_20261126.json
```

Reports are gitignored: `gate_study.json`, `window_study.json`,
`repluck_20261126.json`, and `repluck_live_results.json` under `models/experiments/`.
The full replay report includes source/weight hashes; the gate study also records
the old regression input identities. Diagnostics distinguish repeat rescues.

## Limits and validation

These recordings now informed the rule and are development/regression data.
Another recording session is needed for independent validation. Scores use
pitch/order alignment and expected charts, not manually annotated attack times;
zero extra sequence entries is not proof of zero physical false detections.
Quiet rejection, missing detector candidates, wrong pitch and wrong string can
still cause omissions. The new mode does not handle simultaneous plucks or chords.

Tests cover continuous ringing rejection, local versus full-window evidence,
pitch/gap restrictions, identical offline/live rule behavior, actual delayed
inference, and launcher profile selection. Launcher layout and file playback were
checked offscreen. Native UM2 audio and physical display latency remain unverified.
