# Soft upper-string investigation — 2026-11-21

Historical study: the separate `cnn_soft` launcher/CLI preset was retired on
2026-11-26. Its useful sensitivity rules remain in `cnn_context` and `cnn_plucks`.
The old selection commands below describe the original experiment; use those
current options in the launcher. Offline probes and recorded results are retained.

## Soft single-note preset and fast-note probes

The launcher now offers **Experimental: CNN pitch + string — soft playing**.
CLI: `run_hmi.py --analyzer cnn_soft` or `run_review.py --analyzer cnn_soft`,
with the usual input arguments. This uses flux delta 1 and an attack RMS cutoff
of −72 dBFS, retaining the 6 dB predicted-pitch gate. The normal `cnn` preset
retains its previous thresholds. The soft mode is Picking-only and uses the same
weights; it does not add simultaneous-note recognition.

Run `python -m experiments.pluck_benchmark` for isolated notes at −18, −36, −48,
and −60 dBFS peaks; equal-pitch repeats at 70/120/180/300 ms; and different-pitch
transitions at 120/180/300 ms. Three source positions are used: low E, open G,
and string 1 fret 2. The benchmark compares regular, sensitive, short-localization,
repeat-transient, and soft profiles, matching each expected onset one-to-one
within 35 ms. The short-localization and repeat-transient profiles are offline
experiments; they are not enabled by `cnn_soft`.

| Synthetic cases | Regular | Soft |
|---|---:|---:|
| Isolated note positions correct | 9/12 | 10/12 |
| Repeated note positions correct | 16/24 | 17/24 |
| Different-note transitions correct | 14/18 | 14/18 |

For repeats, time-matched detector candidates rose from 22/24 to 24/24, but seven
still fail final acceptance/classification. A transient bypass for repeated pitches
accepted all 24 synthetic notes but produced four low-E ghosts on recorded replay;
it is deliberately disabled in all launcher presets. A shorter 20 ms localization
lookahead did not further improve these benchmark counts. No threshold changes
can be claimed to solve all close succession from these results.

The soft preset retains 37/37 correct positions and zero extras on the real take-3
regression set. Synthetic results reuse fixed recorded clips and scale their
amplitudes, so they do not represent new gentle finger attacks. Same-string
repeats truncate the previous clip abruptly, potentially adding artificial
transients. They help find pipeline failures but are not independent accuracy
measurements. Reports are in `models/experiments/pluck_benchmark.json` and
`soft_profile_replay.json`. Twenty regression tests passed; launcher layout and
selection were checked offscreen, not on live UM2 audio.

## Bass-overlap investigation

Run `python -m experiments.soft_plucks` from the repository root. This creates
12 synthetic bass-plus-upper-note sequences from existing recordings: low E at
0.3 seconds, then F♯4, B3, or G3 at 0.8 seconds, with upper-note peak gains of
0, -6, -12, or -18 dB relative to the normalized bass clip. Four-thread CPU
inference compares flux/rise thresholds (2/6, 1/6, 1/3 dB).

The diagnostic JSON is `models/experiments/soft_plucks.json`. Each case reports
detected upper-note candidates, the CNN pitch/string, the pitch-level rise, the
accept/reject stage, and events outside the two expected attack neighborhoods.
These neighborhoods use a 120 ms tolerance; they do not measure fine timing.

Both missed onset triggers and bass-dominated CNN predictions are reproducible.
For example, the F♯4 attack at -18 dB triggers detection but the CNN predicts E2,
which the rise gate rejects. Some soft G3 mixes have no onset at delta 2; delta 1
detects them but the CNN still predicts the bass. A lower rise gate alone does not
recover those pitches. More sensitive raw flux detection can produce more triggers
from decay/noise; many are subsequently rejected by the CNN/rise checks.

`CnnAnalyzer.diagnostics` retains the latest 256 candidate decisions and `counts`
holds stage totals, including onsets with no subsequent accepted note. Thresholds
can be overridden through its constructor for offline experiments; default live
behavior is unchanged. The new soft preset explicitly selects alternate thresholds.

These tests use existing, peak-normalized recordings and approximate linear mixing.
They are diagnostic probes, not independent accuracy measurements. They do not
prove what happened in the user's live signal. Simultaneous bass/treble pinches
also need separate treatment: this CNN path currently predicts one note per attack.
