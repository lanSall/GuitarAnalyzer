# Ringing cancellation — 2026-11-26

V4 is retained as **Benchmark: pluck CNN + ringing cancellation (v4)**
(`cnn_plucks_v4`) after the November 28 promotion of main v6. Its decision policy
and three checkpoints remain unchanged. Main v6 inherits this conditional string
review and adds attack selection/early pitch; both retain the 250 ms post-attack
audio requirement. The results below document v4's original study.

## What it fixes

V3 still put two open D3 attacks on A-string fret5 and an open G3 attack on
D-string fret5. A lower ringing string can contribute partials at the new note's
pitch, making its timbre resemble a thicker string. Subtracting magnitudes
does not account for the phase of that old vibration.

V4 estimates a waveform for stable ringing from **only the 170 ms before the
attack**, then subtracts its predicted continuation in a separate inference view.
It fits up to 24 partials below 7 kHz, refines their frequencies from phase change
between the two history halves, and extrapolates bounded decays. This is an
approximation to ringing, not complete physical string separation.

This additional string review runs after v3's attack/pitch decisions:

- The pitch must have multiple supported string/fret positions.
- Keep raw string scores at or above 0.95.
- Preserve string corrections that v3 has already made.
- Require the estimated background to explain at least 95% of pre-attack energy.
- A disagreeing string from the cleaned waveform needs score at least 0.55.
- Use the existing trained string head and its allowed-position mask at the
  **same accepted pitch**. Failed fits keep the previous result.

Those scores are uncalibrated model outputs. Thresholds were chosen using
development diagnostics and synthetic stress tests. They are not an independently
validated confidence guarantee. No rule encodes G patterns, particular pitches,
open-string preferences or recording names.

The original waveform, recorded files, played audio and annotations are untouched.
The cleaned view is used only to reconsider an accepted note's string/fret.
It cannot introduce an attack, reject an existing event or change pitch.
Metadata records the cancellation settings and all three checkpoint hashes.
Review's label suggestions use the selected version and still need human checks.

## Full replay results

Five unique frozen recordings contain 70 verified attacks. Pairing is by time
only, within ±50 ms. Original archived labels, the three confirmed G patterns
and the user-corrected 18:54 G take are the same inputs used for v3.

| Take | v3 correct string/fret | v4 correct string/fret | v4 extras |
|---|---:|---:|---:|
| Archived original | 14/14 | 14/14 | 0 |
| Melody2 | 14/14 | 14/14 | 0 |
| Melody3 | 12/14 | 14/14 | 0 |
| Melody4 | 14/14 | 14/14 | 0 |
| Corrected18:54 G take | 13/14 | 14/14 | 1 |
| **Total** | **67/70** | **70/70** | **1** |

All three remaining placement mistakes are corrected. There are still 71 outputs
for 70 labels: the 4.125 s extra in the corrected G take remains counted. No
annotation was changed or re-added to make the score perfect. This is perfect
placement on the 70 labeled attacks, not a claim of zero false detections.

| Separate chart-aligned suite | v3 exact | v4 exact | v3 / v4 extra entries |
|---|---:|---:|---:|
| Twenty development exercise recordings | 154/172 | 155/172 | 6 / 6 |
| Four older regression recordings | 37/37 | 37/37 | 0 / 0 |

The broader improvement corrects an open G3 in a C-arpeggio take. Output attack
times and pitches are unchanged in all three suites; only three timed-set and
one broader-set positions change. Chart alignment is not an independently timed
false-detection measure. Mostly same-session G patterns and model-assisted
label times limit generalization. The unresolved19:08 annotations and duplicate
19:11 audio remain excluded. No review/exercise recording trained an optimizer.

## Stress tests and rejected alternatives

On 512 fixed synthetic mixtures from 108 held-session isolated source clips,
v3's conditional string policy chose 410 correctly. The final protected policy
chooses 427: 22 fixes and 5 damaged previously correct choices. This is better
overall, but clearly not universally correct. All 12 ambiguous positions were
sampled, including fretted alternatives; the method does not just prefer open
strings. The old encoder's training provenance is incomplete, so this is
source-held synthetic development testing, not an independent full-model test.

| Conditional policy | Correct /512 | Fixes | Damaged correct choices |
|---|---:|---:|---:|
| V3 | 410 | — | — |
| Unprotected full cancellation, score≥0.55 | 422 | 28 | 16 |
| Cancellation, score≥0.60 | 423 | 26 | 13 |
| Cancellation, score≥0.75 | 420 | 13 | 3 |
| Cancellation, score≥0.85 | 415 | 5 | 0 |
| Weak-view agreement alternative | 421 | 25 | 14 |
| **Fit-quality gate + preserve v3 corrections** | **427** | **22** | **5** |

Stricter score floors recovered fewer real errors:0.60 gave 69/70 timed positions,
0.75 gave 68/70. Agreement between 80% and 100% waveform cancellation retained70/70
but lost the broader correction. The selected policy uses a simple 95% background
fit gate and preserves prior corrections instead. These are development choices;
a different recording session is needed to test their transfer.

A separate 215,430-parameter pitch-conditioned string head was trained using649
original isolated source clips, with 108 from session `20261117_123244` held out
and disjoint hashes. Its frozen encoder inputs combine raw/residual/early views,
harmonic changes and pitch. 4,096 training mixtures and 1,024 fixed validation
mixtures were cached; the best validation policy reached 914/1,024 versus 824 for
the v3 string policy. Nevertheless, full real replay regressed to 53/70 positions,
34/37 older positions and 148/172 broader positions. It was **not promoted** and
its extra weights are not loaded by v4. Its trainer/checkpoints remain separate
research artifacts, with tested exact resume and encoder-identity checks.

## Verification and timing

All 142 tests passed. Ten new tests cover history-only fitting, suppression of a
known old waveform while preserving an added attack, waveform immutability,
invalid inputs, accepted/pitch invariants, prior-correction preservation, weak
evidence, fit failure, factory separation/three unchanged weights, exact head
checkpoint resume and encoder compatibility. Existing launcher/review/suggestion
tests include v4.

The final public factory reproduced70/70 and 155/172. Launcher/Picking routing
and complete corrected-G playback were inspected offscreen, without microphone
or speakers; UI metadata scored14/14 labels plus the known extra. Saved metadata
and both CLIs include v4. Native UM2 playback/input timing was not retested.

The audio-time requirement remains250 ms. Mean decision delay in 16 ms replay
blocks is 255–258 ms, maximum265 ms. Offline processing on this machine took
0.95–1.24 seconds per 10.5–13.4-second timed take, using the normal NumPy thread
configuration. Cancellation adds computation; these figures exclude physical
hardware/UI latency and do not promise a fixed end-to-end delay.

## Where accuracy is still lacking

The wider chart suite still has 15 unmatched expected notes and 2 aligned wrong
pitches, with 6 extra sequence entries. Its correctly identified pitches now
have correct positions. The weakest case remains normal-fast open-string
changes (4/11), followed by fast C arpeggios (6/8 normal and soft). Rapid low-E
and soft rapid G repeats also have misses. These are chart-based findings;
actual timed labels are needed before treating them as physical event counts.

The next development priority is attack/pitch evidence during fast transitions:
which new pitch belongs to each attack, whether the 250 ms window includes the
next note, and whether quiet candidates are missed or rejected. Another G-only
string rule would not address those errors. Further real training should include
varied notes and equivalent-pitch fingerings, with a new session reserved from
both training and policy selection.

## Artifacts and reproduction

The following historical command requires restoring the
[archived conditional-string source](../string_timbre/README.md) into a separate
checkout. Current v4/v6 benchmark comparisons do not need it. Use a new report name:

```powershell
.\.venv\Scripts\python.exe -m experiments.string_timbre.evaluate --variants baseline selected --fresh --report models/experiments/ringing_cancellation_recheck.json
```

Gitignored under `models/experiments/`:

- `ringing_cancellation_final_v1.json`: public factory, complete scores/diagnostics,
  source/model/code identities and actual selected settings.
- `string_review_results_v1.json`, `string_review_stable_v1.json`,
  `string_separation_protected_v1.json`: full trial comparisons.
- `string_cancellation_synthetic_v3.json`: final stress-test evidence; earlier
  revisions remain preserved. `string_cancellation_screen_v1.json` supplies
  true pitch/times and is only a classification diagnostic.
- `string_timbre_v1*`, `string_timbre_features_v1.pt`: rejected research head,
  completed-epoch checkpoint, source manifests and feature cache.
- `string_review_sources_v1.zip`: pre-promotion trial sources;
  `ringing_cancellation_sources_v1.zip`: final code/documentation snapshot.
- `ringing_cancellation_tests_v1.log`, `ringing_cancellation_ui_validation_v1.json`,
  `ringing_cancellation_validation_v1.json`: checks and integrity evidence.

Nothing was committed, pushed or published. Existing recordings, labels,
checkpoints and settings were preserved; verification used frozen inputs and
temporary UI preferences.
