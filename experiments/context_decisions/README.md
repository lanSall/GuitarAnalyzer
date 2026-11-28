# Selective context decisions — experimental, 2026-11-26

Main v6 (`cnn_plucks_v6`) is the current default as of November 28. This page
documents the retained v2 comparison and its original measurements.

Newer opt-in `cnn_plucks_v3` adds spectral/context agreement and an earlier
string view. V2 remains unchanged. See [the follow-up study and wider options](PITCH_AGREEMENT.md).

Restart the launcher and choose **Experimental: pluck CNN + context decisions**.
CLI key: `cnn_plucks_v2`. The original `cnn_plucks` choice remains available for
comparison, with the same defaults and checkpoints. This change improves decisions
using the existing networks; no model weights were retrained or replaced.

```powershell
.\.venv\Scripts\python.exe run_review.py --file "review_recordings\20261126_173246_Melody2_015cce9c\audio.wav" --analyzer cnn_plucks_v2
.\.venv\Scripts\python.exe run_hmi.py --source live --device "USB Audio CODEC" --channel 1 --analyzer cnn_plucks_v2
```

Use the working UM2 endpoint/channel. The new choice is Picking-only and still
uses 250 ms of post-attack audio. Review's **Label actual plucks…** uses the
selected continuous model for position guesses; all suggestions remain unchecked
until confirmed. Existing saved labels are preserved.

## Decision changes

The continuous detector is unchanged: 0.7 confidence threshold, 5 ms frames,
40 ms lookahead. The quiet-input cutoff and existing accepted note path remain.

1. A rejected note, or a pitch admitted only by the recent-repeat exception,
   can be reviewed by the before/after-context model. Existing fallback rules
   require a recent note and active ringing string. A review needs context
   pitch score at least 0.8 and at least 3 dB rise at that specific pitch. An
   accepted repeat is changed only if context supports a different pitch.
   Ordinary accepted pitches retain their existing decision.
2. For an accepted ambiguous string choice, a second view subtracts 80% of the
   pre-attack FFT magnitude from the post-attack input. The existing string model
   sees this view, with the original harmonic features. It changes a raw string
   choice only if the raw score is below 0.8 and the alternative disagrees with
   score at least 0.8. Both views mask to positions allowed for the same predicted
   pitch. This step cannot add an event or change its pitch.

These are development thresholds, not calibrated probabilities. The string model
was trained on ordinary spectrograms; the alternative view is an input change.
Strong raw choices and unambiguous pitches bypass it. There are no rules tied to
G chords, particular notes, named recordings or an expected picking pattern.

The shared analyzer has a default no-op review hook; older choices keep their
previous behavior. The new subclass records review reasons and string evidence.
Review metadata includes all three checkpoint hashes and the decision settings.

## Frozen replay results

Timed matches use ±50 ms and never use pitch to choose a pairing. The three new
takes use the separately frozen labels, including the user's two confirmed G2
corrections in Melody3. The older original take uses its archived verified labels;
working drafts and current recordings are not overwritten.

| Recording | Original continuous model: exact | New decisions: exact | New missed | New wrong pitch | New wrong position | New extras |
|---|---:|---:|---:|---:|---:|---:|
| Melody2 | 10/14 | 14/14 | 0 | 0 | 0 | 0 |
| Melody3 | 9/14 | 11/14 | 1 | 0 | 2 | 0 |
| Melody4 | 10/14 | 14/14 | 0 | 0 | 0 | 0 |
| **Three-take total** | **29/42** | **39/42** | **1** | **0** | **2** | **0** |
| Original archived take | 12/14 | 14/14 | 0 | 0 | 0 | 0 |

Remaining Melody3 failures are open D3 at 3.985 and 6.445 s assigned to A-string
fret5, and low-string G2 at 5.010 s rejected. That G2 has context score ~0.767
and pitch rise ~2.55 dB, below the new general thresholds. The original thresholds
were not loosened further to force this one case through.

| Broader chart-aligned suite | Original exact | New exact | Original extra entries | New extra entries |
|---|---:|---:|---:|---:|
| 20 development exercise takes | 145/172 | 152/172 | 5 | 6 |
| Four older regression takes | 37/37 | 37/37 | 0 | 0 |

On the 20-take set both versions emit **161 events at identical timestamps**.
The extra-entry count changes because a corrected pitch changes chart alignment;
the new version does not add an attack timestamp on those takes. These extra
sequence entries are not independently timed physical false-positive counts.
The timed three-take score is the more direct attack comparison.

Audio decision delay on the three takes remains about 256–258 ms on average,
maximum 265 ms in the 16 ms replay blocks. The original take averages ~255 ms,
maximum 261 ms. These exclude physical hardware/UI delay. The audio requirement
remains 250 ms; extra inference work can affect wall-clock performance under load.

## Selection and limitations

The study also tried context for every pitch with/without the old rise gate,
and the context model's own string head. Direct context gave up to 39/42 here
but lost older pitches/positions and added older events. The retained approach
uses context selectively and keeps the shared string model. The string-view
review contributes two additional correct positions on the new takes and four
on the 172-note development suite.

All these recordings are development/regression data. The same-session G takes
use model-assisted labels, and their timing markers inherit detector proposals.
No independent session/holdout accuracy is claimed. The original shared model
lacks full training provenance. Fresh labeled playing is still needed to test
whether these improvements generalize. New user recordings were not silently
added to a training run, and their in-progress labels were not edited.

117 regression tests passed. Policy tests cover unchanged accepted decisions,
weak/unsupported context, pitch-specific rise, repeat correction, string masking,
weak alternative rejection, the new factory/provenance and selected-model label
suggestions. Launcher/Picking routing and complete saved-file review were checked
offscreen with microphone and speakers disabled; native UM2 timing was not tested.
The three existing checkpoints and all saved training/resume files were preserved.

## Reproduce and inspect

```powershell
.\.venv\Scripts\python.exe -m experiments.context_decisions.evaluate --variants baseline selective_strings --fresh --report models/experiments/context_decisions_repeat.json
```

Reports refuse existing output filenames. The original archived take is extracted
to a separate frozen input folder, and any mismatching existing copy is rejected.
Current report: `models/experiments/context_decisions_final_v1.json`, with input,
checkpoint, preset and source hashes. Earlier `context_decisions_screen_v1.json`,
`context_decisions_selective_v1.json`, `context_decisions_selective_strings_v1.json`
and the string/feature probes preserve the development comparisons. Only the
selected new policy is exposed as a launcher option. Artifacts remain gitignored;
this work is local/uncommitted, not published.
