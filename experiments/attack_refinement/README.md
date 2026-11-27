# Attack refinement — 2026-11-27

Local research; source/docs/tests saved with the v6 checkpoint commit. Main v4 remains the default. Select **Experimental: attack-aware pitch + peak selection (v6)** to compare the saved candidate. No trained weights changed.

## Complete recording replays

| Profile | Checked positions /70 | Checked extras | Chart positions /172 | Chart extras | Older positions /37 | Older extras |
|---|---:|---:|---:|---:|---:|---:|
| Main v4 | 70 | 1 | 155 | 6 | 37 | 0 |
| Sensitive v5 | 70 | 1 | 161 | 6 | 37 | 0 |
| Saved v6 | 70 | 1 | 162 | 3 | 37 | 0 |

V6 improves the chart suite by seven positions versus main v4 and halves extra sequence entries. It is not universally better on each take. Counts for this wider suite are sequence aligned, not independently timed event measurements. The 70 checked labels still have the known extra detection in the corrected G take. Mostly same-session/model-assisted G labels and development-based policy selection limit generalization. No new review/exercise audio was used for gradient training.

## What changed

- Greedy detector spacing can accept a weak pre-pluck peak and suppress a stronger nearby attack. V6 collects local maxima at detector threshold 0.55 and selects stronger competing peaks within 80 ms. It keeps the chosen peak timestamp. The detector evidence lookahead is 120 ms; classification still waits for 250 ms after that timestamp. Real attacks less than 80 ms apart can be merged; this does not solve simultaneous plucks.
- Pitch can use the first eight spectral frames (160 ms) while string embedding and harmonic features retain the full 250 ms. The shared spectrogram reference still uses the 250 ms window. Before any note has been accepted, pitch retains the full window to protect against a startup noise regression.
- Candidates with detector score below 0.60 need at least 4 dB of pitch-energy rise, unless the existing local re-pluck validator already confirmed a repeat. This guards against weak ringing artifacts. Scores are uncalibrated model outputs, not probabilities of correctness.
- Main v4 and v5 keep their policy. A default-preserving pitch-logit hook allows the optional early pitch input; exact v4 predictions were compared against the prior frozen report and remained identical. All versions use the same three checkpoints. Metadata records v6 identity, weights, threshold, frames, startup guard, minimum spacing, lookahead and rise guard.

## Per-exercise changes

| Exercise / condition | v4 exact | v5 exact | v6 exact | v4 / v5 / v6 extras |
|---|---:|---:|---:|---:|
| c_arpeggio / normal_fast | 6/8 | 7/8 | 7/8 | 1 / 1 / 0 |
| c_arpeggio / soft_fast | 6/8 | 6/8 | 7/8 | 0 / 0 / 0 |
| open_strings / normal_fast | 4/11 | 7/11 | 8/11 | 1 / 1 / 1 |
| open_strings / soft_fast | 9/11 | 10/11 | 10/11 | 0 / 0 / 0 |
| repeat_g / normal_slow | 8/8 | 7/8 | 8/8 | 1 / 0 / 1 |
| repeat_g / soft_slow | 8/8 | 8/8 | 8/8 | 1 / 2 / 0 |
| repeat_g / normal_fast | 8/8 | 8/8 | 7/8 | 1 / 1 / 0 |
| repeat_g / soft_fast | 7/8 | 8/8 | 8/8 | 0 / 0 / 0 |
| repeat_low_e / normal_fast | 7/8 | 8/8 | 7/8 | 0 / 0 / 0 |

## Saved stages and rejected directions

1. `attack_refinement_checkpoint1_20261127.json`: 161/172 + three extras, 70/70 + one extra, older 37/37 + zero extras; threshold 0.60, early pitch after startup, full string features, 80 ms peak competition.
2. `attack_refinement_checkpoint2_20261127.json`: 162/172 + three extras, same checked/older results; threshold 0.55 plus weak-candidate rise guard. This is v6.

This run evaluated 49 distinct policies; 31 received complete-suite replays. Short screens focused on eight difficult recordings and are not substitutes for full results. Some interrupted development jobs retained only completed policy entries; final public-factory results are the reference.

- Cropping pitch and string features together improved chart counts but damaged one correct checked string placement. Rejected.
- Early pitch without startup protection introduced an older false B3 event. Rejected.
- 45–70 ms peak competition retained more extra attacks; 70 ms recovered one position at the cost of two extras relative to v6.
- Detector thresholds 0.50/0.45 recovered more chart notes but introduced a second checked extra and older extras. Extra context agreement or phase-cleaned spectral support did not fix the tradeoff.
- Requiring agreement for all ambiguous pitch outputs removed an extra but lost correct chart and older notes. Not selected.
- Six-/ten-frame views, stronger no-note vetoes, and changing already accepted pitches using context/spectral agreement did not produce a better balanced result.

## Verification and reproduction

All **178 tests pass**, including causal/bounded peak selection, real streaming chunk equivalence, reset onto a nonempty ring, source waveform immutability, startup/full-string guards, weak-evidence/repeat protection, deterministic stress generation and v6 factory/launcher metadata. The selected policy and main baseline were replayed through the public factory. Checked-note decision delays are approximately 255–258 ms on average, at most 265 ms with 16 ms blocks; this excludes output-device and UI buffering. Real Qt review replay of the corrected G take reproduces 14 correct positions plus its known extra, with original recording samples preserved. Both layouts were rendered at 1280×900 and 1024×760. Native UM2 input/output has not been retested.

Reproduce with unused report paths:

```powershell
.\.venv\Scripts\python.exe -m experiments.attack_refinement.evaluate --full --policies v4 v6 --report models/experiments/attack_refinement_recheck.json
.\.venv\Scripts\python.exe -m experiments.attack_refinement.stress --count 64 --seed 2711 --report models/experiments/attack_refinement_stress_recheck.json
```

Machine reports, saved policy checkpoints and UI artifacts remain gitignored under `models/experiments/attack_refinement_*`. Saved checkpoint payloads include their full selected-policy results. The source multi-policy report can grow after a checkpoint is saved; the embedded result is the authoritative snapshot, not the later contents of that source report. The main study uses the original frozen 58-input manifest and verifies input/model hashes before and after each policy. It does not select newer recordings being captured concurrently. No source WAV, annotation, dataset CSV or checkpoint is modified.

## Additional synthetic stress test

A fixed seed generates 64 three-second sequences with 471 known assembly attacks from 108 isolated clips in session `20261117_123244`. Same-string re-plucks replace the previous track; different strings can ring together. Random note order, 140–400 ms gaps, relative note gains, handling transients, pre-existing ringing and no-attack sequences challenge transfer beyond the G patterns. The newer context/pluck manifests exclude this source session; shared legacy encoder provenance is incomplete. These synthetic counts are not an independent real-playing accuracy measure, and source-clip onset alignment is inherited.

| Profile | Correct positions /471 | Missed attacks | Extra detections |
|---|---:|---:|---:|
| Main v4 | 349 | 86 | 13 |
| Sensitive v5 | 359 | 75 | 23 |
| Saved v6 | 360 | 74 | 27 |

V6 recovers more positions but doubles extras relative to v4 in this synthetic test. Its recorded-exercise improvement therefore **does not justify replacing main v4**. More sensitivity and fewer extras on the reused exercises do not guarantee fewer false notes elsewhere. Shorter feature views, phase-supported low-score candidates, confidence-centroid timing and residual pitch views were also tested; none produced a better balanced recording result. An unprotected centroid-timing trial reached 163/172 but introduced an older startup false note; protecting startup removed that net gain. Some improve synthetic pitch counts while damaging a checked pitch or older regression, so they remain offline. Source hashes are verified after stress runs; generated audio is never added to training.

## Remaining work

V6 still has eight unmatched expected chart notes and two aligned wrong pitches. Fast open-string changes (8/11), fast C arpeggios (7/8 in both levels), and rapid repeats remain weak; the normal-slow open-string pitch mismatch also needs independent human timing/playing verification. Three chart extras and one checked extra remain. Keep failures, including wrong notes actually played, in the benchmark rather than adjusting labels to improve the score. New independently timed fast takes and a separate recording session are needed before replacing main v4.
