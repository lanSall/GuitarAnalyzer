# New annotated takes and duplicate audit — 2026-11-26

Local evaluation only. No model tuning, weight writes, recording edits, label
corrections or deletions were performed. Scores below are **provisional as-labeled
comparisons**, because acoustic checks suggest labeling/attack alignment issues.

## Follow-up: corrected G labels

The user corrected and verified the G take at 19:22:26, removing the4.125 s label
and correcting the subsequent positions. It now contains **14 labels**; its WAV
is unchanged. A new frozen copy and report preserve this revision without
overwriting the initial15-label comparison:

| Corrected G take only | Original continuous | Context decisions |
|---|---:|---:|
| Exact string/fret | 7/14 | **9/14** |
| Time-matched outputs | 12/14 | 11/14 |
| Missed outputs | 2 | 3 |
| Wrong pitch among matches | 4 | 0 |
| Correct pitch, wrong string | 1 | 2 |
| Extra outputs | 1 | 1 |

Both versions still output the now-unlabeled B2 candidate at4.125 s. Counts are
relative to the user's corrected verified labels; no further label edits were
made by the evaluator. The 19:08 take has not been corrected and retains the
earlier alignment caveat, so it is not blended into this follow-up G score.
The duplicate19:11 save remains excluded. Models/settings are unchanged.

New artifacts: `models/experiments/annotated_takes_20261126_corrected_g_inputs_v2/`
and `annotated_takes_20261126_corrected_g_results_v2.json`. Sections below retain
the original as-labeled audit for historical comparison.

## Duplicate check

Inspected all **13** WAVs in `review_recordings/`: **12 distinct decoded signals**.
Compared whole-file SHA-256, canonical float32 sample hashes including sample
rate/channel/frame count, and normalized 4 kHz waveform correlation across all
78 recording pairs (complete shorter clip at every valid offset).

One exact duplicate pair:

- `20261126_190817_c1731106/audio.wav` — annotated, 14 verified labels.
- `20261126_191153_85133b6d/audio.wav` — same 10.221-second audio, no labels.

The audio `data` chunks are identical. Only the WAV `PEAK` metadata chunk differs,
which explains different whole-file hashes. The recordings have identical capture
segment metadata too. The annotated 19:08 version was counted once; both original
folders were left intact.

No other exact decoded duplicates or strong complete-clip offset matches were
found. The strongest other normalized waveform match was ~0.334, well below the
0.98 near-copy review threshold. This check does not establish that arbitrary
short passages were never reused, or identify time-stretched/edited copies.

## New evaluation inputs

The two new, unique, verified Development takes are:

| Folder | Duration | Labels |
|---|---:|---:|
| `20261126_185411_f54f4bbc` | 10.461 s | 15 |
| `20261126_190817_c1731106` | 10.221 s | 14 |

The 19:03 take is unannotated and was excluded. Existing Melody2/3/4 recordings
were audited for duplicates but not blended into this new-take score. Draft
working labels and frozen older development snapshots were not scored here.

Copied exact WAV/annotation/review inputs into a separate, gitignored frozen
evaluation folder. Both models were tested unchanged through their public
factories, with timestamp-only matching within ±50 ms and 0.6 seconds of analysis
tail. No pitch/order alignment was used to improve pairing.

## Results against saved labels

| Take | Original continuous: exact | Context decisions: exact | Original missed | New missed | Extra outputs, both |
|---|---:|---:|---:|---:|---:|
| 18:54 G take | 6/15 | 5/15 | 2 | 3 | 0 |
| 19:08 take | 4/14 | 5/14 | 4 | 3 | 0 |
| **Unique total** | **10/29** | **10/29** | **6** | **6** | **0** |

Both pipelines emit 23 time-matched outputs. Original pitch-correct count is
12; new is13. Original has11 matched wrong pitches/two correct-pitch string errors;
new has10 matched wrong pitches/three correct-pitch string errors. There is no
demonstrated aggregate exact-position improvement on these labels.

The shared raw detector matches all15 labels in the G take. On the other take it
matches13/14: the 6.320563 s label has no candidate within50 ms. A quiet candidate
at0.185 s is unmatched. Those are counts relative to saved annotations, not proof
of which actual attacks were played or missed.

## Label alignment needs review

The 18:54 G take has two labels only105 ms apart at4.125/4.230 s. Independent
matched-window spectral analysis (80 ms before versus80 ms after the attack,
excluding10 ms around the boundary) shows these newly increasing harmonic series:

| Take / time | Saved label | Acoustic evidence suggesting review |
|---|---|---|
| G,4.125 s | string4/fret0 D3 | ~124/249/371/498 Hz: B2-like harmonic series |
| G,4.230 s | string3/fret0 G3 | ~147/294/441 Hz: D3-like series |
| G,4.805 s | string1/fret3 G4 | ~98/195/296 Hz: low G2-like series |
| G,5.035 s | string4/fret0 D3 | new energy near390 Hz: high G4-like attack |
| G,5.370 s | string3/fret0 G3 | ~147/294/440 Hz: D3-like series |
| Other,4.265 s | string5/fret2 B2 | ~163/331/492 Hz: E3-like series |
| Other,4.550 s | string4/fret2 E3 | ~248/492 Hz: B3-like series |
| Other,5.070 s | string2/fret0 B3 | ~123/371 Hz: B2-like series |
| Other,5.370 s | string5/fret0 A2 | ~164/330/495 Hz: E3-like series |

The pattern suggests label positions may have gone out of step after an extra
or missing attack. Pitch evidence in ringing mixtures cannot establish every
played string/fret; these are review cues, not automatically corrected labels.
User confirmation was requested about the possible extra B2 at4.125 s. Working
annotations remain unchanged. Review these sections by listening before using
the scores as trustworthy model accuracy or the labels as training targets.

A spectrum/label illustration is in
`models/experiments/annotated_takes_20261126_label_review.png`. It includes ringing
harmonics and is diagnostic only. All labels are human-confirmed but
model-assisted; that assistance can hide missed attacks or propagate a pattern
across false candidates. No thresholds were adjusted against this test.

## Preserved artifacts and validation

Under `models/experiments/`:

- `annotated_takes_20261126_inventory_v1.json` — 13-file audio/label inventory.
- `annotated_takes_20261126_duplicate_audit_v1.json` — all78 pair comparisons.
- `annotated_takes_20261126_new_unique_inputs_v1/` — exact two-take inputs.
- `annotated_takes_20261126_new_unique_results_v1.json` — complete model comparison.
- `annotated_takes_20261126_raw_detector_v1.json` — raw candidates/matching.
- `annotated_takes_20261126_pitch_audit_v1.json` — independent spectral review cues.
- `annotated_takes_20261126_validation_v1.json` — unchanged source WAVs,
  frozen annotation and model hashes, plus duplicate RIFF chunk identities.

All13 original WAV hashes, frozen labels and the three checkpoint hashes were
unchanged after the checks. Original labels were not written. The existing
evaluators were run without inference-code changes; this task did not rerun
unrelated regression tests or retrain models. Work remains local/uncommitted.
