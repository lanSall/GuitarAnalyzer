# Cross-string plucks over ringing notes — 2026-11-26

The user reports much better pluck detection with the repeat rule, but missing
new notes on other strings while previous strings ring. This offline study tests
whether reducing the existing background before CNN classification helps. It
does not change a launcher preset, acceptance thresholds, or model weights.

## Experiment

Run from the repository root:

```powershell
.venv\Scripts\python.exe -m experiments.cross_string_study
```

The study replays the same 20 latest validation takes (172 expected notes) and
four older take-3 regression exercises (37 expected notes). It compares the
working `cnn_repluck` configuration against an offline subclass using the same
model, detector, quiet/rise checks and local repeat exception.

The alternative averages FFT magnitudes in the 100 ms before onset, then subtracts
80% of that background from each post-onset FFT frame, clamping at zero. The
residual is passed through the same log-frequency filterbank and 0–1 dB mapping.
No extra audio wait is required. The altered CNN embedding feeds both pitch and
string heads; harmonic side features still come from raw audio. The checkpoint
was trained with raw spectrograms, so this is an input-distribution change, not
a trained source-separation model. The 80% factor was a fixed initial probe,
not selected through a parameter sweep.

## Results with current production weights

| Method | Fresh exact string/fret / 172 | Fresh extra sequence entries | Old exact / 37 | Old extras |
|---|---:|---:|---:|---:|
| Current repeat-detection mode | 137 | 0 | 37 | 0 |
| Pre-pluck spectrum suppression | 148 | 4 | 37 | 1 |

On changing-note exercises alone, correct positions rose **47/76 -> 58/76**.
Repeated-note exercises stayed at 90/96 correct in aggregate, but three of the
four fresh extra entries occurred in those repeats; the other was in fast open
strings. The previous three expected open-G/string errors disappeared in this
run, but that does not justify forcing any specific fingering.

| Changing-note take | Current | Suppressed background |
|---|---:|---:|
| C arpeggio normal slow | 7/8 | 8/8 |
| C arpeggio soft slow | 6/8 | 7/8 |
| C arpeggio normal faster | 5/8 | 6/8 |
| C arpeggio soft faster | 4/8 | 5/8 |
| Open strings normal slow | 8/11 | 10/11 |
| Open strings soft slow | 10/11 | 11/11 |
| Open strings normal faster | 3/11 | 4/11 |
| Open strings soft faster | 4/11 | 7/11 |

This supports the hypothesis that ringing content interferes with recognition in
these saved takes. It does not prove every live omission has that cause: missing
onsets, inaccurate localization, acceptance gates, and classification errors can
all still contribute. The gain is accompanied by false detections, so the
alternative is **not added to the launcher**. Existing repeat-detection behavior
was rechecked at 137/172 plus the old 37/37 result and remains intact.

## Artifacts and limits

`models/experiments/cross_string_study.json` contains input and weight hashes,
per-condition results, candidate diagnostics, extra events, and older regression
results. Outputs are gitignored. No new recordings or weights were created.

These recordings have already informed development; scores use expected-chart
pitch/order alignment, not independently labeled attack times. Candidate counts
are not onset recall, and extra sequence entries are not a complete physical
false-positive measurement. The production checkpoint lacks training provenance.
Only the production checkpoint was tested in this probe. No new-session or native
live audio claim is made.

All 36 regression tests passed. New feature tests check original-feature equality
with a silent pre-onset background, finite values and shape on silence, and
increased relative strength of a newly added synthetic tone over a steady bass.
The default analyzer's spectrogram method still returns the original features;
the study uses an offline override.

The next controlled direction is a classifier that can compare the original
post-onset content with pre-onset/new-energy evidence, trained and tested under
ringing overlap. Simply substituting the filtered input is not yet safe to promote.
It should retain the working repeat rule and explicitly score false detections
on repeats, decay tails and the older ghost regression cases.
