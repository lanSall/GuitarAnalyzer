# Fresh recording evaluation — 2026-11-26

No training or live analyzer changes were made during this evaluation. The weights
were read from the existing production and matched shared-model checkpoints.

## Inputs

Twenty confirmed WAV/JSON pairs, 172 expected single notes, Fingers technique:

- Open strings and C arpeggio, slow takes 1–2 from `cnn_validation/20261126_121042_d9b53b`.
- The same exercises, latest fast replacements 3–4 from `cnn_validation/20261126_123037_a8de10`.
- Low E, open G and high-E fret 2 repeats, slow takes 1–2 from `repeat_validation/20261126_122140_379e28`.
- Latest fast repeats 3–4 from `repeat_validation/20261126_122749_adfbcc`.

Octaves were intentionally excluded. Earlier fast retries were not pooled into
the score. Fast repeat gaps measured during recording verification were roughly
0.30–0.38 seconds, not the requested 0.25 seconds. The conditions below describe
the user's recorded normal/soft and slow/faster groups, not an exact tempo test.

Reproduce from the repository root:

```powershell
.venv\Scripts\python.exe -m experiments.evaluate_fresh
```

The selector checks all five exercises/four conditions and selects the latest
saved take for each exercise and take number. It does not edit recordings.
The JSON report stores the selected paths, input WAV hashes, weight hashes,
per-note predictions, extras, candidate decisions and summaries:
`models/experiments/fresh_20261126.json` (gitignored).

## Production checkpoint results

Correct means the predicted string **and** fret match the expected sequence entry.
Missed entries count against the denominator.

| Condition | Regular CNN | Soft-playing CNN |
|---|---:|---:|
| Normal, slow | 35/43 | 39/43 |
| Soft, slow | 13/43 | 40/43 |
| Normal, faster | 24/43 | 24/43 |
| Soft, faster | 14/43 | 24/43 |
| Total | **86/172 (50.0%)** | **127/172 (73.8%)** |

Neither produced extra sequence entries under the current alignment metric.
Regular CNN produced 121 onset candidates: 88 accepted, 20 rejected as quiet,
13 rejected by pitch-level rise. Soft CNN produced 174: 133 accepted, 3 quiet
rejections and 38 rise rejections. These are **candidate** counts, not verified
ground-truth onset recall or per-note cause assignments.

Soft CNN's sequence alignment left 39 expected entries unmatched. Of 133 matched
entries, 130 had the correct pitch and 127 the correct position. The three
correct-pitch/string errors all placed open G (string 3 fret 0) on string 4 fret 5:
C arpeggio normal-slow note 3, soft-slow note 3, and soft-fast note 7. This overturns
the earlier development-set observation that correct pitch always led to correct
placement. Here the conditional placement score is 127/130 (97.7%).

## Specific bottlenecks

With the soft preset, normal and soft **slow repeats** were both 24/24 across the
three positions. Normal and soft **fast repeats** were each 16/24. Fast low E was
only 2/8 normal and 1/8 soft: both takes produced eight candidates, all classified
as E2, but the 6 dB rise check rejected six and seven candidates respectively.
The accepted/rejected times are consistent with this being a major repeated-note
suppression problem, not simply failure to classify low E.

Rapid changing-note sequences also remain weak: 8/19 exact for normal-fast and
8/19 for soft-fast. Their diagnostic candidates include failed rise checks, a
quiet rejection, and inadequate candidate counts. A detected candidate need not
correspond to a genuine attack, and an unmatched expected note does not alone
prove where it was lost. No new threshold was chosen from these recordings.

## Matched checkpoint cross-check

The separately trained shared-model checkpoint gave similar outcomes:

| Mode | Exact positions | Extra sequence entries |
|---|---:|---:|
| Regular | 85/172 (49.4%) | 0 |
| Soft | 124/172 (72.1%) | 1 |

Its saved training manifest has no overlap with these source takes. The production
checkpoint has no saved training provenance; these recordings were created after
the prior training work in this chat, but its file alone cannot prove exclusion.

## Interpretation and limits

Use the soft preset for the next controlled experiments: it substantially improves
these fresh soft recordings. Do not interpret this as a complete fix. The prior
37/37 result on repeatedly inspected exercises was not representative of these
new recordings. Rapid repeats and fast changes remain separate measured failures.

The next narrow experiment should address same-pitch re-pluck validation, checking
both these low-E repeats and the earlier real recordings where a transient bypass
caused four ghosts. Another concern is neighboring notes within the 250 ms CNN
window. Neither experiment was enabled or tuned during this evaluation. Keep the
fresh audio out of training while comparing changes; after tuning against it, it
becomes development data and another session is needed for independent validation.

Scores use pitch/order edit-distance alignment against the chart. They do not
use independently annotated attack timestamps; for repeated pitches, a ghost can
substitute for a missed attack. Zero extra sequence entries is not proof of zero
physical false detections. Expected labels rely on the user following the chart;
automatic recording checks did not certify every physical string/fret. Each file
was replayed in 16 ms blocks with 600 ms silence appended to finish decisions.
Native hardware/UI latency was not measured.

Two focused tests passed for latest-retry selection, missing-WAV checks, and
summaries retaining missed notes in the denominator and reporting extras separately.
