# Continuously listening pluck CNN — experimental

Main v6 (`cnn_plucks_v6`) is the current default as of November 28. It uses this
trained detector with different peak selection and acceptance rules. This page
documents the original `cnn_plucks` preset and the detector's training recipe.

A newer opt-in **Experimental: pluck CNN + context decisions** (`cnn_plucks_v2`)
improves the decisions after this same detector, using the existing checkpoints.
See [selective context results](../context_decisions/README.md). The original
`cnn_plucks` preset described below remains available for comparison.

Restart the launcher, select **Experimental: always-listening pluck CNN**, then
open **Review / record audio** or **Live monitor**. Picking mode is required.
The existing analyzer choices remain available. This prototype can produce extra
notes on some recordings; it is not a replacement default.

Commands below assume the project's Python environment is active. Otherwise,
replace `python` with `.\.venv\Scripts\python.exe` from the project folder.

```powershell
python run_review.py --file "review_recordings\20261126_141617_4b79a82e\audio.wav" --analyzer cnn_plucks
python run_hmi.py --source live --device "USB Audio CODEC" --channel 1 --analyzer cnn_plucks
```

Use the UM2 input/channel that works on this computer. The recent tuner recovery
used **USB Audio CODEC / Windows WASAPI / channel 2** in the launcher. Close the
tuner or other capture tools before live capture when the interface cannot be
shared. File review needs no microphone.

## What changed

The attack detector evaluates every new 5 ms audio frame. It needs no spectral-flux
trigger to examine a candidate. A small **4,733-parameter CNN** predicts a new-attack
probability from three channels: absolute band levels, the current relative
spectrum, and positive energy changes over 20 ms. Inputs use 48 logarithmic
frequency bands and a 2,048-sample FFT at 48 kHz.

Three convolution blocks retain the time axis, with temporal dilation 1/2/4.
Their future context is bounded at 35 ms; local peak picking adds 5 ms. Peaks
must exceed a confidence threshold and be separated by at least 60 ms. Existing
pitch/string inference still waits until 250 ms after the proposed onset, so
this detector's 40 ms lookahead does not add to that audio requirement.

The classifier is still the existing shared pitch/string network plus the
before/after-context rescue, with its quiet/rise/repeat validation. Detecting a
pluck therefore does not guarantee a final tab entry or correct pitch. The
launcher preset uses a conservative **0.7** detector threshold; the trained bundle
contains **0.5**, selected by synthetic validation F1. The 0.7 operating point was
chosen during development after real-recording replay, not on an independent test.

Features have no normalization across the full recording or its future. Streaming
keeps enough historical audio and CNN context for frame results to agree with
full-sequence inference. An input overrun resynchronizes rather than inventing
attacks from overwritten samples. Changing playback speed leaves the model's
sample-time interpretation unchanged.

## Training and data separation

The optimizer saw only synthetic sequences made from **649 older isolated clips**.
The entire **20261117_123244** session supplies **108 held-source clips** for fixed
synthetic validation. Training and held-source audio hashes are disjoint.
No review recordings, manually timed labels, exercise takes or derived ringing
clips were training/validation sources for this detector.

Synthetic sequences last 1.6 seconds and contain zero or several attacks with
known insertion times. They include overlapping string tails, same-string
replacement, repeats, soft target attacks, unpitched touches, random noise,
constant low-E-like components and large input-level variation. The first 120 ms
and final CNN context frames are excluded from the training loss; scored target
attacks start after 180 ms. These mixtures approximate real playing and cannot
replace labeled real negatives or independent recordings.

The initial CPU run used seed 0, four threads, 20 epochs × 30 batches × 16
sequences, AdamW with initial learning rate .002, cosine decay and gradient
clipping. Fixed validation contains 128 sequences / 435 attacks. Best event-F1
checkpoint was epoch 17: **418 matched, 28 extra, 17 missed**, F1 **0.949** at
threshold 0.5. This is synthetic source-session validation, not live accuracy.

Artifacts stay separate and gitignored:

- `models/experiments/pluck_cnn_v1.pt`: best inference model and source manifests.
- `models/experiments/pluck_cnn_v1.checkpoint.pt`: last epoch, optimizer/schedule,
  random states, best weights, validation selection and training history.
- `models/experiments/pluck_cnn_v1_training_sources.zip`: exact training sources
  and run identity, preserved before later integration changes.
- `models/experiments/pluck_cnn_v1_provenance.json`: source/input/model/report hashes.

## Recorded-audio results

The 13.429-second verified take has 14 manually timed attacks. Matches use ±50 ms
and never use pitch to choose a pairing. The take was excluded from optimization;
it is still development data because these results informed the prototype.

| Analyzer | Timed attacks matched | Correct positions | Missed attacks | Wrong pitches among matches | Extra tab entries |
|---|---:|---:|---:|---:|---:|
| Existing context rescue | 7/14 | 7/14 | 7 | 0 | 0 |
| Continuous detector, threshold 0.7 | 13/14 | 12/14 | 1 | 1 | 0 |

The new detector itself found **14/14 labeled attacks plus one extra candidate**.
Downstream checks rejected the extra candidate and one genuine attack. The
remaining wrong pitch is a repeated G2 classified as ringing B3. Those two G2
cases are the next classifier/acceptance problems; they are not missing onset
candidates anymore. Mean audio decision delay was about **255 ms**, maximum
**261 ms**. Processing the 13.4-second take took about **0.94 seconds** without
real-time pacing, excluding model loading and UI drawing. Native latency and
CPU behavior under load still need testing.

The same older recordings/checkpoints were checked against the prior study's
hashes before comparison:

| Variant | 20 exercise takes: correct / 172 | Extra sequence entries | Older regression: correct / 37 | Extra sequence entries |
|---|---:|---:|---:|---:|
| Existing context rescue | 144 | 0 | 37 | 0 |
| Continuous CNN, threshold 0.5 | 153 | 9 | 37 | 1 |
| Launcher continuous CNN, threshold 0.7 | 145 | 5 | 37 | 0 |

The larger exercises use expected-chart pitch/order alignment, not manually timed
attacks. Their extra sequence entries are not verified physical false positives.
These are development/regression recordings. The model improves the labeled
example substantially, but broader results still show a recall/extra-output
tradeoff. Stronger real no-new-pluck examples and additional timed takes are
needed before promoting this approach.

Reports: `pluck_cnn_v1_results.json`,
`pluck_cnn_v1_conservative_results.json` and `annotated_pluck_comparison_v1.json`
under `models/experiments/`.

## Reproduce, train and resume

```powershell
# Canonical launcher preset on verified development labels
python -m experiments.evaluate_annotations --profiles cnn_context cnn_plucks --report models/experiments/annotated_pluck_comparison_v2.json

# Full prototype replay, explicitly matching the launcher's 0.7 threshold
python -m experiments.pluck_cnn.evaluate --threshold 0.7 --report models/experiments/pluck_cnn_repeat_results.json

# New training run: existing v1 files are preserved
python -m experiments.pluck_cnn.train --out models/experiments/pluck_cnn_v2.pt --epochs 20 --steps 30 --batch-size 16 --threads 4

# After interruption: repeat the same settings and total epochs
python -m experiments.pluck_cnn.train --out models/experiments/pluck_cnn_v2.pt --epochs 20 --steps 30 --batch-size 16 --threads 4 --resume models/experiments/pluck_cnn_v2.checkpoint.pt
```

Resume requires the same source manifests and configuration and continues from
the last completed epoch. A completed inference bundle is never overwritten;
use a fresh output name for another completed training run. Do not train on the
verified development take to improve its reported score. Reserved Holdout takes
are excluded by the evaluation default; their source history still needs review
before independent claims.

Nine new regression tests cover feature scaling, bounded future context,
chunk-independent streaming without DSP triggers, repeat separation, synthetic
targets, original-source isolation, reset/overrun recovery, three-checkpoint
factory provenance and exact epoch-checkpoint resumption. The full 91-test suite
passed. Launcher selection/Picking lock and saved-file review were checked
offscreen. Native UM2 performance for this new mode remains unverified. This is
local, uncommitted experimental work.
