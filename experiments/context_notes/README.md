# Before/after-context experiment

Main v6 (`cnn_plucks_v6`) is the current default as of November 28 and uses these
context weights for selective rescue. The standalone `cnn_context` option and
the original training/evaluation history below remain available for comparison.

Select **Experimental: before/after-context rescue** in the launcher's Model
dropdown, then Live monitor or Review recording. It is Picking-only, with the
same 250 ms post-pluck audio requirement. It uses separate context weights plus
the existing shared string model. The older regular/soft/repeated-note CNN
presets were retired on 2026-11-26; this option retains their useful behavior.
The always-listening pluck CNN is the newer option, using the same classifiers
with a continuous learned attack detector.

```powershell
.venv\Scripts\python.exe run_hmi.py --source live --device "USB Audio CODEC" --channel 1 --analyzer cnn_context
```

The selected option keeps the working CNN/repeat detector's accepted notes. For a
rejected candidate, it consults the context model only if a note is still active
and the last accepted note is less than two seconds old. The context model may
say **no new note**, or propose a pitch. For a proposed pitch, the existing shared
model supplies string probabilities. The ordinary 6 dB rise check must still pass
at that proposed pitch. This deliberately limits context to rescuing new notes
over existing ringing; it cannot recover plucks the onset detector never reports.
It does not replace already accepted predictions, add simultaneous-note support,
or force a particular fingering. Some G-string errors therefore remain.

## Context model

The input is a three-channel log-frequency representation:

1. Average spectrum during 100 ms before the onset, repeated over the time axis.
2. The spectrogram during 250 ms after the onset.
3. Positive post-onset energy change relative to the background.

All channels share the same dB reference, preserving relative levels. Unlike the
earlier filtering probe, the network learns from these inputs together. Three
convolution blocks use 16/24/24 channels, retaining early/late time bins. Two heads
predict pitch (30 first-position pitches plus a no-new-note class) and string.
The model has **75,733 parameters**, trained from scratch on CPU. No pretrained
weights or real November 26 exercises were used by its optimizer.

## Training data and safeguards

- 649 original isolated clips for training, all from `dataset/labels.csv`.
- Whole session `20261117_123244` held out: 108 clips, all 36 positions.
- No `dataset_ringing` clips or exercise WAVs are training sources.
- Synthetic examples mix zero to three previous notes with a normal/soft target
  attack; a later different-string note sometimes falls inside the model window.
- Twenty-five percent of examples contain no target attack: ringing tails, noise,
  and sometimes an unpitched touch. Same-string backgrounds are cut when the
  target replucks that string. These are approximate mixtures, not a physical
  guitar simulation or substitutes for real soft-playing validation.
- Every input source and validation source is saved with a content hash in the
  separate bundle. Evaluation checks source-take overlap and exact file hashes.
- Existing production weights are never overwritten. The trainer refuses an
  existing output model; reruns need a new `--out` name.

The first run used seed 0, 25 epochs, 40 batches of 16 mixtures per epoch, AdamW
at initial learning rate .001 with cosine decay, and four CPU threads. A fixed
256-example synthetic validation set selected epoch 20 by the mean of positive
exact-position and negative-rejection accuracy. That checkpoint achieved
**165/191** positive positions and **65/65** no-attack rejections. Those are
synthetic validation results, not real recording accuracy. Positive validation
uses the raw string-head argmax; runtime also masks impossible positions.

Training and inference artifacts (gitignored):

- `models/experiments/context_notes.pt`: selected context checkpoint and manifests.
- `models/experiments/context_notes.checkpoint.pt`: last completed epoch,
  optimizer, schedule, random states, best weights and training history.
- `models/experiments/context_notes_results.json`: real replay results, source and
  weight hashes, candidate diagnostics and per-note alignments.

## Real replay results — 2026-11-26

The same 20 development recordings contain 172 expected notes; four older
regression exercises contain 37. No Octaves takes were added to the new set.

| Variant | Fresh exact / 172 | Fresh extras | Older exact / 37 | Older extras |
|---|---:|---:|---:|---:|
| Working shared CNN + repeat rule | 137 | 0 | 37 | 0 |
| Context model replacing both heads, existing gate | 147 | 2 | 29 | 1 |
| Context model replacing both heads, learned rejection only | 154 | 3 | 29 | 5 |
| **Context rescue + existing string model (launcher)** | **144** | **0** | **37** | **0** |

The context model alone recovered more new notes but regressed on older strings
and false detections. It is available for offline studies, not as a launcher
replacement. The selected rescue path preserves existing accepted decisions and
recovers eight additional candidate notes: seven additional exact positions and
one additional string error. Exact overall score rises **79.7% -> 83.7%**.

Changing-note exercises improve **47/76 -> 54/76**. Repeated-note exercises remain
90/96, including 11/16 rapid low-E repeats. There is still substantial room for
improvement, especially faster string changes and missed candidates.

These recordings have already informed earlier development and were used to
choose the rescue design after testing the standalone model. They remain
development/regression sets, even though no optimizer trained on them. Scores
use expected-chart pitch/order alignment, not manually annotated attack times;
zero extra sequence entries is not proof of zero physical false detections.
The shared production checkpoint still lacks complete training provenance.
Context isolation is established by its saved manifests, not inherited as a
guarantee for that shared checkpoint. Another recording session is needed for
independent validation.

## Reproduce and resume

The existing filenames are occupied by the initial run; use new names to train:

```powershell
.venv\Scripts\python.exe -m experiments.context_notes.train --out models/experiments/context_notes_v2.pt
.venv\Scripts\python.exe -m experiments.context_notes.evaluate --model models/experiments/context_notes_v2.pt --report models/experiments/context_notes_v2_results.json
```

For an interrupted run, repeat its original options and total epoch count, adding
`--resume models/experiments/context_notes_v2.checkpoint.pt`. This restarts from the
last completed epoch and verifies source files and configuration. It does not
resume an inference-only `.pt`. The evaluator compares both standalone context
variants, the current repeat baseline and context rescue. `--model` in the live
launcher selects a context bundle; rescue still uses `models/string_model.pt`
for the shared classifier.

Forty-two regression tests passed, including context scaling, synthetic label
mapping, session isolation, no-note decoding, fallback restrictions and profile
selection. Launcher and file playback were checked offscreen. Native live UM2
input and physical display latency remain unverified. The rescue can require a
second model pass, so wall-clock processing may increase slightly despite the
unchanged audio window.
