# Pitch agreement — accuracy study, 2026-11-26

Current default: main v6 (`cnn_plucks_v6`), promoted November 28; v3/v4 remain
available as comparisons. This page preserves the earlier v3 research.

Follow-up: `cnn_plucks_v4` corrects the three remaining checked string
errors by cancelling stable ringing before timbre review. V3 stays unchanged.
See [the new results and limitations](RINGING_CANCELLATION.md).

At the time of this study the changes were local; its source is now retained in
the published history. To compare v3, restart the launcher and choose
**Experimental: pluck CNN + pitch agreement** (`cnn_plucks_v3`). Previous options
remain available. No existing weights were replaced. The two new pitch networks
tested below remain offline; this option does **not** load them.

```powershell
.\.venv\Scripts\python.exe run_review.py --analyzer cnn_plucks_v3 --file "path\to\audio.wav"
.\.venv\Scripts\python.exe run_hmi.py --analyzer cnn_plucks_v3 --source live --device "USB Audio CODEC" --channel 1
```

Use the working input endpoint/channel. This supports individual plucks over
ringing strings. Simultaneous plucks remain outside this experiment.

## Decision changes

The attack detector, quiet cutoff, shared classifier and v2 selective context
policy remain the first stages. Two additional views help when evidence is strong:

1. **Rescue a rejected attack by agreement.** Reuse the context proposal and its
   recent-note/active-ringing restrictions. Require context score ≥0.70. Compute
   equal-length 170 ms spectra before the attack and 10–180 ms after it, subtract
   80% of the old magnitude, then measure harmonic salience with a 32768-point
   FFT. Its leading pitch must match context and exceed the second candidate by
   at least 1.3 times. Energy must be positive and the pitch supported by the
   trained fretboard. The shared model and existing string review supply position.
   This replaces the old rise requirement only for this rejected candidate.
   It cannot override an accepted pitch or create a detector timestamp.
2. **Review moderate ambiguous string choices earlier.** Preserve raw string
   scores ≥0.95. Otherwise check the first eight background-suppressed spectrogram
   frames, covering about 160 ms after the attack. A disagreeing alternative
   needs score ≥0.85. The same string head, allowed-position mask and full 250 ms
   harmonic features stay in use. This is an earlier spectral view, not a
   160 ms total-latency model. Only an accepted note's string/fret can change.

Equal windows give comparable frequency resolution for nearby bass pitches.
Agreement adds a second check before relaxing acceptance. Thresholds were chosen
during this development study, not calibrated on an independent session. No rule
names a G chord, particular pitch, expected pattern or recording.

Metadata records all three unchanged checkpoint hashes and policy settings.
Monitor, review and label suggestions share the factory. Suggested labels remain
uncertain until the user checks them.

## Timed replay: five unique recordings, 70 verified notes

Pairing uses attack time only, within ±50 ms . These are development recordings,
mostly same-session G patterns with model-assisted timing labels. The results
are comparisons, not estimates of general playing accuracy.

| Variant | Exact string/fret | Matched pitch correct | Misses | Extras |
|---|---:|---:|---:|---:|
| Current v2 | 62/70 | 66/70 | 4 | 1 |
| Earlier string view only | 63/70 | 66/70 | 4 | 1 |
| Spectral/context agreement only | 66/70 | 70/70 | 0 | 1 |
| **Combined v3** | **67/70** | **70/70** | **0** | **1** |
| Long pitch CNN + context agreement | 62/70 | 66/70 | 4 | 1 |
| Long pitch CNN without agreement | 55/70 | 59/70 | 3 | 1 |

| Recording | v2 exact | v3 exact | v3 extras |
|---|---:|---:|---:|
| Archived original 14-note take | 14/14 | 14/14 | 0 |
| Melody2 | 14/14 | 14/14 | 0 |
| Melody3, user-confirmed bass corrections | 11/14 | 12/14 | 0 |
| Melody4 | 14/14 | 14/14 | 0 |
| User-corrected 18:54 G take | 9/14 | 13/14 | 1 |

Three same-pitch string errors remain: Melody3 openD3 at 3.985/6.445 s is placed
on A fret5; corrected G take's openG3 at 3.220 s is placed on D fret5. This does
not imply string placement is always correct when pitch is correct elsewhere.
The unchanged extra at 4.125 s is absent from the user's verified labels and is
still counted. No label was re-added to improve the score. Unresolved 19:08 labels
and their exact19:11 audio duplicate remain excluded. Working labels/WAVs were
not edited.

## Wider checks

| Chart-aligned suite | v2 exact | v3 exact | v2 / v3 extra entries |
|---|---:|---:|---:|
| Twenty development exercise recordings | 152/172 | 154/172 | 6 / 6 |
| Four older regression recordings | 37/37 | 37/37 | 0 / 0 |

V3 emits 163 rather than 161 events on the 172-note suite. Its two additions improve
the chart score, but charts do not independently label attack times. Sequence
extras are not physical false-pluck counts. The neural/context alternative added
one older extra; standalone neural review also reduced older exact to 36/37.
Neither neural alternative was promoted.

All 132 tests passed, including eleven new checks of agreement safeguards,
impossible-string masking, waveform lookahead limits, target alignment and exact
checkpoint resume. The final factory reproduced prototype scores. CLI selection,
launcher/Picking routing and complete corrected-G review were checked offscreen,
without microphone/speakers. System fonts were loaded for screenshots; application
font settings were not changed.

The 250 ms post-attack requirement remains. Five-take mean audio-time delay was
255–258 ms , maximum265 ms with 16 ms blocks. Offline processing took0.83–1.04 s
per 10.5–13.4 s take on this machine. These exclude hardware/UI latency; native
UM2 performance under load was not tested. All 20 pre-existing weights/checkpoints
and 34 evaluation input identities were checked unchanged.

## Other tested approaches

Source-only spectral dictionaries used 649 isolated training clips and excluded
a whole 108-clip session. With **verified attack times supplied**, positive-change
NNLS, before/after NNLS activation differences and template correlation classified
50/70,42/70 and 59/70 pitches. These diagnostics omit detection/rejection and are
not end-to-end scores. Conditional timbre templates chose 44/70 strings with the
correct pitch supplied. Neither replaced the learned classifiers.

Two frequency-preserving pitch-attack CNNs were trained from scratch on CPU:
13,675 parameters/35 ms future and 21,523 parameters/155 ms future. Both used only
original isolated sources:649 training clips,108 held out from session
`20261117_123244`, with disjoint exact hashes. Synthetic sequences include quiet
targets, ringing, repeats, touches, noise and an82 Hz-like drone. No optimizer
used review or exercise audio.

The longer CNN reached synthetic held-session pitch-event F1 ≈0.887, but only 47/70
real pitches at supplied verified times (short model:8/70). The best synthetic
epoch was selected without review labels; real replay then rejected promotion.
Synthetic validation did not establish real accuracy. Longer context helped
learning but did not close the transfer gap. These trials do not establish that
pitch-specific attack networks are a dead end.

Earlier raw spectra, shortened harmonic windows and residual spectra were also
probed. Blanket residual string classification fixes some examples but breaks
others, so the exposed policy requires a strong alternate view.

## Next options, including larger departures

These are proposed experiments, not implemented features or guaranteed gains.

| Direction | Purpose and next experiment |
|---|---|
| **Checked real playing — highest priority** | Adapt using varied chords/patterns, pick/finger attacks, soft transitions and hard negatives. Resolve uncertain labels first. Split whole sessions and duplicates before training; reserve a new session for evaluation. More copies of the same G pattern add less information. |
| Same-pitch string training | Target openD/A-fret5, openG/D-fret5 and other equivalent positions under ringing. Fine-tune on controlled mixtures then real examples; measure each position rather than preferring open strings. |
| Joint onset/pitch/persistence heads | Separate attack timing from sustained pitch rather than asking one short frame to solve both. Improve low-frequency resolution and measure real transfer before promotion. |
| Per-string attack heads | Predict six string attacks, then condition fret/pitch decoding on playable positions. Requires varied real fingerings and honest same-pitch comparisons. |
| Adaptive windows | End evidence before the next detected pluck or compare early/late views. Train with those masks; abruptly shortening an old model is not a reliable substitute. |
| Calibration | Measure tuning offset, noise and recording conditions using known notes. Test session calibration without hiding quiet attacks. |
| Fingering/sequence model | Add a soft preference for plausible hand motion while preserving alternatives. Keep optional and test position changes; hard chord/open-string rules conceal errors. |
| Active labeling | Prioritize independent-view disagreements for human checks. Avoid turning the model's own predictions into verified training truth. |
| Transfer learning / teacher | Evaluate a stronger offline transcription model as a comparator or feature teacher, then adapt/distill a small CPU model. Check source coverage, license and latency. No large models/datasets were downloaded. |
| Physical separation | Separate string signals or add another sensor to reduce ambiguity itself. A separate hardware/design investigation, not a purchase recommendation or current implementation. |

Research inspiration: [Basic Pitch](https://arxiv.org/abs/2203.09893) reports a
lightweight joint onset/multipitch/note-activation formulation.
[FretNet](https://arxiv.org/abs/2212.03023) studies pitch contours grouped by string
and fret for tablature. They motivate experiments; they do not establish results
for this pickup, CPU or latency budget.

## Reproduction and artifacts

The following historical command requires restoring the
[archived attack-pitch source](../attack_pitch/README.md) into a separate checkout.
For current presets, `run_benchmark.py` remains available without the archive.
Use an unused report name:

```powershell
.\.venv\Scripts\python.exe -m experiments.attack_pitch.evaluate --variants baseline selected --fresh --report models/experiments/pitch_agreement_recheck.json
```

Gitignored artifacts under `models/experiments/`:

- `earlier_strings_results_v1.json`: frozen v2 and string-only ablation.
- `spectral_context_results_v1.json`: agreement-only/combined prototypes.
- `pitch_agreement_final_v1.json`: final factory, input/model/code hashes, full
  timed diagnostics, broader chart suite and old regressions.
- `attack_pitch_long_results_v1.json`: rejected neural runtime alternatives.
- `attack_dictionary_screen_v1.json`, `attack_pitch_*screen*.json`,
  `attack_string_screen_v1.json`, `attack_evidence_v1.json`: diagnostic probes.
- `attack_pitch_v1*`, `attack_pitch_long_v1*`, `attack_dictionary_v1.npz`:
  separate research weights, resumable checkpoints, manifests and dictionary.
- `accuracy_study_sources_v1.zip`: exact pre-promotion sources;
  `pitch_agreement_sources_v1.zip`: final source snapshot.
- `pitch_agreement_tests_v1.log`, `pitch_agreement_ui_validation_v1.json`,
  `pitch_agreement_validation_v1.json`: checks and integrity evidence.

Nothing was committed, pushed, published or automatically added to training.
The next generalization check is another session with different notes/positions.
