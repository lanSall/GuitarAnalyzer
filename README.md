# Guitar Analyzer

The main model is **Main: pluck CNN + ringing cancellation (v4)** (`cnn_plucks_v4`), now the default for new launcher settings and CLI runs. It supports Picking with 250 ms of post-attack audio. The previous **Benchmark: original DSP pitch + trained string/chord models** (`trained`) remains available, including chord modes. Explicit saved choices and legacy `--model` selection are preserved. Model weights remain local and are not included on GitHub.

Optional **Experimental: sensitive pluck detection (v5)** recovers more fast exercise notes (161/172 versus 155/172) but regresses some G-repeat cases. Main v4 stays recommended. [Comparison and limitations](experiments/context_decisions/MAIN_V4_SENSITIVITY.md).

Optional **Experimental: attack-aware pitch + peak selection (v6)** is the latest saved accuracy candidate: 162/172 chart positions with three extras, compared with main v4’s 155/172 with six. Checked 70/70 and older 37/37 positions remain, with their existing extra counts. Main v4 remains the default: v6 produced more false detections in an additional synthetic stress test and still needs live testing. [Study and tradeoffs](experiments/attack_refinement/README.md).

A real-time, string-aware guitar monitor. It listens to an acoustic guitar through a single pickup, works out which **string and fret** produced each note, and writes the result as tablature while you play.

Most pitch trackers only tell you *which note* sounded. On a guitar, the same pitch can come from up to three strings (A2 is the open A string or the 5th fret of the low E), so the monitor combines signal processing with small neural networks trained on single-note recordings to choose the string.

## Current status

The newest Model choice is **Main: pluck CNN + ringing cancellation (v4)**
(`cnn_plucks_v4`). It gives uncertain string choices a view with stable old
ringing removed. Against v3, five checked takes improve **67/70 → 70/70** exact
string/fret positions. All 70 labeled attacks are matched, with the same one
extra output. Broader chart-aligned exercises improve **154/172 → 155/172**,
six extra entries in both; older regression remains **37/37** without extras.
The 250 ms audio requirement remains, with extra computation for cancellation.
These are development results, mostly G patterns, not general accuracy. The
stress test still finds some damaged string choices. Previous options remain.
See [design, comparisons and limitations](experiments/context_decisions/RINGING_CANCELLATION.md).

The earlier **Experimental: pluck CNN + pitch agreement** (`cnn_plucks_v3`)
remains available. See [its study and wider research options](experiments/context_decisions/PITCH_AGREEMENT.md).

The earlier **Experimental: pluck CNN + context decisions** (`cnn_plucks_v2`)
remains available for comparison. See [its design and validation](experiments/context_decisions/README.md).

The **Experimental: before/after-context rescue** Model option adds a separately
trained context CNN for new notes over ringing strings. It keeps accepted repeat-
mode predictions and uses context only for rejected candidates. Development replay
improves 137/172 to 144/172 positions, with 0 extra sequence entries and the older 37/37
regression result preserved. See [context model design, training and limits](experiments/context_notes/README.md).

The original continuous Model choice is **Experimental: always-listening pluck CNN**. It
continuously detects attacks and uses the shared/context models for pitch and
string. The first manually timed recording improved from 7/14 to 12/14 correct
positions with no extra tab entries. Broader recordings still produce extra
outputs. See [results and limitations](experiments/pluck_cnn/README.md).

Fresh November 26 recordings expose remaining limitations: the regular CNN scored
86/172 exact string/fret positions, and the soft-playing preset 127/172. Slow soft
repeats improved substantially, while rapid low-E repeats and changing notes still
fail. See [fresh validation results and limitations](experiments/FRESH_VALIDATION_20261126.md).
The earlier 37/37 exercise result should not be treated as general accuracy.

The Model dropdown has five choices: **DSP baseline**, **DSP pitch + trained
string/chord models**, **Experimental: before/after-context rescue**,
**Experimental: always-listening pluck CNN**, plus **Experimental: pluck CNN +
context decisions**. The experimental choices support
Picking only. The earlier regular/soft/repeated-note CNN presets were consolidated
into context rescue, which retains their useful soft/repeat rules. Saved launcher
preferences migrate automatically; an existing always-listening selection stays selected.

An offline [DSP versus CNN pitch comparison](experiments/PITCH_COMPARISON.md)
tests the existing model's pitch head at the same DSP event times. On the current
37-note exercise set, it corrected all three DSP pitch errors; fresh-session
validation is still needed. This comparison does not change live inference.

The [pitch-specific specialist experiment](experiments/pitch_specialists/README.md)
was retired on November 26: it offered no accuracy gain over the shared model.
Its code and weights, including the matched comparison checkpoint, were deleted.
Historical results are retained; training/review recordings and active model weights
were preserved.

The project is being deliberately narrowed. The current focus is **single notes in first position (frets 0–5)** on one acoustic guitar, and in particular **notes plucked while other strings are still ringing**, the biggest source of errors in live testing.

| Part | State |
|---|---|
| Pluck detection (spectral flux) | Finds 99% of plucks in real let-ring exercises, including soft ones over ringing strings |
| Pitch (DSP, ringing subtracted) | 88% right on real let-ring exercises; the misses are mostly octave and two-octave errors |
| String/fret model (single notes) | Trained on single notes plus notes cut from let-ring exercises; on held-out exercise takes every note with the right pitch got the right string |
| Live tablature and sheet music (ASCII tab, MusicXML, PDF with notation over tab) | Working; rhythm is rounded to 8th notes and the key is guessed from the notes played |
| Chord shapes (template fit and chord model) | Mixed-strum test ~82% exact on this guitar. Live Chords mode groups a swipe into one event. Score real progressions with `record_exercise.py --chords` then `eval_chords.py --recorded` |
| Buzz / muted-string detection | Removed; it didn't add anything useful |

## Hardware

- Acoustic guitar with a piezo / contact pickup.
- Behringer UM2 (or any USB audio interface); the instrument (Hi-Z) input is channel 1 (0-based), shown as channel 2 in the launcher.
- 48 kHz audio. Windows 11 is the tested platform; on Windows the UM2 opens most reliably through the WDM-KS "Microphone (USB Audio CODEC)" entry. Device numbers change when hardware changes, so the launcher remembers the input by name, and `--device` accepts part of a name.
- Set the amp/interface gain so light plucks register; the pluck detector can't hear what never reaches it.

## Quick start

An additional prototype is available in Model: **Experimental: always-listening
pluck CNN**. It scans audio continuously for attacks, then uses the existing
pitch/string models. On the first manually timed take, correct positions improved
from 7/14 to 12/14 with no extra tab entries. Other development recordings still
produce extra outputs, so it remains opt-in. See the [continuous pluck experiment](experiments/pluck_cnn/README.md)
for results, limits and training/resume commands.

Double-click **`Guitar Analyzer.bat`**. On first run it creates a Python virtual environment (`.venv`) and installs `requirements.txt`, then opens the launcher. Python 3.10 or newer is required.

The launcher lets you pick the audio input once, then start:

- **Live monitor**: resizable fretboard, live tab and sheet music, with detected-pluck list, black activity/spectrum plots and event log in diagnostic tabs. Hold scrolling to inspect history while analysis continues; choose the visible time range or hide panels with Views. Each pluck flashes on the fretboard; `pluck ×2`, `×3`, etc. shows repeated detections. Space/F controls following, Ctrl+E exports all notes, F1 lists shortcuts.
- **Review / record audio**: open a WAV/FLAC or record/pause a take, then **Replay model [P]** through a fresh analyzer. Click the black recording waveform to listen around a yellow cursor, with adjustable before/after times, repeat, zoom, speed and a moving playback bar. Section listening pauses the existing model run without resetting its context. **Save WAV + notes** keeps original audio and replay details in separate `review_recordings/` folders. **Label actual plucks…** suggests attacks for new unlabeled takes; listen, correct and confirm them using the clickable label tab, black waveforms, Undo/Redo and keyboard shortcuts. Model predictions remain separate from checked labels. See [review recordings](docs/review-recordings.md).
- **Tuner**: chromatic cents needle in its own window (play one string). Shows the actual input/channel and signal level, with **Restart input** and **Minimum signal** for quiet notes (more negative values, such as -75 dBFS, allow quieter input). Startup checks that samples really arrive and retries another connection to the same UM2 if necessary. Close the live monitor first; the UM2 input usually cannot be shared.
- **Simulator monitor**: the same display driven by a synthetic guitar (no hardware needed).
- **Record training data**: one window for training clips (notes, chords and mistakes) and exercises (let-ring, chord progressions, normal/soft × slow/fast CNN validation, and repeated notes). See the [recording guide](docs/recording-guide.md). Exercise takes save full WAV/JSON pairs separately from training labels and are kept even when detection fails.
- **Benchmark**: score the DSP analyzer against the simulator's ground truth.

Options in the launcher: **Model** (DSP, trained string/chord models, context rescue, always-listening pluck CNN, or pluck CNN + context decisions) and **Mode**. Experimental choices force Picking; the regular choices support:

- **Picking**: every pluck is one note (recommended for now). A new onset can fire after 45 ms. Extra pitches in the same 100 ms window (notes ~20–30 ms apart) are tabbed as successive notes, not a chord.
- **Chords**: every swipe is one strum (flux hits within 150 ms of the first attack are merged). First-position shapes: C, G, D, Em, Am, E, A, F.
- **Auto**: decides from how many pitches are heard.

The regular modes can also be changed in the monitor window while playing; experimental modes stay locked to Picking.

## Command line

```powershell
# Monitor
python run_hmi.py                                       # simulated guitar
python run_hmi.py --source live --list-devices
python run_hmi.py --source live --device "USB Audio CODEC" --channel 1 --model --mode picking
python run_hmi.py --source file --file recording.wav --model
python run_tuner.py --device "USB Audio CODEC" --channel 1
python run_review.py --device "USB Audio CODEC" --channel 1 --model --mode picking
python run_review.py --file recording.wav --analyzer cnn_context

# Labeled training clips (prompted)
python run_recorder.py --source live --device "USB Audio CODEC" --channel 1

# Let-ring exercises with known tab, for scoring and training on notes over ringing strings
python record_exercise.py --device "USB Audio CODEC" --channel 1

# First-position chord progressions (C G Am F, G D Em C, and a walk of all eight)
python record_exercise.py --chords --device "USB Audio CODEC" --channel 1
```

**Recording tips**

- In the clip recorder, keep **Shuffle** on: it records one take of every position per round, so each position is heard across the whole session instead of in one burst. To add takes to positions that already have plenty, uncheck "Only record what's still missing".
- For the let-ring exercises, play about **one note per second** and let every note ring into the next. The recorder warns when notes were more than 2 s apart, since the earlier strings will have faded and the take no longer tests ringing.

Close the monitor before recording; the UM2 input usually can't be shared between programs.

## How it works

Audio is analyzed twice: immediately at the pluck (DSP, so the display is not blank) and again 250 ms later (trained models can revise the string or the whole chord). Training is a separate loop that writes the `.pt` / `.npz` files the live path loads.

```mermaid
flowchart TD
  subgraph audio [Audio in]
    piezo[UM2 piezo]
    sim[Simulator]
    wav[WAV or FLAC file]
  end

  piezo --> src[LiveSource]
  sim --> src2[SimulatedSource]
  wav --> src3[FileSource]
  src --> ring[Ring buffer]
  src2 --> ring
  src3 --> ring

  ring --> flux[FluxOnsetDetector]
  flux --> group[Group onsets in Chords mode]
  group --> sub[Subtract pre-pluck spectrum]
  sub --> pitch[DSP multi-pitch]
  pitch --> dsp[DSP string and fret guess]
  dsp --> tab[TabSession]
  tab --> ui[Monitor UI]
  tab --> exp[ASCII / MusicXML / PDF]

  pitch --> wait[Wait 250 ms]
  wait --> mode{Picking or chords?}
  mode -->|note| net[StringPredictor / NoteNet]
  net --> vit[FingeringTracker]
  vit --> tab
  mode -->|strum| chord[ChordNet or ChordFitter]
  chord --> tab
```

```mermaid
flowchart TD
  rec[Clip recorder] --> ds["dataset/"]
  ex[Exercise recorder] --> takes["dataset/exercises/"]
  ch[Chord exercise recorder] --> chtakes["dataset/chord_exercises/"]
  hf[Hugging Face import] --> dshf["dataset_hf/"]
  takes --> cut[exercise_clips.py]
  cut --> ringd["dataset_ringing/"]

  ds --> train[Training.py]
  ringd --> train
  dshf --> train
  train --> sm["models/string_model.pt"]

  ds --> tmpl[templates.py]
  tmpl --> npz["models/chord_templates.npz"]
  ds --> mix[StrumMixer + train_chords.py]
  mix --> cpt["models/chord_model.pt"]

  sm --> live[ModelAnalyzer]
  npz --> live
  cpt --> live

  takes --> evex[eval_exercises.py]
  sm --> evex
  ds --> evch[eval_chords.py]
  chtakes --> evch
  npz --> evch
  cpt --> evch
```

1. **Pluck detection**: spectral flux over 24 bands per octave (60 Hz–8 kHz) against an adaptive threshold marks each attack, so a new note stands out even while other strings ring; the attack is then pinned to the first sharp high-frequency rise (`guitar_hmi/analysis.py`, `FluxOnsetDetector`).
2. **Pitch**: the spectrum from just before the pluck is subtracted from the one just after, so strings that were already ringing drop out; an iterative harmonic-salience search then finds the new pitches, and only pitches that got louder at the pluck count.
3. **String choice**: for single notes, the trained string model (`Training/model.py`, run through `Training/predictor.py`) reads a log-band spectrogram and harmonic features of the first 250 ms after the pluck and scores each string that can play the pitch.
4. **Fingering context**: a short Viterbi tracker (`guitar_hmi/fingering.py`) prefers hand positions that are physically comfortable given the previous notes, and can revise earlier notes.
5. **Chords**: in Chords mode, flux hits within 150 ms of the first attack become one event. A non-negative fit of measured per-position spectra (`guitar_hmi/chord_fit.py`) or a per-string chord model trained on strums mixed from single notes (`Training/chords.py`, last string sometimes dropped) then replaces the DSP guess with a playable shape.
6. **Tablature and sheet music**: `guitar_hmi/tab.py` builds the tab live. **Export tab** in the monitor saves ASCII tab, MusicXML (standard notation over a tab staff, opens in MuseScore and other notation programs) and a printable PDF engraved by [Verovio](https://www.verovio.org) (`guitar_hmi/sheet.py`) to `tabs/`. Any MusicXML file can be turned into a PDF with `python -m guitar_hmi.sheet file.musicxml`.

## Training

Training uses PyTorch on the CPU. Datasets and trained models are not stored in the repository (see `.gitignore`); rebuild them locally.

```powershell
python import_hf_dataset.py                 # Hugging Face clips -> dataset_hf/
python Training\Training.py                 # cross-validate, one guitar held out at a time
python Training\exercise_clips.py           # let-ring exercise takes -> labeled clips in dataset_ringing/
python Training\Training.py --save          # train the string model -> models/string_model.pt
python Training\templates.py                # chord templates -> models/chord_templates.npz
python Training\train_chords.py --save      # chord model -> models/chord_model.pt
```

- **Data**: own recordings (`dataset/`, from the recorder), notes cut from the let-ring exercises (`dataset_ringing/`, read automatically when present), and the acoustic guitars from the Hugging Face set. Each source counts as one "guitar group" for cross-validation. `hf_deb` is a reserved test guitar that is never trained on.
- **Why the exercise clips matter**: single-note clips never contain other strings ringing. Trained on those alone, the model put open A on the low E's 5th fret whenever the low E was still sounding. Notes cut from the exercises fixed that. `exercise_clips.py` only keeps notes the DSP heard at the right pitch, so a misheard note never becomes a mislabeled clip.
- **Keep a test set**: string training now excludes exercise take 3 by default (`--holdout-takes 3`) and always excludes the reserved `hf_deb` guitar from training. This applies even when `dataset_ringing` contains all three takes. `--holdout-takes 2 3` reserves more takes; an empty `--holdout-takes` explicitly uses all exercise takes. Evaluation checks the saved source-take manifest and rejects known overlap unless `--allow-training-overlap` is requested for a regression check. Older models without provenance print an unverified-score warning; selecting `--takes 3` alone does not prove independence.

String training writes an atomic epoch checkpoint beside the saved model, for example
`models/string_model.checkpoint.pt`. To resume an interrupted run, repeat the original
dataset and training options and add:

```powershell
python Training\Training.py --save --resume models/string_model.checkpoint.pt
```

`--epochs` is the original total, not the number of additional epochs. Resume restores the
optimizer, learning-rate schedule, and random state and requires matching clips and settings.
An interrupted partial epoch is repeated from the last completed epoch. Use `--checkpoint PATH`
to choose another checkpoint location. Existing inference models are backed up before replacement;
old inference-only `.pt` files cannot resume training.
- **Electric guitars**: the electric Hugging Face guitars are left out by default because the monitor listens to an acoustic. Add `--include-electric` to any training script to use them.
- **Fret range**: frets above `--max-fret` (default 5) are excluded.
- **Augmentation**: pitch warp, EQ, noise and mains hum.

## Evaluation

```powershell
python Training\eval_exercises.py                  # score recorded let-ring exercises
python Training\eval_exercises.py --takes 3        # only take 3 (the take left out of training)
python Training\eval_exercises.py --synthetic 60   # random let-ring sequences mixed from your clips
python Training\eval_exercises.py --analyzer dsp   # DSP baseline without the string model
python Training\eval_chords.py                     # template fit vs. chord model (mixed strums)
python Training\eval_chords.py --recorded          # replay recorded chord progressions
python Training\eval_chords.py --recorded --takes 3
python sim_benchmark.py --events 200 --seed 1      # DSP analyzer on the simulator
```

`eval_exercises.py` replays each take in picking mode, lines the tabbed notes up with the expected notes, and reports how many notes were found and how many had the right pitch and the right string and fret. It breaks these down by what was ringing when each note was plucked: nothing, other strings, or other strings sharing overtones (unison, fifth, octave).

Real let-ring exercises (12 takes, 111 notes, most plucked over one to three ringing strings):

| Version | Found | Right pitch | Right string + fret |
|---|---|---|---|
| Old pluck detector, no ringing subtraction, earlier model | 80% | 60% | 41% |
| Flux pluck detector + ringing subtraction | 99% | 88% | 77% |

Training on exercise clips, scored only on held-out takes:

| Test | Before | After |
|---|---|---|
| Take-3 exercise runs (37 notes, model trained on takes 1–2) | 78% | 92% |
| Synthetic let-ring sequences, frets 0–5 at random (480 notes, held-out half) | 89% | 90% |

On the held-out takes, every note with the right pitch also got the right string. The remaining errors are pitch errors, mostly a high-string note read an octave or two low.

## Project layout

```
Guitar Analyzer.bat     one-click start (creates .venv on first run)
launcher.py             start-up window for every tool
run_hmi.py              real-time monitor
run_tuner.py            chromatic tuner (separate window; same audio input)
run_review.py           record/pause a take, replay through a fresh analyzer (tab only)
run_recorder.py         prompted recorder for labeled clips
record_exercise.py      let-ring and chord-progression recorder (`--chords`; exercises in guitar_hmi/exercises.py)
import_hf_dataset.py    Hugging Face dataset import
sim_benchmark.py        DSP analyzer vs. simulator ground truth
guitar_hmi/             monitor: analysis, model analyzer, chord fit, fingering, tab, UI, audio sources
Training/               data loading, features, models, training and evaluation scripts
```

**String numbering:** `labels.csv` and the training code use string 1 = high E to 6 = low E. Inside `guitar_hmi`, string index 0 = low E.

## Roadmap

Done: let-ring exercise recorder and scorer, spectral-flux pluck detection, ringing subtraction before the pitch search, and training the string model on notes cut from the exercises.

1. Record three takes of the chord progressions (`record_exercise.py --chords`) and score with `eval_chords.py --recorded --takes 3`.
2. Fine-tune ChordNet on real strums only if take-3 names/shapes are still weak; keep take 3 held out.
3. Picking pitch errors (octave / still-ringing) stay frozen until chords have a real-strum number.
4. Then the rest of the voicing library, and beyond first position.

## Credits

**Data.** Extra single-note clips come from [Guitar Single-Note Recordings](https://huggingface.co/datasets/collegefishiesd/guitar-fretboard-notes) by [collegefishiesd](https://huggingface.co/collegefishiesd) (CC BY-SA 4.0): two players, acoustic and electric, sources `deb`, `eqm` / `eqm2`, and `ele` / `ele_natural`. Your own piezo recordings stay local (`dataset/`, `dataset_ringing/`) and are not in this repository.

**Engraving.** Live sheet music and the printable PDF are engraved by [Verovio](https://www.verovio.org) (LGPL).
