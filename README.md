# Guitar Analyzer

The main model is **Main: attack-aware pitch + peak selection (v6)** (`cnn_plucks_v6`), promoted on November 28, 2026 after the owner's live comparison and recorded evaluation. It is the default for fresh launcher settings, command-line monitor/review runs, accuracy benchmarks and standalone pluck-label suggestions. It supports single-note Picking with 250 ms of post-attack audio. Existing saved selections and legacy `--model` behavior are preserved; select Main v6 once if the launcher still has an older choice saved.

The previous main remains available as **Benchmark: pluck CNN + ringing cancellation (v4)** (`cnn_plucks_v4`). **Experimental: sensitive pluck detection (v5)** and the original **Benchmark: original DSP pitch + trained string/chord models** (`trained`, including chord modes) are also retained. Promotion changes selection and display names; it does not retrain networks or change the v6 policy/checkpoints. Model weights remain local and are not included on GitHub.

V6 lowers the detector cutoff to 0.55, selects stronger competing attack peaks within 80 ms, uses early pitch evidence after startup, and guards weak candidates against ringing. String features retain the full 250 ms window. [Design, measured comparisons and remaining tradeoffs](experiments/attack_refinement/README.md).

A real-time, string-aware guitar monitor. It listens to an acoustic guitar through a single pickup, works out which **string and fret** produced each note, and writes the result as tablature while you play.

Most pitch trackers only tell you *which note* sounded. On a guitar, the same pitch can come from several strings (A2 is the open A string or the 5th fret of the low E), so the monitor combines signal processing with small neural networks trained on single-note recordings to choose the string.

## Current status

The current five verified Development recordings contain 96 labeled plucks.
The same time-only ±50 ms comparison gives:

| Model | Correct string/fret | Missed plucks | Extra detections |
|---|---:|---:|---:|
| Main v6 | **92/96** | 2 | 1 |
| Sensitive v5 | 92/96 | 2 | 1 |
| Previous-main v4 benchmark | 89/96 | 5 | 1 |

V5 and v6 produce identical positions and timestamps on these five takes. The
earlier frozen study distinguishes them: v6 scores 162/172 chart positions with
three extras, v5 161/172 with six, and v4 155/172 with six. V6 also retains 70/70
checked positions with one extra and 37/37 older positions with none. These are
different development corpora, not independent general accuracy estimates.

The owner reports better live behavior with v6. A separate 471-attack synthetic
stress test still exposes a tradeoff: v6 has 27 extras versus v4's 13. Keep v4
for regression comparisons and check new sessions independently. Promotion is
a practical default choice for this setup, not a claim of universal superiority.
Use [Accuracy benchmark](docs/accuracy-benchmark.md) to measure the selected models.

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

The Model dropdown normally shows main v6, the v4 and original trained benchmarks,
and DSP baseline. Enable **Show experimental models** to compare sensitive v5 and
the earlier context/pluck v1–v3 experiments. Saved experimental choices remain
selected and automatically reveal those options.
All continuous/context CNN choices support Picking only. Select the original
trained benchmark for Chords/Auto. Existing explicit choices remain saved;
retired preset names migrate to their retained replacements.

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
| Accepted attacks, main v6 | 94/96 labeled attacks matched, two missed and one extra on the five verified Development takes |
| Pitch, main v6 | 93/96 labeled pitches correct on those takes; one matched wrong pitch |
| String/fret, main v6 | 92/96 exact positions; one correct-pitch/wrong-position error |
| Live tablature and sheet music (ASCII tab, MusicXML, PDF with notation over tab) | Working; rhythm is rounded to 8th notes and the key is guessed from the notes played |
| Chord shapes (original trained benchmark) | Separate legacy path with strum grouping, template fit and chord model; v6 does not support simultaneous plucks/chords |
| Buzz / muted-string detection | Removed; it didn't add anything useful |

## Hardware

- Acoustic guitar with a single pickup; current recordings use a soundhole magnetic pickup.
- Behringer UM2 (or any USB audio interface); the instrument (Hi-Z) input is channel 1 (0-based), shown as channel 2 in the launcher.
- 48 kHz audio. Windows 11 is the tested platform; on Windows the UM2 opens most reliably through the WDM-KS "Microphone (USB Audio CODEC)" entry. Device numbers change when hardware changes, so the launcher remembers the input by name, and `--device` accepts part of a name.
- Set the amp/interface gain so light plucks register; the pluck detector can't hear what never reaches it.

## Quick start

Select **Main: attack-aware pitch + peak selection (v6)** for live single-note
playing. Review can replay a saved file without microphone hardware. Compare
other retained presets through Accuracy benchmark; saved label suggestions are
always drafts until a human checks them.

Double-click **`Guitar Analyzer.bat`** with standard **64-bit CPython 3.12, 3.13 or 3.14** installed (except 3.14.1). First setup creates `.venv` and installs the hash-locked Windows CPU runtime from `requirements-cpu.lock.txt`. Every launch checks installed versions; interrupted setup retries on the next launch. Matching environments are reused without reinstalling packages. Python 3.14.2 is the locally tested reference; the Windows test workflow targets 3.12 and 3.14.

The normal installation excludes unused `torchvision` and the optional dataset
importer packages. Before running `import_hf_dataset.py`, install its additions:

```powershell
python -m pip install -r requirements-import.txt
```

The launcher repairs missing or mismatched runtime packages to the lock. Optional research/importer packages are retained. `requirements.txt` lists direct dependencies; refreshing the reference lock is a deliberate maintenance action.

Main v6 requires these three local checkpoints, which are deliberately gitignored:

```text
models/string_model.pt
models/experiments/context_notes.pt
models/experiments/pluck_cnn_v1.pt
```

A source-only clone does not include them or the recording datasets. Supply the
matching checkpoints separately or train them using the linked training guides.
DSP baseline remains usable without trained weights. Review/labeling details:
[recording guide](docs/review-recordings.md).

See [setup recovery, protected labels, diagnostics and the local demo](docs/reliability.md).
The private demo ZIP includes the three checkpoints and one checked Development
example, with file hashes. It is built locally and excluded from GitHub.

The launcher lets you pick the audio input once, then start:

- **Live monitor**: resizable fretboard, live tab and sheet music, with detected-pluck list, black activity/spectrum plots and event log in diagnostic tabs. Hold scrolling to inspect history while analysis continues; choose the visible time range or hide panels with Views. Each pluck flashes on the fretboard; `pluck ×2`, `×3`, etc. shows repeated detections. Space/F controls following, Ctrl+E exports all notes, F1 lists shortcuts.
- **Review / record audio**: open a WAV/FLAC or record/pause a take, then **Replay model [P]** through a fresh analyzer. Click the black recording waveform to listen around a yellow cursor, with adjustable before/after times, repeat, zoom, speed and a moving playback bar. Section listening pauses the existing model run without resetting its context. **Save WAV + notes** keeps original audio and replay details in separate `review_recordings/` folders. **Label actual plucks…** suggests attacks for new unlabeled takes; listen, correct and confirm them using the clickable label tab, black waveforms, Undo/Redo and keyboard shortcuts. Model predictions remain separate from checked labels. See [review recordings](docs/review-recordings.md).
- **Tuner**: chromatic cents needle in its own window (play one string). Shows the actual input/channel and signal level, with **Restart input** and **Minimum signal** for quiet notes (more negative values, such as -75 dBFS, allow quieter input). Startup checks that samples really arrive and retries another connection to the same UM2 if necessary. Close the live monitor first; the UM2 input usually cannot be shared.
- **Simulator monitor**: the same display driven by a synthetic guitar (no hardware needed).
- **Record training data**: one window for training clips (notes, chords and mistakes) and exercises (let-ring, chord progressions, normal/soft × slow/fast CNN validation, and repeated notes). See the [recording guide](docs/recording-guide.md). Exercise takes save full WAV/JSON pairs separately from training labels and are kept even when detection fails.
- **Accuracy benchmark**: compare selected models on verified pluck labels or a
  separate synthetic stress suite. Inspect missed/extra/wrong notes by recording
  and string/fret, jump to mistakes in Review, and save JSON/CSV reports.
  [Benchmark guide](docs/accuracy-benchmark.md).
- **Diagnostics**: save a local report of Python/package versions, checkpoint
  hashes and available audio devices. Startup errors and tool output persist in `logs/`.

Options in the launcher: **Model** and **Mode**. Main v6, v4/v5 and the earlier
continuous/context CNNs force Picking. DSP and the original trained benchmark support:

- **Picking**: every pluck is one note (recommended for now). A new onset can fire after 45 ms. Extra pitches in the same 100 ms window (notes ~20–30 ms apart) are tabbed as successive notes, not a chord.
- **Chords**: every swipe is one strum (flux hits within 150 ms of the first attack are merged). First-position shapes: C, G, D, Em, Am, E, A, F.
- **Auto**: decides from how many pitches are heard.

The regular modes can also be changed in the monitor window while playing; main v6 and the other continuous/context CNN presets stay locked to Picking.

## Command line

```powershell
# Monitor
python run_hmi.py                                       # simulated guitar
python run_hmi.py --source live --list-devices
python run_hmi.py --source live --device "USB Audio CODEC" --channel 1 --analyzer cnn_plucks_v6
python run_hmi.py --source file --file recording.wav --analyzer cnn_plucks_v6
python run_tuner.py --device "USB Audio CODEC" --channel 1
python run_review.py --device "USB Audio CODEC" --channel 1 --analyzer cnn_plucks_v6
python run_review.py --file recording.wav --analyzer cnn_plucks_v6
python run_benchmark.py --profiles cnn_plucks_v6 cnn_plucks_v4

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

Main v6 continuously detects attacks, then classifies each once 250 ms of
post-attack audio is available. It emits an accepted note after validation,
without a temporary DSP fret guess. Several attacks can be pending at once.
Training is separate; playing live does not update model weights.

```mermaid
flowchart TD
  subgraph audio [Audio in]
    pickup[UM2 pickup]
    sim[Simulator]
    wav[WAV or FLAC file]
  end

  pickup --> src[LiveSource]
  sim --> src2[SimulatedSource]
  wav --> src3[FileSource]
  src --> ring[Ring buffer]
  src2 --> ring
  src3 --> ring

  ring --> attacks[Continuous pluck CNN - 5 ms frames]
  attacks --> peaks[80 ms peak competition]
  peaks --> wait[Collect through onset plus 250 ms]
  wait --> pitch[Shared CNN - early pitch after startup]
  pitch --> strings[Full-window string and harmonic features]
  strings --> checks[Context, spectral evidence and repeat checks]
  checks --> cancel[Conditional ringing cancellation and string review]
  cancel --> guard[Weak-attack rise guard]
  guard --> tab[Accepted strike in TabSession]
  tab --> ui[Monitor UI]
  tab --> exp[ASCII / MusicXML / PDF]

```

The original trained benchmark retains its separate DSP/ChordNet/template path
for Auto/Chords. Its immediate guesses and later revisions are legacy behavior,
not the main v6 single-note pipeline.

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

  ds --> split[Original isolated clips split by source session]
  split --> mixtures[Synthetic attack and ringing mixtures]
  mixtures --> context[Context CNN training]
  mixtures --> detector[Continuous pluck CNN training]
  context --> cm[models/experiments/context_notes.pt]
  detector --> pm[models/experiments/pluck_cnn_v1.pt]
  sm --> live[Main v6]
  cm --> live
  pm --> live
  npz --> legacy[Original trained chord benchmark]
  cpt --> legacy

  takes --> evex[eval_exercises.py]
  sm --> evex
  ds --> evch[eval_chords.py]
  chtakes --> evch
  npz --> evch
  cpt --> evch
```

1. **Pluck detection**: a small CNN examines absolute band levels, relative spectrum and positive changes every 5 ms; v6 uses cutoff 0.55 and selects stronger nearby peaks within 80 ms. Detector lookahead is 120 ms and fits within the 250 ms classification wait.
2. **Pitch**: the shared CNN uses eight early spectral frames (about 160 ms) after startup. The first accepted note retains the full window. Normalization still uses the complete 250 ms window.
3. **String choice**: full-window spectral and harmonic features score trained positions compatible with the pitch; fret follows from the pitch and chosen string.
4. **Context and ringing**: existing repeat validation and before/after-context predictions can rescue candidates, with spectral checks. Ambiguous string choices may be reconsidered using a separately cleaned ringing waveform; saved input audio is unchanged.
5. **Acceptance**: candidates below detector score 0.60 require at least 4 dB pitch-energy rise unless an existing repeat validator confirmed the attack. Very close attacks can merge; simultaneous plucks are outside the current v6 scope.
6. **Tablature and sheet music**: `guitar_hmi/tab.py` builds the tab live. **Export tab** in the monitor saves ASCII tab, MusicXML (standard notation over a tab staff, opens in MuseScore and other notation programs) and a printable PDF engraved by [Verovio](https://www.verovio.org) (`guitar_hmi/sheet.py`) to `tabs/`. Any MusicXML file can be turned into a PDF with `python -m guitar_hmi.sheet file.musicxml`.

## Training

Training uses PyTorch on the CPU. Datasets and trained models are not stored in the repository (see `.gitignore`); rebuild them locally.

Rejected attack-pitch and conditional-string research, including their prototype
DSP helpers and six research-only tests, is preserved in a
[source archive](experiments/archive/failed_models_20261128.zip).
[Restoration instructions](experiments/attack_pitch/README.md) preserve historical
reproduction without keeping unsuccessful models in the active code tree.
Current inference, model trainers and policy comparisons remain available.

The shared note model commands below are complemented by the
[context-model training guide](experiments/context_notes/README.md) and
[continuous pluck training guide](experiments/pluck_cnn/README.md). V6 selects a
decision policy over these three existing checkpoints; promotion does not train
a new network. The legacy shared checkpoint lacks a complete embedded training
manifest, so its development/test provenance needs care when reporting scores.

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

For the current main pipeline, use the [Accuracy benchmark](docs/accuracy-benchmark.md):

```powershell
python run_benchmark.py --headless --profiles cnn_plucks_v6 cnn_plucks_v4
python -m experiments.evaluate_annotations --profiles cnn_plucks_v6 --report models/experiments/verified_v6_new.json
```

The following exercise/chord scripts and tables preserve earlier baseline
experiments. Their chart alignment, training history and task scope differ from
the current manually timed benchmark; do not merge these figures into one accuracy.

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
run_benchmark.py        compare selected models on verified recordings or synthetic stress
run_recorder.py         prompted recorder for labeled clips
record_exercise.py      let-ring and chord-progression recorder (`--chords`; exercises in guitar_hmi/exercises.py)
import_hf_dataset.py    Hugging Face dataset import
sim_benchmark.py        DSP analyzer vs. simulator ground truth
guitar_hmi/             monitor: analysis, model analyzer, chord fit, fingering, tab, UI, audio sources
Training/               data loading, features, models, training and evaluation scripts
```

Training modules use explicit package imports. Both existing direct commands such
as `python Training/Training.py --help` and `python -m Training.Training --help`
are supported, including when the direct script is launched from another folder.
Only direct-script compatibility needs a guarded path bootstrap; normal model
imports leave Python's module search path unchanged.

For maintenance, model definitions live in `guitar_hmi/analyzer_options.py`'s
`PRESETS` registry. The labeler separates its layout, edit history and section
listening into `annotation_layout.py`, `annotation_history.py` and
`annotation_preview.py`; `records.py` documents existing JSON record types.
Windows own and explicitly release their background/audio/graph resources.

Run the regression suite from the project folder:

```powershell
python -m unittest discover -s tests
```

**String numbering:** `labels.csv` and the training code use string 1 = high E to 6 = low E. Inside `guitar_hmi`, string index 0 = low E.

## Roadmap

1. Keep a frozen v6 baseline and verify it on new sessions excluded from training and policy tuning.
2. Improve fast string changes, rapid repeats and false-detection behavior while tracking misses and extras separately.
3. Preserve clear source/checkpoint/data manifests and make a reproducible CPU package with separately supplied weights/data.
4. Explore broader fret coverage, simultaneous plucks and expressive techniques as separate future work; keep the existing chord benchmark available.

## Credits

**Data.** Extra single-note clips come from [Guitar Single-Note Recordings](https://huggingface.co/datasets/collegefishiesd/guitar-fretboard-notes) by [collegefishiesd](https://huggingface.co/collegefishiesd) (CC BY-SA 4.0): two players, acoustic and electric, sources `deb`, `eqm` / `eqm2`, and `ele` / `ele_natural`. Your own pickup recordings stay local (`dataset/`, `dataset_ringing/`) and are not in this repository.

**Engraving.** Live sheet music and the printable PDF are engraved by [Verovio](https://www.verovio.org) (LGPL).
