# Record training data and evaluation exercises

For free playing and saving the exact audio you test a model on, use **Review / record audio → Save WAV + test notes**. These snapshots go to separate `review_recordings/` folders and are not training clips or labeled exercise takes. See [review recordings](review-recordings.md).

Open **Record training data** in the launcher. Close other tools using the UM2
first. The selected input/channel is shared by both recorder tabs; model selection
does not affect recording.

## Training clips

The **Training clips** tab keeps the existing four recording modes: single notes,
isolated chords, muted/buzz notes, and chords with a muted/buzz string. Choose
strings/frets or chord shapes, takes per position, clip length and output folder.
These recordings use the existing onset/pitch quality checks and `labels.csv`.
Training currently selects clean, passing note/chord clips; mistake modes remain
available for data collection rather than being automatically used by every model.

## Exercises & validation

Select a regimen and tick the exercises you want:

| Regimen | Contents | Default folder under the dataset |
|---|---|---|
| Let-ring single-note exercises | Open strings, C arpeggio, G/D arpeggios, octaves | `exercises/` |
| Chord progressions | Cowboy C/G/Am/F, folk G/D/Em/C, eight-shape walk | `chord_exercises/` |
| CNN validation | The let-ring exercises at four strength/speed conditions | `cnn_validation/` |
| Repeated-note validation | Eight repeated low E, G, or high-E fret-2 plucks, four conditions | `repeat_validation/` |

Let-ring/chord sessions default to three repetitions and one note/strum per
second. You can adjust the pace. Validation sessions default to one repetition
of each condition:

| Take | Strength | Pace |
|---|---|---|
| 1 | Normal | 1 note/second |
| 2 | Soft | 1 note/second |
| 3 | Normal | 4 notes/second |
| 4 | Soft | 4 notes/second |

Additional repetitions repeat those conditions as takes 5–8, etc. Pick Fingers,
Pick, or Thumb to label your technique, then **Start exercise session**.

For each take:

1. Read the displayed tab or chord chart, strength and pace.
2. Click **Record take** and wait for the two-second count-in.
3. Play the sequence in order, letting notes ring. The screen shows the current
   item number as a visual pace cue. No click is played into the recording.
4. Leave two seconds after the last note, then click **Finish recording**.
5. **Keep take** if you played the chart correctly, even if notes were very soft.
   **Redo take** for playing mistakes, clipping, or interrupted capture.

**Skip take** advances without saving. **End session** keeps confirmed recordings
and preserves any unconfirmed audio as a `.partial.wav` for recovery. Partial
recordings have no expected-sequence JSON and are not scored automatically.
Recordings stop after ten minutes; a ring-buffer overflow disables Keep and asks
for a redo. The other recorder tab is disabled while a session is in progress.

These exercises use continuous recording rather than waiting for a detected
pluck. Missing a soft attack therefore cannot prevent the audio from being saved.
The WAV is saved as floating-point audio, preserving quiet samples. Clipping is
reported as a warning. The chart is expected ground truth, so redo actual playing
mistakes rather than confirming incorrect labels.

Each confirmed take saves a WAV plus JSON in a unique session subfolder. JSON
includes the expected notes/chord shapes, condition, technique, requested pace,
count-in, duration, peak and input. Pace cues are guidance, not measured ground-truth
onset timestamps. Validation is single-note playing; simultaneous pinches are not
included.

Exercise/validation audio is **not added to `labels.csv` or automatically trained
on**. Score fresh recordings before intentionally converting any into training
clips. Existing command-line `record_exercise.py` remains available.

Examples for evaluation from the project root:

```powershell
.venv\Scripts\python.exe -m experiments.evaluate_cnn_live --dir dataset/cnn_validation --takes 1 2 3 4 --report models/experiments/fresh_validation.json
.venv\Scripts\python.exe -m experiments.evaluate_cnn_live --dir dataset/repeat_validation --takes 1 2 3 4 --report models/experiments/fresh_repeats.json
.venv\Scripts\python.exe Training/eval_chords.py --recorded --dir dataset/chord_exercises --takes 3
```

Point `--dir` at one session subfolder to score only that session. With more than
one validation repetition, include its additional take numbers when evaluating.
The command-line evaluator defaults to take 3; that alone does not score all four
strength/speed conditions. Keep these recordings out of training until scored.

Direct GUI launch can preselect the exercise tab:

```powershell
.venv\Scripts\python.exe run_recorder.py --device "USB Audio CODEC" --channel 1 --regimen validation
```

Other `--regimen` choices are `clips`, `ringing`, `chords`, and `repeats`.
The simulator recorder also opens both tabs; its synthetic cues are a UI smoke
test, not a validation of human soft-playing dynamics or exact timing.
