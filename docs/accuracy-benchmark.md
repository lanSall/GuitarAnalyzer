# Accuracy benchmark

Use **Accuracy benchmark** in the launcher to compare models on the same audio.
The launcher's selected model is checked initially; check additional models to
compare them. The benchmark uses single-note **Picking** for every model so
their counts are comparable. It does not train models or change their weights.

The launcher's **Show experimental models** checkbox controls its dropdown only.
The benchmark still lists all retained presets for direct comparisons.

Main v6 (`cnn_plucks_v6`) is the default when no explicit model is supplied.
Previous-main v4 (`cnn_plucks_v4`) remains a selectable benchmark; saved launcher
choices are preserved. The v6 promotion changes defaults/names, not predictions
or weights. V5/v6 tie on the current five verified takes; other recordings can
distinguish them, so retain misses/extras and per-take results.

## Check your recordings

1. Choose **Verified recordings**, the default. The folder starts at
   `review_recordings`. Browse/Scan can choose another collection.
2. Keep **Development recordings** selected while improving the analyzer.
   Only switch to **Holdout — final check only** for a deliberate reserved-set
   evaluation. Neither category proves independence from training or prior tuning.
3. Select the takes to include and press **Run benchmark**. Only valid, verified
   annotations are offered. Finish checking and saving draft takes in
   **Review / record audio → Label actual plucks** before including them.
4. Compare the model rows, then inspect **Mistakes**, **By string / fret** and
   **By recording / scenario**. Select a mistake and press **Review selected
   mistake** to open that WAV with the scored model and the listening cursor at
   its timestamp. This does not start playback automatically.

The benchmark counts exact duplicate decoded audio once, even if WAV headers or
encoding differ. If copies have conflicting checked labels, select one or correct
the labels. Overlapping verified original/trimmed takes also require unchecking
one; the same playing should not inflate the total. Copies are never deleted.
Takes with invalid annotations are listed in the scan-status tooltip and excluded
from the offered list. Changing audio, labels or loaded weights during a run
rejects the report; run it again after finishing those edits.

## Read the scores

| Result | Meaning |
|---|---|
| Exact / expected | Correct string **and** fret, divided by all labeled plucks, including missed attacks |
| Pitch / expected | Correct musical pitch, divided by all labeled plucks; the string/fret may still be wrong |
| Missed | Labeled attacks with no prediction within the time tolerance |
| Extra | Predictions that do not match any labeled attack |
| Wrong pitch | A prediction matches an attack in time but plays a different pitch |
| Wrong string/fret | The pitch matches but the exact position does not |
| Delay ms | Mean audio decision delay from the analyzer's estimated onset; excludes interface, speaker and UI buffering |
| Speed | Audio duration divided by processing time; excludes model loading |
| Timing error | Mean absolute difference between matched label and predicted attack times |

Matching defaults to **±50 ms** and uses time alone. Pitch and string/fret never
choose which prediction matches a label. Final tab entries are scored after
model revisions, so a provisional DSP guess and its later CNN correction are not
counted as two played notes. Close attacks can still be ambiguous inside the
tolerance; use the same tolerance for comparisons.

Correct / expected and extras are separate: **70/70 with one extra** still has
one false detection. The JSON report also includes onset and position precision/
recall, extras per minute, exact settings/checkpoint hashes, source/annotation
hashes, source-code hashes, individual predictions and label-assistance history.
Model-assisted labels still need human checking and can retain suggestion bias.

## Synthetic stress test

Choose **Synthetic stress test** for a separate, repeatable test without hardware
or recordings. Each run includes normal plucks, softer plucks, fast string
changes, repeated notes, notes over ringing strings and a quiet section for
false detections. It uses frets 0–5 on all six strings, with the same generated
samples and ground truth for every selected model. Replucking a string stops its
old voice. The default is 24 attacks per played scenario, plus the quiet section;
the seed and scenario size are adjustable and recorded.

Synthetic timbre differs from the actual guitar and pickup. Keep these results
separate from verified recording results; they help expose regressions and weak
conditions but do not establish real-world accuracy. This suite does not score
simultaneous plucks or chord recognition. The older `sim_benchmark.py` command
remains available as its original DSP-only note/chord simulator check; the
launcher now opens this expanded tool.

## Reports and command line

Completed runs automatically save a new JSON report under `models/benchmarks`.
**Open report folder** locates it. **Export mistakes CSV…** saves the model, take,
time, expected/predicted position and result for each error. Use new filenames;
existing reports/CSVs are preserved. Cancel stops a run without saving a partial
report. If automatic saving fails, the completed results stay visible and CSV
export remains available. Recordings and annotations are never written by the
benchmark. Models, reports and recordings remain local/gitignored.

```powershell
# Open the window with the launcher's main model selected
python run_benchmark.py --analyzer cnn_plucks_v6

# Compare verified Development recordings without opening a window
python run_benchmark.py --headless --profiles cnn_plucks_v6 cnn_plucks_v4

# Use just one checked recording
python run_benchmark.py --headless --profiles cnn_plucks_v6 --files "review_recordings/TAKE/audio.wav"

# Separate synthetic comparison with a repeatable seed
python run_benchmark.py --headless --source synthetic --profiles dsp cnn_plucks_v6 --events 24 --seed 1

# A deliberately reserved final check; never combined with Development scores
python run_benchmark.py --headless --partition holdout --profiles cnn_plucks_v6 --report models/benchmarks/final_check.json
```

Restart the launcher to load the updated tool button in an already-running app.
