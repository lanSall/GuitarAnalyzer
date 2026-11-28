# Review and save model tests

Label saves now detect conflicts between windows and retain unsaved edits in
separate recovery drafts. Use **Recover draft…** in the labeler to load a matching
draft as unverified edits. See [label protection and recovery](reliability.md#conflicting-saves-and-recovery-drafts).

Choose a Model in the launcher, then open **Review / record audio**. This combines the old Review recording and Play a recording tools.

Choose **Main: attack-aware pitch + peak selection (v6)** (`cnn_plucks_v6`) for
single-note Picking. Fresh launcher/CLI defaults use v6; an existing saved choice
is preserved, so select it explicitly when upgrading from another preset. Review
and label suggestions use the selected continuous model and record its three
checkpoint identities/settings. Standalone label suggestions and the fallback
for noncontinuous models use main v6. Suggestions remain drafts until checked;
review audio is not automatically added to training.

The former main is retained as **Benchmark: pluck CNN + ringing cancellation (v4)**.

The launcher normally shows main v6, v4, the original trained benchmark and DSP.
Use **Show experimental models** for earlier context/pluck presets; saved
experimental selections remain available and are revealed automatically.
Optional **Experimental: sensitive pluck detection (v5)** is also available. On the
five verified Development takes, v5 and v6 tie at 92/96 positions with one extra;
v4 has 89/96 with one extra. V6 was promoted after the owner's better live
experience; its policy/weights are unchanged. See [v5's study](../experiments/context_decisions/MAIN_V4_SENSITIVITY.md).

The earlier frozen v6 study has 162/172 chart positions with three extras, compared
with v4's 155/172 with six; checked 70/70 and older 37/37 are preserved. A separate
471-attack synthetic stress test produces more v6 extras (27 versus v4's 13),
so keep tracking false detections and test new sessions independently. These
development measurements are not general accuracy. [Study and tradeoffs](../experiments/attack_refinement/README.md).

Each detected pluck flashes white on its string and fret/open-string marker, with a brief PLUCK label. `pluck ×2`, `×3`, etc. counts consecutive detections of the same note on that string while it remains active. The flash starts when the model reports the result, so it remains visible despite the CNN's delay. Changing note, release, Clear or a fresh playback resets the appropriate count. A missed detection produces no flash.

1. Press **Record**, play anything you want to test, then **Pause recording**. Recording again appends to the same take; time spent paused is omitted. Alternatively, **Open…** loads an existing WAV or FLAC.
2. Add a recording name and describe what you played and what went wrong. For example: “Low E ringing, then a soft open G. G missed near 3 seconds.” Include the intended string/fret when it matters.
3. Press **Replay model [P]** to analyze the take from the beginning with the model selected in the launcher. Each replay builds a fresh analyzer. Pause playback / Resume continues the same run. For a complete prediction record, let playback finish before saving.
4. Press **Save WAV + notes**. The status shows the saved folder; hover over it for the full path. Unsaved reviews prompt Save / Discard / Cancel when clearing, opening another file, or closing.

**Delete tape…**, beside **Clear tape**, asks for confirmation and moves the saved recording folder—including its WAV, notes and pluck labels—to the Windows Recycle Bin. The window is then emptied. For an unsaved tape or an external import without a saved review copy, it discards only the current tape; imported source files are kept. Pause recording before deleting. Cancel keeps the take, and a failed Recycle Bin operation leaves its audio available in the window. **Clear tape** continues to empty the window while keeping saved files.

The first save creates a folder under the project's **`review_recordings/`**, outside all training datasets. Saving that same recording again updates its notes and latest replay results **in the existing folder**, including after you save its pluck labels. The WAV is not rewritten, so existing annotations stay valid:

```text
review_recordings/
  20261126_143000_soft_G_test_a1b2c3d4/
    audio.wav
    review.json
```

- `audio.wav` is a mono floating-point WAV of the exact tape submitted to the analyzer, before model normalization. There is no volume normalization, detection filter, silence trimming or playback-speed conversion when saving. Quiet notes and values above full scale are preserved. Silent takes can be saved too.
- `review.json` holds your notes, sample rate, duration, source/capture segments, audio hash, analyzer choice, checkpoint paths and hashes. If you replayed, it also holds the latest run's speed, mode changes, predicted positions and whether playback finished. Predictions use string 1 = high E, string 6 = low E, fret 0 = open. They are **model output, not verified labels**. A save before playback finishes contains partial results; save again after completion to update the same recording with the complete results.
- Resuming capture changes the tape and clears its previous replay results. The next save creates a new recording for the changed audio, leaving the old WAV and its labels intact. Save after replaying the enlarged take to capture matching predictions.
- Opening a saved review restores its name and test notes if its audio hash matches. It uses the model currently selected in the launcher; it does not silently select an old model from the saved JSON. Saving that reopened review updates its existing folder; its capture provenance and last saved replay remain available until a new replay replaces them. External imports are still copied into review_recordings rather than modifying the source file.

For a later investigation, tell the assistant the saved folder name and describe the failure. The WAV and JSON let it inspect the exact local audio and the model you tested. Nothing uploads automatically, and these takes do not enter training or the labeled exercise evaluators automatically. The folder is gitignored.

File review needs no microphone; input starts only on Record. Imported multichannel files use their **first channel** (matching the old file monitor), with the original channel count recorded. Other sample rates are resampled to the review rate (48 kHz by default), and this is recorded in the JSON. Saves preserve those analyzer-input samples; they do not alter the source file. The live input uses the device/channel selected in the launcher.

## Inspecting the live analyzer and review results

Drag the horizontal dividers to resize the fretboard, detected tab and diagnostics.
**Views** can hide panels (or the live sheet music); **Reset layout** restores them.
The diagnostics tabs contain **Detected plucks**, **String activity**, **Spectrum**
and **Event log**. Review also has **Recording waveform**. Activity, spectrum and
recording waveform backgrounds are black; string, note and cursor colors remain.

**Follow latest [F]** follows the current analysis time. Turn it off, or drag/zoom
the tab or activity plot, to inspect earlier results while analysis continues.
**Window** chooses a 4–60 second visible range. Activity history keeps up to
120 seconds; the detected-pluck list shows the latest 1,000 events. The model's
tab session and exports still contain every note. Click a detected row to inspect
its time; the Note, String and Fret columns reflect model revisions. These are
**predictions**, separate from the checked label tab in **Label actual plucks**.
In the live analyzer, **Space** also toggles scrolling; **Ctrl+E** exports the
complete detected tab. **Ctrl+1 / 2 / 3** toggle fretboard / tab / diagnostics.

In Review, click the black waveform to place the **yellow listening cursor**.
Set **Before** and **After** in seconds, then **Listen section [V]**. The shaded
range shows that audio; **Repeat** loops it, **Fit** shows the complete recording,
and **Zoom** focuses on the cursor range. **J/K** jump to the previous/next model
pluck. A pink **Listening** bar follows the output audio clock. Section listening
always requests speaker output, even when the full-model **Speakers** box is off.

Listening to a section pauses a running model replay and releases its output
device. **Space** stops section listening; press Space again or **Resume** to
continue the same model run. The yellow cursor selects audio for listening; it
does not skip model input. **Replay model [P]** always starts from the beginning
so earlier ringing context is included. The pink **Model** bar shows how far
audio has been submitted for analysis; device buffering can put this ahead of
what is heard. Only the section's **Listening** bar uses DAC timing.

**Speed** (0.25–2×) and **Speakers** apply to the current model replay without
resetting its source position, audio history or analyzer. A paused replay stays
paused. Changing these controls stops section listening; press V to hear the new
selection/speed. Output can briefly gap while its stream restarts. Speed is
tape-style (heard pitch changes); the analyzer and saved WAV always use original
samples. Saved replay metadata records the initial settings and later
`playback_changes` at original sample offsets.

Review shortcuts: **R** record/pause, **Space** pause recording or pause/resume
model replay (or stop section listening), **P** replay from the start, **V**
listen/stop section, **L** label actual plucks, **Ctrl+O** open, **Ctrl+S** save
WAV and notes, **Ctrl+E** export tab. Space on an empty take does not start input.
Letter/Space shortcuts are disabled while typing in text or numeric fields.
**F1** opens shortcut help in either screen. Restart open tools to load UI updates.

## Label actual plucks for a reliable benchmark

Start with one existing short take, such as Melody1 or the newer G → E minor recording. Open its `audio.wav` in **Review / record audio**, then press **Label actual plucks…**. A newly recorded or externally imported take is saved to a separate review folder first. Existing local review files keep their original folder and labels. Capture/playback stops while labeling.

New unlabeled recordings automatically run pluck suggestions with the selected continuous model (main v6 by default) when the label window opens. A progress bar and **Cancel detection** keep this separate from listening/editing. Existing saved labels are loaded as they were; use **Suggest plucks** if you want to scan again. Re-running adds candidates more than 50 ms from existing labels and preserves your edited times and positions. It does not replace the label list.

Review preserves explicitly selected v4/v5/v6 or other continuous pluck presets for suggestions. Their shared trained checkpoints can use different attack/decision policies; v6 adds peak competition and early pitch. If the selected monitor model cannot provide continuous suggestions, main v6 supplies them. Saved assistance history records the actual preset/settings/checkpoint hashes. Every proposed marker still needs human checking.

1. Select an orange **Check** row, click a pluck in **Your labels — tablature**, or click its marker in **Whole recording**. The tool suggests string/fret where the current analyzer accepted a note. Other detected attacks still get a marker with **Choose…** for unknown positions, including candidates rejected by the live note checks. Set **Before cursor** and **After cursor** to choose the listening window in seconds (defaults: 0.15 s before and 0.45 s after). The shaded overview, close-up and displayed start/end/total duration show the selected audio. The range stops at the recording's edges.
2. Click the start of the new pitched vibration in the close-up. Avoid choosing the loudest peak later in the note or the earlier finger-touch noise. Zoom with the mouse wheel if useful; the time control also allows small adjustments.
3. Use **Listen around cursor** to hear that section. A **pink playback bar** moves through both waveforms as the audio plays; the **yellow attack-time line** stays at the time you are labeling. The bar uses the audio output clock, including device buffering, and stops at the actual selected range's end. The button becomes **Stop listening** while playing. Selecting/refining a different time or changing the before/after range stops the old preview; press Listen to replay the new range. Increase the before/after times to hear more of the phrase, or shorten them to focus on an attack. These controls and the moving bar do not edit the WAV or saved labels. Correct the actual string (1 = high E, 6 = low E) and fret (0 = open), then **Confirm + next** or **Enter** to apply that row's time/position and advance to the next unchecked row. **Next to check** skips to another unchecked row without confirming anything. Checked markers become green.
4. Use **Update selected** to keep an edit uncertain, **Remove selected** for a false detection, and **Add pluck** for an attack the detector missed. Every model suggestion starts uncertain, even if its position looks plausible. Save a draft while working; drafts can retain unknown positions. Check the recording from beginning to end, including gaps between suggested markers. Label what actually happened, including mistakes or extra played notes; the intended chart and model guesses are only aids.
5. For these already-analyzed takes, keep **Development** selected. After checking the entire recording and every pluck, tick the confirmation box and **Save labels**. Uncertain labels must be resolved first. For a take containing no played notes, use the explicit no-notes checkbox instead of adding labels.

### Faster checking and your label tab

**Your labels — tablature** updates when you Add, Update, Confirm, Remove, Undo
or Redo labels. It shows six strings with high E at the top, open-string zeros,
pluck numbers and exact recording times. Plucks are spaced for readability and
wrap onto additional systems; this preview follows label order rather than
guessing musical rhythm. Scroll for longer takes. Click a pluck column to select
the matching table row and waveform time. A yellow box marks the selected label.

Green entries are checked; orange entries need review, including model suggestions.
A known string with an unknown fret shows `?` on that string. An unknown string
shows `?` below the staff rather than inventing a position. The table also shows
the note name for complete string/fret labels. Moving a label in time keeps that
same label selected after sorting. Both waveform backgrounds are black; the
cyan waveform, yellow cursor, pink playback line and green/orange markers keep
their existing colors. Drag the dividers to resize waveforms, tab and table.

For a quick checking pass, enable **Listen on selection** if you want selecting
a pluck (including Confirm + next) to play its section automatically. It is off
by default. **Repeat section** repeats the chosen listening range until stopped
or until the cursor/range/selection changes. It works with the existing playback
speed setting. The yellow cursor still labels one attack; the listening interval
does not become the label. Neither listening option changes labels or verification.

| Shortcut | Action |
|---|---|
| Space | Listen / stop |
| Enter | Confirm the selected label and advance to the next unchecked one |
| Alt+1–6 | Choose the string and focus the fret; type the fret, then Enter |
| J / K | Previous / next label |
| N | Next unchecked label |
| A / U / Delete | Add at cursor / update selected / remove selected |
| Alt+Left / Right | Move the yellow cursor by 1 ms |
| Alt+Shift+Left / Right | Move it by 10 ms |
| Ctrl+S | Save labels |
| Ctrl+Z | Undo |
| Ctrl+Shift+Z or Ctrl+Y | Redo |

The visible ±1 ms and ±10 ms buttons also refine the cursor. Cursor movement and
typed controls take effect on a label only when you Update or Confirm; Add uses
the cursor for a new label. The **Shortcuts** button keeps the full key list handy.

Undo/Redo retains the last 50 changes within the open window, including suggestion
origins, confirmation, removal and verification/partition flags. Undoing back to
the last saved content clears the unsaved state; undoing after a save creates
unsaved changes again. New edits clear Redo. History is not a file backup and
does not survive closing the window. Save explicitly to keep the chosen version.
The full-recording verification checkbox and all unknown/uncertain-label checks
still apply.

For slower checking, choose **¼×, ½× or ¾×** in **Speed**, beside Listen around cursor; **1×** is normal. The range display shows both the selected recording duration and the longer playback duration. Slowing is tape-style, so pitch also drops. The pink bar stays aligned with the original recording time, and the yellow label cursor stays fixed. Changing speed stops the old preview; press Listen again. Playback uses the normal output sample rate at every speed and does not alter the saved WAV or labels.

Labels are saved as `annotations.json` beside that take's `audio.wav` and `review.json`. They contain exact sample offsets, string/fret, uncertainty, draft/verified status, and the WAV hash. Assisted drafts also record the suggestion model/checkpoint identities, detector setting and original proposals; correcting a suggestion retains its origin. Unknown or uncertain labels cannot be verified. The evaluator records the annotation method and assistance history, since suggestions can bias human labels. Audio and previous model results are unchanged. Save/Discard/Cancel also protects unfinished label edits when closing or pressing Escape. These labels do not automatically enter training. Saving unchanged audio updates the current saved take and preserves its labels; changed or appended audio creates a separate take.

### Trim a recording in the pluck labeler

Click **Trim audio…** beside the attack-time controls. The purple region in the
whole-recording waveform marks the audio to keep. Drag its edges, enter the
**Keep from / to** times, or move the yellow cursor and press **Start at cursor**
or **End at cursor**. **Reset** selects the whole recording again. The footer
shows the retained duration and how many plucks fall inside or outside the range.
This trims the beginning/end; it does not cut sections out of the middle.

Click **Save trimmed copy** and confirm to save a new take in `review_recordings`.
The original WAV and its saved labels stay available. Labels currently in the
editor, including unsaved changes, are kept if their attack is at or after the
start and strictly before the end. Their times shift by the removed opening
audio. String/fret, uncertainty and original suggestion history are preserved.
The copy starts as a draft: check it before marking the whole recording verified.
An empty crop is not automatically declared to contain no notes.

The labeler switches to this saved copy and starts fresh label Undo/Redo history.
When you close the labeler, the main review screen also switches to it. Later
**Save labels** or **Save WAV + notes** updates that copy as usual. Cancelling the
trim confirmation leaves the current take unchanged. The new sidecars record
the source WAV hash and exact crop bounds; old full-recording replay results are
not attached to the shorter audio. Trims of analyzed Development takes remain
Development, including after another trim. No recordings are trimmed until you
explicitly save the trimmed copy.

For the first session, label the first three plucks and save a **draft** to get comfortable, then finish that whole take before marking it verified. Existing takes are sufficient to start. Later, add short soft/normal alternating-string and repeat takes with both pick and fingers, plus a quiet/handling-only negative take. Reserve genuinely new sessions for **Holdout** and keep those out of tuning and training. The tool prevents takes with an existing `analysis.json` from being designated untouched holdout, but that check cannot establish their complete training or development history.

Once at least one take is verified, freeze a baseline:

```powershell
python -m experiments.evaluate_annotations --profiles cnn_plucks_v6 --report models/experiments/annotated_baseline_v6.json
```

The evaluator uses verified **Development** labels by default, skips drafts and Holdout, and pairs attacks by time alone within ±50 ms. Pitch/string cannot influence the pairing. It reports missed and extra attacks, matched wrong pitches, correct pitches on wrong positions, and exact positions; counts and rates remain separate. It also records WAV/annotation/checkpoint/source-code hashes, detector diagnostics, processing time and audio decision delay. Existing report files are never overwritten. Audio decision delay excludes physical input/output and UI delay. A close pair of attacks can remain ambiguous within the chosen tolerance.

The current benchmark supports separate single-note plucks, including notes played over ringing strings. Simultaneous plucks are outside this first benchmark. The editor refuses duplicate attack times; it supports frets 0–19, while current models are trained mainly on first position (0–5).

Compare future experiments against the same verified takes and timing tolerance, using a new report filename. Change one part at a time: first input-level handling, then per-pitch repeat validation. Evaluate reserved recordings separately with `--partition holdout --report models/experiments/annotated_holdout_v1.json` when the design is ready. Naming a take Holdout alone does not establish independent validation; its provenance still matters. No baseline accuracy is claimed until actual takes have been manually checked.

The ten-minute take limit still applies. Playback speed changes viewing/listening pace only; speakers follow tape-style pitch changes. A short analysis-only silence tail allows delayed decisions to finish at any speed and is excluded from the saved WAV. Speaker output falls back to silent playback if unavailable. Native interface/speaker operation still needs a hardware check. These are local, uncommitted changes.

Command line:

```powershell
python run_review.py --device "USB Audio CODEC" --channel 1 --analyzer cnn_plucks_v6
python run_review.py --file "review_recordings\YOUR_SAVED_FOLDER\audio.wav" --analyzer cnn_plucks_v6
```
