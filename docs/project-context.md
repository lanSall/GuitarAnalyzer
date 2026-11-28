# Project context (handoff)

Read this before changing Guitar Analyzer. Current state: **2026-11-28, main v6**.
The dated entries below retain earlier development history and publication status
at the time written. Design ideas that are not built live are in
[future-design-choices.md](future-design-choices.md). Setup: [README.md](../README.md).
Current publication/validation status: [changelog.md](changelog.md) and git log.

The November 28 reliability source release adds a hash-locked Windows CPU bootstrap (standard x64
CPython 3.12–3.14, except 3.14.1), revision-checked label saves, per-window recovery
drafts, rotating logs/diagnostics, live-only detector-history pruning, a Windows
test workflow and a private demo builder. See [reliability.md](reliability.md).
Setup repairs mismatched runtime packages and reuses matching environments.
Recovery drafts never count as verified labels; live tab exports stay complete.

## What this is

November 28 promotion: the owner selected v6 after finding it better live.
`DEFAULT_ANALYZER = cnn_plucks_v6` supplies fresh launcher, monitor/review CLI,
benchmark, verified-annotation evaluation and standalone/fallback label-suggestion
defaults. Main label: **Main: attack-aware pitch + peak selection (v6)**. V4 is
retained as **Benchmark: pluck CNN + ringing cancellation (v4)**, with its policy
unchanged. Existing explicit selections/legacy --model remain supported. V6's
threshold .55, eight-frame early pitch/startup guard, 80 ms peak competition,
weak-candidate 4 dB rise guard and all three checkpoint bytes are unchanged.
The current five-take Development report has v4 89/96 +1 extra and v5/v6 both
92/96 +1 with identical predictions; the different synthetic stress result still
shows v6 false-detection risk. Promotion is a practical choice for this setup,
not a new generalization claim. No retraining or model/data publication.

The promotion source snapshot also includes the pending recording/labeler tools:
in-place resaves, Recycle Bin deletion, editable label cells, lossless trimmed
copies with rebased labels and ancestry, and the expanded accuracy benchmark.
Reports/weights/data/recordings stay gitignored. The downloaded TabCNN comparison
remains wholly separate under models/experiments/tabcnn_comparison_20261127;
it is not registered with the live analyzer or published with this source push.

### November 28 structural cleanup (local/uncommitted)

AnnotationEditor delegates layout, history and listening to annotation_layout.py,
annotation_history.py and annotation_preview.py. JSON label/prediction formats stay
unchanged; records.py documents their types. Model selection/constructor/checkpoint
metadata comes from analyzer_options.PRESETS, with legacy compatibility views and
keys retained. The app still supports all nine presets and the prior CLI options.

Training is now a package with qualified imports. Normal runtime imports do not
modify sys.path. Only direct Training/script.py execution uses Training/_cli.py's
guarded project-root bootstrap; module execution bypasses it. The old experimental
source ZIP keeps its original imports and is reproduced at its recorded commit.

Windows expose idempotent shutdown and release audio, Qt workers, score processes
and their own graphs on startup failure, close or app exit. Tests dispose custom
windows, drain deferred menu-control deletion and explicitly destroy their Qt app.
Two final full runs pass 249 tests with clean process exits and zero retained
top-level widgets, resolving the previous combined-runner teardown failure here.
V4/v6 replay and all nine preset identities remain exact; native audio hardware
was not retested. See the newest changelog entry for artifacts/publication status.
No inference tuning or user recording/checkpoint changes are part of this refactor.

### November 28 dependency/research cleanup (local/uncommitted)

Normal requirements exclude torchvision and optional pyarrow/requests; use
requirements-import.txt for the Hugging Face importer. Existing environments stay
untouched. Main v6 constructs its final detector once and uses the shared
guitar_hmi/inference_features.py helper without importing offline study scripts.
The earlier inference inheritance chain remains in use; do not delete it.

Failed attack_pitch/string_timbre research source, prototypes and six research-only
tests are preserved in experiments/archive/failed_models_20261128.zip with original
hashes/source commit. Their guides describe restoration in a separate checkout.
Shared frozen-input helpers moved to experiments/evaluation_inputs.py; retained
policy comparison scripts do not require the archive or its SciPy dependency.
Launcher shows four usual choices; Show experimental models reveals the five
earlier presets, preserving saved selections and all CLI/benchmark options.
See the newest changelog entry for completed validation and publication status.

### Earlier development history

November 27 accuracy benchmark expansion (local/uncommitted): launcher now opens
`run_benchmark.py`, prechecking its selected model. The window compares checked
models on verified Development/Holdout takes or a separate seeded first-position
synthetic suite (normal/soft/fast/repeat/ringing/quiet). Final revised tab entries
use existing time-only scoring, with correct/expected, misses, extras, pitch vs
position errors, per-position/per-take details, timestamped Review links and CSV
export. New JSON reports under models/benchmarks preserve hashes/settings and
label-assistance history. Exact PCM duplicates count once; conflicting labels or
overlapping original/trimmed takes require a selection. Cancel safely stops the
worker. No automatic training, promotion, or source recording/label writes.
Actual current five verified takes have 96 labels: v4 89/96 with one extra, v6
92/96 with one extra. These are a different corpus from the historical frozen
70 and remain development scores. Synthetic seed 1/24-per-scenario: v4 73/120,
v6 78/120, no extras; synthetic timbre is not real playing. V4 was the default
at that time; v6 is main as of November 28. The legacy sim_benchmark.py DSP note/chord CLI is retained. Guide:
[accuracy benchmark](accuracy-benchmark.md). Prior local UI/save/trim work stays.

November 27 attack refinement (saved in the v6 source checkpoint): cnn_plucks_v6 was optional, with main v4 unchanged at that time. Threshold .55; confidence-based 80 ms peak competition/120 ms detector lookahead; early eight-frame pitch input after startup, full string features; weak detector (<.6) pitch rise >=4 dB unless validated repeat. Public factory: 70/70 +1, chart 162/172 +3, older 37/37 +0. V4 exact outputs compared unchanged against prior report. Synthetic stress (64 scenes, 471 known attacks, 108 newer-model-held source clips): v4 349 positions/13 extras; v5 359/23; v6 360/27. This false-detection regression initially prevented promotion; the November 28 owner-requested promotion retains this limitation. Encoder provenance remains incomplete and synthetic scenes are not independent real playing. Two saved policy checkpoints under models/experiments/attack_refinement_checkpoint{1,2}_20261127.json. No weights/recordings/labels changed. Reused development data and chart-alignment caveats remain; no claim of universal superiority. All 178 tests pass; final public factory validation under models/experiments/attack_refinement_public_factory_20261127_final.json, full test log attack_refinement_tests_final.log. Study/reproduction: experiments/attack_refinement/README.md.

Sensitivity follow-up: optional cnn_plucks_v5 lowered only the detector threshold to 0.60. Main v4 remained the default at that time. Seven-policy sweep and public factory: 70/70 + one extra; 161/172 chart positions + six extras; older 37/37 + no extras. Normal-slow G repeat loses one correct result; soft-slow G gains an extra. Do not call this universally superior to v4. All 165 tests pass, metadata preserves v5 identity, actual threshold and same three checkpoint hashes. Details: experiments/context_decisions/MAIN_V4_SENSITIVITY.md. No training/weight changes or native audio retest.

November 26 promotion (published as 1a98749 on dark-live-score-future-design): v4 became the main picking analyzer, superseded by v6 on November 28. Its stable key remains cnn_plucks_v4 and weights/decision policy are unchanged. New launcher settings and CLI calls without --model/--analyzer default to v4. Explicit saved selections and legacy --model still work. The original trained analyzer is labeled Benchmark and retained for comparison and chords. All three checkpoint files remain local/gitignored. Sensitivity study: experiments/context_decisions/promotion_study.py; results under models/experiments/main_v4_sensitivity_20261126*. No study policy is automatically promoted.

November 26 live/review workflow update (local/uncommitted): shared resizable
fretboard/tab/diagnostics, Views/reset, follow/hold scrolling, 4–60 s view ranges,
120 s activity history and read-only latest-1,000 prediction list with revision
updates. Exports keep all notes. Black signal plots preserve other colors.
Review adds an incremental waveform, yellow listening cursor/range, DAC-clock
pink section playhead, repeat/fit/zoom and previous/next model-pluck navigation.
Section audition releases the model output stream and resumes the SAME
MemorySource/ring/analyzer afterward; no cursor seek that omits ringing context.
Speed/speaker changes preserve that context and record playback_changes in
review.json. Original saved samples/labels and inference code are unchanged.
Keyboard controls suppress letters/Space in text and numeric fields; F1 help.
163 tests passed, including 10 new workflow checks. Actual offscreen review
replay remains 14/14 positions plus its known extra detection on the frozen
corrected-G take; native audio was not tested. Layouts inspected at 1280×900
and 1024×760. Artifacts: models/experiments/monitor_review_*.
See the [workflow guide](review-recordings.md). Restart running tools to update.

November 26 labeler workflow update (local/uncommitted): **Label actual plucks**
has a wrapping/clickable six-line **Your labels — tablature** preview sourced
only from the current annotation list. Pluck numbers/times, top high E, orange
unchecked/green checked, yellow selection; unknown strings stay unplaced below
the staff, unknown frets show ?. No rhythm or position inference. Clicking tab,
table or overview selects the same label and waveform. Black waveform backgrounds
with all existing trace/cursor/marker colors preserved. Resizable wave/label and
tab/table splitters, computed Note column, precise ±1/±10 ms cursor controls and
stable selection after time reordering. Cursor/field edits still require Update
or Confirm before changing a label.
Keyboard: Space listen/stop; Enter confirm+next; Alt+1–6 choose string/focus fret;
J/K previous/next; N next unchecked; A/U/Delete add/update/remove; Alt+arrows
1 ms, Shift+Alt+arrows 10 ms; Ctrl+S save; Ctrl+Z undo, Ctrl+Shift+Z/Ctrl+Y redo.
Last 50 edits tracked with full events/provenance and verification/partition
flags. Saved-state comparison handles undo/redo after Save correctly. Optional
Repeat section and Listen on selection default off; audio-clock playback bars
and slow playback remain. Close/cursor changes stop timers/streams; no autosave,
automatic verification or label-format change. Detection jobs block editing/history.
All 153 tests passed, including 11 new tab/history/keyboard/loop/auto-listen tests.
Actual dialog keyboard edit→undo→nudge→save/reopen exercised on a temporary copy;
dark inherited palette and 1280×900/1024×760 layouts inspected offscreen. Original
WAV/labels unchanged; native speaker playback not retested. UI-only change, no
model/inference modifications. Guide: [review recordings](review-recordings.md).
Artifacts `models/experiments/labeler_workflow_*`; restart the review tool to load
the new code into an already-running application.

November 26 remaining-string accuracy work (local/uncommitted): newest option
**Experimental: pluck CNN + ringing cancellation** / `cnn_plucks_v4`. Previous
six choices remain unchanged. Same three weights, same 250 ms post-attack budget.
After v3 accepts a pitch, ambiguous raw string choices below .95 can be reviewed
using a separate waveform with predicted old ringing removed. Fit up to 24
partials below 7 kHz from only 170 ms pre-attack history; refine phase/frequency,
extrapolate bounded decays. Require >=95% explained history energy and alternate
string score >=.55. Preserve string corrections already made by v3. No event,
pitch, source waveform or label changes. Fit failures keep the previous result.
Frozen timed 70: **67 -> 70** correct positions, no misses/wrong pitches/strings;
the existing 4.125 s extra remains. Broader 172: **154 -> 155**, six extra entries
and 163 output timestamps unchanged. Old 37/37/no extras. Exactly three timed
positions and one broader position change, all at the same pitch/timestamp.
Synthetic held-source stress: 410/512 ->427/512, 22 fixes but five damaged correct
choices; mostly G/same-session/model-assisted real benchmark, not independent
generalization. Do not present 70/70 as zero false detections or universal accuracy.
A new 215,430-parameter string head trained on 649 original isolated sources,
108 held sources and cached mixtures reached 914/1024 synthetic policy correctness
but regressed real replay (53/70, 34/37 older, 148/172 broader). It stays offline;
v4 does not load it. No review/exercise optimizer sources. Exact resume tested.
All 142 tests passed; public factory, CLI, launcher/Picking and complete corrected-G
review verified offscreen without audio devices. Native UM2 timing untested.
Next weaker area is fast attack/pitch ownership: chart suite has 15 unmatched
notes and two wrong pitches, especially fast open-string changes and arpeggios.
Use actual timed fast labels before claiming physical onset recall. Full results:
[ringing cancellation](../experiments/context_decisions/RINGING_CANCELLATION.md).
Artifacts `models/experiments/ringing_cancellation_*`, `string_review_*`,
`string_cancellation_*`, rejected `string_timbre_*`; working labels untouched.

November 26 broad accuracy study (local/uncommitted): newest optional model
**Experimental: pluck CNN + pitch agreement** / `cnn_plucks_v3`; previous five
choices unchanged. Same three checkpoints/250 ms post-attack budget. After v2
rejects an attack, recent/active context score>=.70 plus a leading matching pitch
in equal 170 ms spectra (post 10–180 ms , FFT 32768, 80% subtraction, ratio>=1.3) can
rescue it. Accepted pitches/detector timestamps stay as before. Moderate ambiguous
strings can use eight early residual frames, requiring raw<.95, alternate>=.85;
full 250 ms harmonic features/mask remain. Metadata/label proposals use the choice.
Frozen 70:62->67exact,4->0miss,1extra both,pitches 66->70. Per-take v3 exact:
original 14,Melody2 14,Melody3 12,Melody4 14,corrected 18:54 G13. Three remaining
string errors: Melody3D3 at 3.985/6.445 onA5; correctedG3 at 3.220 onD5. Existing
4.125extra remains scored. Old37/37/noextras; broader 172:152->154exact,6chart
extras both (161->163 outputs). Same-session/model-assisted G development data,
not independent generalization. Unresolved 19:08/duplicate19:11 stay excluded.
Two source-only pitch-attack CNNs (13,675/21,523 parameters) and DSP dictionaries
were tested, not promoted. Long CNN syntheticF1 ~.887 did not transfer (47/70
pitches at true times); neural runtime alternatives added older false events.
No review/exercise optimizer sources. Checked varied playing and whole-session
validation are next priorities. All 132 tests passed; launcher/full corrected-G
review inspected offscreen without audio devices. 34 inputs/20old checkpoints
unchanged. Native UM2 timing untested. Full results/options in
[pitch agreement study](../experiments/context_decisions/PITCH_AGREEMENT.md).
Artifacts `models/experiments/pitch_agreement_*`; ablations `earlier_strings_*`,
`spectral_context_*`; failed trials `attack_pitch_*`. Working labels untouched.

November 26 slower label listening + corrected G retest (local/uncommitted): the
label editor's Listen around cursor now has Speed¼×/½×/¾×/1× (default1×), keeping
the normal output device sample rate. Slow samples are interpolated per output
block, avoiding a full stretched-take buffer. This is tape-style/pitch-lowered
preview; original recording seconds still drive the waveform and pink playhead.
The range shows both recorded duration and playback duration. Speed changes stop
the current preview; replay uses the new speed. Label times/verification/audio
remain unchanged. All121 tests passed, including four new speed/clock/boundary/
label-integrity tests; half-speed UI inspected offscreen with simulated output.
Native speaker playback was not retested.
User-corrected18:54 G labels are now14 and verified. Frozen corrected-G replay
gives v1 7/14 exact vs v2 9/14, one extra4.125 s output in both. V2 has no wrong
matched pitches, two wrong strings and three misses. The other19:08 take still
needs label-alignment review; duplicate19:11 stays excluded. New report/input
prefix `annotated_takes_20261126_corrected_g_*`; no weights/decision thresholds
changed. The evaluator did not edit working annotations. See the follow-up in
[fresh-take audit](../experiments/FRESH_TAKES_20261126.md).

November 26 fresh annotated take/duplicate audit (local/uncommitted): all13 review
WAVs checked;12 unique decoded signals. `190817_c1731106` and `191153_85133b6d` are
exact audio copies (identical data chunk, differing PEAK metadata); the former
has14 verified labels, latter none. Counted once, neither deleted. New unique
verified takes18:54(15 labels) and19:08(14) scored separately from older cases:
both original `cnn_plucks` and v2 give10/29 exact, six misses and zero extra outputs.
This is provisional: independent before/after spectra suggest label sequences
have shifted, e.g. G take4.125 s savedD3 has a B2 series,4.230 savedG3 hasD3,
4.805 savedhighG4 haslowG2; other take4.265 savedB2 hasE3. User clarification on
the possible extraB2 at4.125 s was requested; no labels or models were changed.
Do not treat the 10/29 as reliable final accuracy or automatically train on these
labels until reviewed. Exact unique inputs, 78 pair correlations, raw detector,
spectral and comparison reports are gitignored under
`models/experiments/annotated_takes_20261126_*`. See
[detailed audit](../experiments/FRESH_TAKES_20261126.md). All original WAVs,
frozen annotation and model hashes verified unchanged; no files removed.

November 26 accuracy improvement (local/uncommitted): new opt-in **Experimental:
pluck CNN + context decisions** / `cnn_plucks_v2` in launcher, monitor and review.
Original `cnn_plucks` and all retained choices remain unchanged. Same three
checkpoints and 250 ms audio window; no retraining. A no-op hook in CnnAnalyzer
allows the new subclass to review rejected/exception-only repeat pitches using
strong context score (>=.8) and pitch-specific rise (>=3 dB), within the existing
recent-ringing restrictions. Ordinary accepted pitches stay as-is. Weak ambiguous
string choices can be reconsidered using 80% pre-spectrum suppression through
the existing string head; raw score <.8 and disagreeing alternative >=.8 required,
with the same predicted pitch and allowed-position mask. No new event can come
from string review. Annotation suggestions use the selected continuous preset;
existing labels/uncertainty safeguards remain. Metadata records policy and all
three checkpoint hashes.
Final A/B replay: new G takes 29/42 ->39/42 exact (Melody2 14, Melody3 11, Melody4
14), zero extras, one miss/two wrong positions remain. Archived original14:
12/14 ->14/14; old37 stays37/37/no extras. Broader172:145 ->152 exact, chart extras
5 ->6; both versions emit the same161 timestamps, so that extra-entry difference
comes from changed sequence alignment. Audio delay remains ~255–258 ms on average.
117 tests passed; offscreen launcher routing and complete saved-file review checked
with no microphone/speakers. Native hardware timing untested. Working labels and
new user clips untouched; fixed evaluation snapshots used. Ablations showed direct
context worsened older results, so only selective policy is exposed. See
[full design/results](../experiments/context_decisions/README.md) and gitignored
`models/experiments/context_decisions_final_v1.json`. These remain development
scores with model-assisted labels, not independent accuracy claims.

November 26 new G-pattern comparison (local/uncommitted): Melody2/3/4 each have
14 labels. User confirmed Melody3 low-string notes at 5.010/6.120 s are fret3 G2,
correcting original fret0 labels. User edited the working file to a draft during
analysis; working files were left untouched. Separate confirmed evaluation copies
derive from the original verified labels plus that explicit correction. Context
rescue: 22/42 exact, 17 missed, 0 extras. Continuous plucks: 29/42 exact, 7 missed,
3 wrong pitches, 3 correct-pitch/wrong-position outputs, 0 extras. Raw continuous
detector: 42 matched labels plus 6 extra candidates. The failures now concern
acceptance and pitch/string selection. Supplied-time context probe: 42/42 pitches,
39/42 positions, but it also proposes notes for 3/6 extra candidates; this is not
a validated live replacement. All labels are model-assisted same-session G-pattern
development data; independent recall/generalization is unproven. No model/inference
changes or training occurred. Inputs/checkpoints were frozen and hash-checked.
Canonical artifacts use `new_patterns_20261126_confirmed_*`; intermediate v1/v2
reports are superseded. See [full comparison](../experiments/NEW_PATTERNS_20261126.md).

November 26 label-editor listening cursor (local/uncommitted): **Listen around
cursor** now shows an independent pink playback bar in the close-up and overview,
while the yellow label cursor stays fixed. A dedicated mono output preview uses
PortAudio buffer DAC timestamps and stream time, with a 16 ms Qt repaint timer;
the audio callback only copies samples and records clock segments, never touches
widgets. Output buffering/gaps are accounted for rather than starting a wall clock
at the button click. The button toggles Stop listening; normal completion keeps
the bar at the range end. Cursor/range changes and close stop/clean up playback.
No label time, audio or verification changes result from listening. All 106 tests
passed; UI checked offscreen with a simulated output clock. Native speaker/UM2
timing was not retested. The user has recorded three short G-pattern takes for
the next comparison; this task did not evaluate or retrain on those takes.

November 26 assisted labeling (local/uncommitted): **Label actual plucks…** now
automatically runs the always-listening CNN for a fresh unlabeled recording.
Existing saved labels never trigger that automatic scan. **Suggest plucks** adds
raw detector candidates more than 50 ms from existing markers, retaining edited
labels; rejected live candidates are included with unknown positions when needed.
Every proposal is uncertain/orange. Listen/refine, choose actual string/fret and
**Confirm selected** to advance; **Next to check**, Add/Update/Remove remain available.
Detection runs in a cancellable Qt worker; failures/cancellation preserve labels.
Nothing is written until Save. Draft v1 labels may have unknown positions only
while uncertain; verification still requires complete checked positions and full-
recording confirmation. Saved assistance runs include checkpoint/config identities;
per-event original proposals survive edits, and timed reports expose assistance
history/bias. No WAV, existing verified labels, weights or training data changed.
All 100 tests passed. Real-worker replay on a copy of the 14-label take generated
15 proposals: all 14 true attacks plus one extra; two positions were unknown.
Saved/reopened the copied draft and inspected the editor offscreen with a loaded
system font. Native Windows interaction/speaker playback was not retested.

November 26 experiment cleanup (local/uncommitted): current launcher/CLI choices
are `dsp`, `trained`, `cnn_context`, `cnn_plucks`. Removed the unsuccessful
pitch-specialist implementation/tests and its `pitch_specialists.pt` and
`shared_matched.pt` weights (no gain: both 34/37 with two extra events).
Retired the intermediate `cnn`/`cnn_soft`/`cnn_repluck` menu/CLI presets;
their useful inference/soft/repeat implementation remains a dependency of context
and pluck modes and an offline benchmark control. Launcher preferences migrate
those three names to context, specialists to trained; current choices stay selected.
Offline comparisons now default only to `models/string_model.pt`. Preserved all
20 other weight/checkpoint/template files, recordings, labels, result reports and
the frozen baseline archive. Historical milestones below describe the options and
files available at the time; this cleanup supersedes their availability claims.
Retirement rationale: [specialist results](../experiments/pitch_specialists/README.md).

November 26 continuous-onset prototype (local/uncommitted): `experiments/pluck_cnn/`
implements a 4,733-parameter framewise CNN, 5 ms hop / 40 ms total detector
lookahead, with no DSP-flux trigger prerequisite. CPU-trained from 649 original
isolated clips, 108 whole-session held clips, synthetic sequences only; no review
or exercise audio trained it. Separate `models/experiments/pluck_cnn_v1.pt` and
resumable checkpoint. Launcher **Experimental: always-listening pluck CNN** /
`cnn_plucks` is Picking-only, conservative confidence 0.7, existing shared/context
classifiers and acceptance gates. Three checkpoint hashes are saved in reviews.
Timed take: detector 14/14 plus one extra candidate; final output 12 correct,
one wrong pitch, one missed, zero extras versus old 7 correct/seven missed.
Broader chart-aligned development set: 145/172 with five extras versus context
144/172 with zero; old regression remains 37/37 with zero extras. Keep opt-in;
do not claim independent/general accuracy. Full suite 91 passed; UI/file replay
checked offscreen, new native hardware mode unverified. See
[continuous pluck experiment](../experiments/pluck_cnn/README.md).

November 26 tuner repair (local/uncommitted): native WDM-KS UM2 endpoint was active but sending no samples. Tuner now calls optional `LiveSource.start(require_data=True)` to check callback delivery and retry only the same device family; native WASAPI/channel-2 recovery succeeded and user confirmed it works. Other callers use existing default startup. Tuner shows numeric dBFS, no-callback/quiet status, a restart button and adjustable minimum signal (the working native check used -75 dBFS). YIN now normalizes its own analysis copy and omits lag zero from its cumulative denominator, correcting low-level low-E/A failures. All 82 tests passed; real open-string clips were spot checked. The native window was left open on the working input.

November 26 improvement plan, first step (local/uncommitted): Review now has **Label actual plucks…**, a waveform/listening editor saving audio-hashed `annotations.json` beside a saved review WAV. Labels stay draft until the user checks the whole take; uncertain entries cannot be verified. Existing analyzed takes are Development; future Holdout labels are excluded by default. `python -m experiments.evaluate_annotations` evaluates verified single-note attacks using timestamp-only matching (±50 ms), with misses/extras, pitch/position errors and source/weight identities. Baseline report paths cannot be overwritten. User recordings have not been automatically labeled or retrained. First label one existing G/Em take, freeze its baseline, then test input-level handling and per-pitch repeat validation independently. Detailed workflow: [review recordings](review-recordings.md).

November 26 review workflow (local, uncommitted): **Review / record audio** combines live capture and opening WAV/FLAC files. **Save WAV + test notes** writes unique `review_recordings/<timestamp_name_id>/audio.wav` + `review.json` snapshots, separate from training. JSON includes test notes, capture/import provenance, audio and checkpoint hashes, selected model and latest replay predictions (never ground truth). Use these exact files when investigating what Lance tests manually. Opening a file needs no microphone and does not auto-select a saved model. `review_recordings/` is gitignored; keep its contents local. See [review recordings](review-recordings.md).

A live tabber for **one acoustic guitar**, **first position (frets 0–5)**, one **soundhole magnetic pickup** into a **Behringer UM2** (Hi-Z). Main v6 detects attacks with a CNN, predicts pitch/string with trained networks, and uses context/DSP checks to validate/refine notes. Same pitch can be several strings (open A = low E fret 5).

Owner: Lance Sallee. Windows 11, PowerShell. Repo: `c:\Users\lance\OneDrive\Projects\_Active\GuitarStringAI`. Remote: `https://github.com/lanSall/GuitarAnalyzer.git`, source branch `dark-live-score-future-design`. See git log for the latest source promotion/publication; earlier dated entries describe their historical status. **Do not push** `dataset/`, `dataset_ringing/`, `dataset_hf/`, `dataset_sim/`, `review_recordings/`, `models/`, or `tabs/` (gitignored). Do not commit unless asked.

Python: `.venv\Scripts\python.exe` from the repo root (not from `Training\`). PowerShell does not accept `&&`.

## Hardware (corrects the README)

The guitar in use has a **soundhole magnetic pickup**. The UM2 instrument input is channel 1 (0-based), shown as channel 2 in the launcher. Open the UM2 as WDM-KS **Microphone (USB Audio CODEC)**; the launcher remembers the device by name. Close the live monitor before the tuner, recorder, or review tool — the UM2 usually cannot be shared.

Bass-string buzz on this pickup is mechanical: strings hitting the pickup, a loose mount/cable, or a microphonic coil. Lower the bass side before replacing it. A new pickup needs new clips and a retrain; `string_model.pt` matches this pickup, not a generic magnetic.

There is an ~82 Hz low-E drone in the room/signal. Pitch code must not treat it as a permanent open low E.

## Live pipeline

Main v6:

```text
continuous pluck CNN -> 80 ms stronger-peak selection (120 ms detector lookahead)
-> wait through onset +250 ms -> early CNN pitch / full string and harmonic features
-> repeat + context + spectral checks -> conditional ringing/string review
-> weak-candidate rise guard -> accepted strike / fretboard flash / tab
```

No provisional DSP fret guess, automatic retraining, simultaneous-pluck support
or hardware-latency guarantee. The first accepted note uses full-window pitch;
later pitch decisions use eight early frames. Several attacks can be pending.
Main docs: [attack refinement](../experiments/attack_refinement/README.md).

### Retained original DSP/trained benchmark

The following older pipeline/flux details refer to that explicit benchmark,
not the default v6 path:

```
flux onset → (chords mode: group into one swipe) → subtract pre-pluck spectrum
→ DSP multi-pitch → immediate tab
→ at onset+250 ms: NoteNet string probs (notes) or ChordNet/ChordFitter (chords)
→ Viterbi fingering (notes only) → TabSession
```

- Pluck: `FluxOnsetDetector` in `guitar_hmi/analysis.py`. FFT 2048 samples (~43 ms). Locate lookahead 100 ms, so a second hit is reported late.
- Picking refractory: **45 ms** (`PICKING_REFRACTORY_S`). Chords/Auto keep ~95 ms (`max(70 ms, analysis window − 5 ms)`).
- Fast picks: if one window has a **second** new first-position pitch (rise ≥ 75% of the main note, fret ≤ 5, at most 2 notes), it is tabbed **25 ms** later as another note, not a chord. 3+ pitches in one window are treated as ringing soup and only the first is kept. Same-string trills at 20–30 ms still will not split.
- Chords: flux hits within **150 ms** of the first attack, plus the locate lookahead, are one strum (`STRUM_GROUP_S`). 80 ms was too short because of the detector delay.
- Picking mode keeps only one string per note via `_picking_notes`. Do not put YIN back inside `DspAnalyzer.process` — that crashed the live monitor.

Modes: **Picking** (default for songs and let-ring), **Chords** (one event per swipe), **Auto** (still pitch-count; leave it until chord grouping is proven on real takes).

## Models (local, gitignored)

| File | Role |
|---|---|
| `models/string_model.pt` | Live string model. Retrained 2026-11-17 on **1060** clips. |
| `models/string_model_before_1117.pt` | Backup immediately before that retrain. Scores matched the new file on let-ring. |
| `models/chord_model.pt` | ChordNet, retrained 2026-11-17 with ~40% last-string drops. |
| `models/chord_model_before_1117.pt` | Backup before that retrain. |
| `models/chord_templates.npz` | Template fitter fallback if the chord model is missing. |
| Older `string_model_*.pt` / `chord_model_before_1116.pt` | Previous experiments. Do not overwrite a live `.pt` without a new backup. |

NoteNet (`Training/model.py`): small 2-D CNN (1→16→32→32) plus a string MLP with harmonic features. **Live pitch is DSP, not the pitch head.** A bigger net does not fix the remaining errors.

ChordNet (`Training/chords.py`): same trunk, 6 × (silent or fret 0–5), decoded to a playable shape. `StrumMixer` mixes single-note clips; `P_DROP = 0.4` drops the last string of the swipe. Real `kind=chord` rows are scored, not trained on, until a held-out split exists.

## Data (local, gitignored)

String index: `labels.csv` and `Training/` use **string 1 = high E**. `guitar_hmi/` uses **index 0 = low E** (`index = 6 - string`).

- `dataset/`: own clips. Clean first-position notes after 2026-11-17: **757**, 36 positions, **at least 21** clips each. Session `20261117_123244` = **108** clips (36 × 3).
- `dataset_ringing/`: **198** clips cut from let-ring exercises, takes 1–3 (sessions `ring_20261116_210743`, `ring_20261116_204307`, `ring_20261116_195412`). Training on all of them makes scoring all 12 exercise takes leaky. Honest split: train on takes 1–2, score `--takes 3`.
- `dataset/exercises/20261116_210743/`: 12 let-ring takes (4 exercises × 3). Exercises: `open_strings`, `c_arpeggio`, `g_d_arpeggios`, `octaves` in `guitar_hmi/exercises.py`.
- `dataset_hf/`: Hugging Face *Guitar Single-Note Recordings* (collegefishiesd, CC BY-SA 4.0). Acoustic fret ≤ 5 only unless `--include-electric`. Adding HF did **not** move let-ring scores on this guitar. `hf_deb` is a reserved test group.
- `dataset/chord_exercises/`: **empty**. Scripted progressions exist but have not been recorded.

## Scores that matter (2026-11-17, after today’s clips and after the fast-pick change)

Let-ring, `Training\eval_exercises.py`, model `string_model.pt`:

| Split | Found | Pitch | String+fret | Placed if pitch ok | Extras |
|---|---|---|---|---|---|
| All 12 takes (leaky: ringing clips include these takes) | 99.1% | 88.3% | 88.3% | 100% | 1 before fast-pick; **0** after the soup filter on take 3 |
| Take 3 only (37 notes) | 100% | 91.9% | 91.9% | 100% | 0 |

Earlier comparison in this work: isolated clips only **hurt** ringing (open A → s6f5). User clips + ringing takes 1–2: take 3 **91.9% string+fret, 100% placed if pitch ok**. Adding HF: same. Extra isolated notes on 2026-11-17 did not move the number.

Remaining misses are **DSP pitch**: octave / two-octave, and “a note still ringing” (open G heard as low-E fret 3). Not string choice.

Chords: mixed-strum exact shapes were ~82% on this guitar before the drop-string retrain. **No real strum score yet.**

## Tools

| Launch | What |
|---|---|
| `Guitar Analyzer.bat` / `launcher.py` | Input, mode, trained-models checkbox, all tools |
| `run_hmi.py` | Live / sim / file monitor. Sheet + scrolling tab. |
| `run_review.py` | **Uncommitted.** Record/pause a tape, then each **Play through model** builds a **new** analyzer on the audio (not a frozen fretboard). Speed 0.25–2×. Speakers are tape-style (pitch follows speed). **No sheet**, scrolling tab only. |
| `run_tuner.py` | **Uncommitted.** Standalone YIN tuner. Not inside the analyzer. |
| `run_recorder.py` | Prompted single notes / isolated chords → `dataset/` |
| `record_exercise.py` | Let-ring takes. `--chords` → `dataset/chord_exercises/` (`cowboy` C G Am F, `folk` G D Em C, `walk` C D Em E F G A Am) |
| `Training\Training.py --save` | String model |
| `Training\train_chords.py --save` | Chord model (mixer only; does not train on real strums) |
| `Training\eval_exercises.py` | Let-ring replay. `--takes 3` is the honest split |
| `Training\eval_chords.py --recorded` | Replay chord exercises. Nothing to score until takes exist |
| `Training\exercise_clips.py` | Cut exercise takes into `dataset_ringing/` |

## Uncommitted files (do not assume they are on GitHub)

Modified: `README.md`, `launcher.py`, `record_exercise.py`, `Training/chords.py`, `Training/eval_chords.py`, `guitar_hmi/analysis.py`, `guitar_hmi/exercises.py`, `guitar_hmi/model_analyzer.py`, `guitar_hmi/sources.py`, `guitar_hmi/ui.py`.

New: `guitar_hmi/tuner.py`, `guitar_hmi/review.py`, `run_tuner.py`, `run_review.py`.

`docs/future-design-choices.md` **is** committed. Its “chords are paused” line is stale: Chords mode is unpaused in code for the eight shapes, but real takes are not recorded.

## What to do next

Latest context implementation (2026-11-26): Model choice `cnn_context`, before/after-
context rescue. Separate CNN trained from scratch on649 isolated old clips, with
108-clip session20261117_123244 held for synthetic validation. Three input channels
(before, after, positive change); pitch/no-new-note and string heads. Best epoch20,
165/191 synthetic positive exact,65/65 negatives rejected. Weights in
models/experiments/context_notes.pt; epoch checkpoint beside it. No Nov26 exercise
audio or dataset_ringing in optimizer training. Context alone regressed on older
string placement/ghosts, so launcher uses it only to rescue rejected candidates
over an active recent note, retaining the shared string classifier and6dB rise
check. Production replay144/172 vs137/172,0extras; old37/37,0extras. Changing notes
54/76 vs47/76; repeats90/96unchanged. These are development comparisons, not a new
independent test. Existing modes/weights preserved.42tests passed; offscreen UI/file
checks only. Full design, training and result tables: experiments/context_notes/README.md.

Latest cross-string report (2026-11-26): user says repeated-note detection is much
better, but new notes on other strings still disappear over ringing strings.
Offline pre-pluck spectrum suppression improved current production results from
137/172 to148/172 (changing-note subset47/76 to58/76), but added4 fresh extras
and1 old regression extra. Do not enable that preprocessing in the launcher.
Default `_input_spectrogram` is unchanged; offline `NewEnergyAnalyzer` overrides it.
No retraining.36tests passed. See `experiments/CROSS_STRING_STUDY.md` and
`cross_string_study.py`. Next direction: before/after/new-energy-aware classification,
with explicit decay-tail/ghost checks, retaining the working repeat rule.

2026-11-26 repeat implementation: new explicit Model choice `cnn_repluck`
(CNN soft + repeated-note detection). Same-pitch predecessor 80–750 ms earlier
and >=3 dB local RMS attack allows an exception to 6 dB sustained rise. Old
`repeat_attacks` derivative bypass stays off. Production weights: 137/172 exact,
0 extra sequence entries; fast low E 11/16 vs baseline 3/16. Old set still37/37,
no extras. Matched weights134/172 with2extras vs baseline124/172 with1extra.
No training/weight changes. The global 3/0/disabled gate ablations increased extras;
250-to160ms pitch-window probe showed no aligned-entry gain. Open-G string errors
remain. See `experiments/REPEAT_GATE_20261126.md`, `gate_study.py`,
`inspect_windows.py`; these now-development recordings require a fresh independent
follow-up session. Regular `cnn`/`cnn_soft` behavior is unchanged by the new rule.

2026-11-26 fresh real evaluation supersedes earlier optimism: production regular
CNN 86/172 exact; soft 127/172 (73.8%), no extra sequence entries. Matched shared
weights similar (85/172 regular, 124/172 soft, one extra). Selected latest fast
retries and earlier slow takes, no octaves, 20 files. Soft slow repeats 48/48, but
fast low E 3/16: CNN predicts E2 at eight candidates per take, six/seven rejected
by rise gate. Three correct-pitch wrong-string placements on G3 (s3f0 -> s4f5).
Do not claim string placement is always right given pitch. See
`experiments/FRESH_VALIDATION_20261126.md` and `evaluate_fresh.py`. No training or
live changes made. Inputs and weights hashed in models/experiments/fresh_20261126.json.
Scores are sequence-aligned, not time-annotated onset recall. Next narrow work:
repeat gate with old ghost regressions; separately overlapping classification windows.

2026-11-22 unified recording: launcher **Record training data** now contains
Training clips and Exercises & validation tabs. Existing clip note/chord/mistake
modes remain. Exercise regimens include all let-ring charts, chord progressions,
four-condition soft/fast CNN validation, and repeated-note validation. Exercise
capture is continuous with Keep/Redo confirmation, not detector-gated; confirmed
WAV+JSON pairs are saved outside labels.csv, partial WAVs retained on exit.
`--regimen` preselects the GUI; the separate launcher chord button was removed.
See `docs/recording-guide.md` for paths and evaluation commands. Validation defaults
to four conditions (takes 1–4); evaluator defaults to take 3 unless overridden.

2026-11-21 soft/fast report: user mainly misses soft single notes and notes in quick
succession; simultaneous plucks are explicitly out of scope. Optional launcher
`cnn_soft` uses delta 1 / quiet −72 dBFS, keeping pitch-rise 6 dB; current `cnn`
unchanged. Small synthetic improvement (isolated 10/12 vs 9/12, repeats 17/24 vs
16/24); real take 3 remains 37/37, no extras. Repeated-pitch transient bypass
recovered synthetic repeats but added four real ghosts, so it is constructor-only,
disabled in launcher. Short onset lookahead offered no further improvement.
Softness can be missed at detection or suppressed after the CNN predicts ringing
bass. Rapid repeats can fail the energy-rise check despite a genuine attack;
different-note windows can include the next pluck. Fresh user recordings are still
needed. See `experiments/SOFT_PLUCKS.md` and `pluck_benchmark.py`.

Launcher CNN experiment (2026-11-20): select **Experimental: CNN pitch + string
(250 ms)** in the new Model dropdown. Existing DSP/trained modes and pitch
specialists are also available. Both monitor and review support `--analyzer`.
CNN mode uses existing shared weights, one note per DSP onset, no provisional
position/fingering; applies the existing 6 dB rise gate at the CNN pitch. Full
take-3 replay: 37/37 positions, 0 extras with both production and matched weights;
mean replay event delay ~258 ms. Initial ungated replay had one extra low E.
This gate was tested on development recordings; fresh live validation is needed.
See `experiments/CNN_LIVE.md` and `experiments/evaluate_cnn_live.py`.

Pitch-head comparison (2026-11-20): `python -m experiments.compare_pitch` evaluates
the existing CNN pitch head at current DSP picking event times. DSP got 34/37
take-3 pitches correct; both production and matched shared-model pitch heads got
37/37, fixing all three known errors. The matched model has verified source-take
exclusion; the production model has unknown provenance. Repeated development
use of these recordings still limits generalization claims. No live behavior was
changed. CNN needs 250 ms post-onset; see `experiments/PITCH_COMPARISON.md`.

Opt-in pitch-specialist experiment (2026-11-20): see `experiments/pitch_specialists/README.md`.
Its separate launcher uses DSP pitch -> a CNN for that exact pitch -> string/fret,
without provisional DSP placement or fingering correction. Production code and
weights are unchanged by this experiment. Six small CNNs and 24 direct mappings
were trained/built; matched baseline and specialist bundles live in `models/experiments/`.
Both got 66/66 labeled-pitch clips and 34/37 full-replay notes correct. The experimental
router added 2 extra notes versus 0 in the original pipeline. Do not promote it to
the default based on this result. New sessions and fuller same-pitch position
coverage are needed; current take-3 sets have already been used in development.

Review fixes (2026-11-20): recording now restarts after playback, Clear tape resets the
analyzer, and the audio callback never updates widgets. Chord exercises launch in an
interactive console. String training excludes exercise take 3 and `hf_deb` by default,
saves input provenance and resumable epoch checkpoints, and trains partial batches.
Evaluation rejects known take overlap and warns for legacy models without provenance.
The earlier take-3 figures above are regression scores unless that particular model's
training split is independently established. Existing model weights were not changed.
See README for `--holdout-takes`, `--checkpoint`, and `--resume`.

1. **Chords, not more isolated notes.** Record `python record_exercise.py --chords --device "USB Audio CODEC" --channel 1 --takes 3`, then `Training\eval_chords.py --recorded --takes 3`. One down-strum per chord, about one per second, let the previous chord ring. Close the monitor first.
2. Do not fine-tune ChordNet on those takes until take 3 is held out.
3. Picking pitch (octave / still ringing) is the ceiling. Do not enlarge NoteNet. A small octave-vs-ringing rule in `_multi_pitch` is the only picking change worth trying, and only if let-ring take 3 actually moves.
4. Live song check the user cares about: **Kansas — Dust in the Wind**, ~94 BPM, Travis pattern on C / Cmaj7 (`x32000`) / Cadd9 (`x32030`) and the Am family. Use **Picking**. Pinch is strings 5+2 together (~ms, not 25 ms apart). Later notes are ~320 ms apart. Cmaj7 and Cadd9 are **not** in `VOICINGS`. Open G over a ringing C/A is the known pitch failure.

## Conventions

- Do not invent coursework, certifications, or job history if this turns into a resume task.
- Plan mode before a new multi-file architecture. Ask before launching parallel agents.
- Verify UI changes in the running app when a browser or the window can be driven; say what could not be verified.
- String model backups: copy `string_model.pt` before `--save`. Same for `chord_model.pt`.
