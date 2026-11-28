# Setup, label recovery and a reproducible demo

These changes are included in the **November 28, 2026 source release**. V6's weights and
decision policy are unchanged. See [the changelog](changelog.md) for validation.

## Recoverable CPU setup

Use standard 64-bit Windows CPython 3.12, 3.13 or 3.14, excluding 3.14.1.
The reference machine runs 3.14.2. Double-click Guitar Analyzer.bat or run:

```powershell
python bootstrap.py --prepare
```

The bootstrap uses the standard library before dependencies exist. It checks exact
runtime versions on every launch, repairs missing/mismatched packages from
requirements-cpu.lock.txt, and verifies native imports and CPU PyTorch before
marking setup ready. Failed installation/import leaves setup retryable even when
.venv exists. Requirements or interpreter changes invalidate the readiness stamp.
A matching environment is reused; unrelated optional packages are not removed.
An incompatible existing .venv requires renaming it and creating a fresh one with
a supported Python; setup does not delete it.

The lock contains the runtime dependency closure and official SHA-256 wheel
hashes for Windows AMD64 on all three Python versions. PyMuPDF's declared layout,
ONNX and LLM dependencies are included because this runtime requires them. This
is not a freeze of the separate TabCNN environment. Maintainers can deliberately
regenerate the lock from a tested environment with:

```powershell
python -m tools.lock_runtime
```

This reads official PyPI/PyTorch metadata and records a wheel manifest under
models/experiments. It does not install packages. First setup needs internet and
downloads sizable Qt/PyTorch dependencies.

## Conflicting saves and recovery drafts

Each labeler remembers the annotations.json revision it opened or last saved.
Saving takes a cooperative cross-process lock, checks the revision and WAV hash,
and replaces the sidecar using its own flushed temporary file. A second window
with stale edits receives a conflict message; newer saved labels remain intact.
Reopen to compare the latest saved version, then recover your edits if needed.
Legacy programmatic save_labels callers can supply expected_revision too; the
GUI always does.

Unsaved edits are copied after an 800 ms debounce into a separate per-window
.label_drafts folder alongside the recording. Shutdown also flushes pending
edits. **Recover draft…** loads a matching draft as unverified edits with Undo;
it does not overwrite annotations.json or verify anything automatically. Check
recovered labels against the latest saved version before saving. A successful
save or explicit Discard removes only that window's draft. Other windows' drafts
are retained. Trimming preserves unsaved edits on the original in a recovery
draft, then starts a fresh revision/history on the trimmed copy.

Recovery files never enter benchmarks or training automatically. They are bound
to the exact waveform hash. Invalid/outdated-waveform drafts are ignored and
retained for manual inspection. An abrupt crash can lose the last 800 ms of edits;
storage failure is reported. The cooperative lock protects application writers,
not external tools that ignore it. Do not externally edit audio while labeling.

## Persistent local diagnostics

Launcher, live/review, tuner, recorder, benchmark and setup keep per-process
rotating logs under logs/ (2 MB each, two backups, old process logs pruned at
startup). Output and Python/thread exceptions are recorded with pythonw too.
Native crashes may still need system diagnostics. A read-only log directory
cannot provide persistent logs.

Choose **Diagnostics** in the launcher, or:

```powershell
python run_doctor.py --analyzer cnn_plucks_v6
python run_doctor.py --analyzer dsp --no-audio --output diagnostics.json
```

Reports contain interpreter/platform, runtime versions, checkpoint hashes and,
unless disabled, available audio device names. They do not open an input stream
or include audio, environment variables or credentials. Reports contain local
paths/device names; review them before sharing. logs/ is gitignored.

## Live history and endurance checks

Live microphone runs retain up to 4,096 old emitted peaks/raw candidates, plus
the most recent second needed for pending classification. Pruning occurs after
classification. Full tab notes and exports are retained; overall memory still
grows with a longer song. Aggregate dropped-history counts and periodic process
time/detector-overrun logs remain available. Offline replay, simulation,
suggestions and benchmarks keep complete diagnostic history.

```powershell
python -m tools.soak_test path\audio.wav --minutes 30 --report models\experiments\new-soak.json
```

The headless endurance check repeats Development audio and records history
maxima, tab count, process time, RSS samples and detector overruns. Repeated
clips are not new accuracy evidence.

## Windows regression workflow

.github/workflows/windows-tests.yml defines Python 3.12/3.14 Windows jobs using
locked CPU setup, offscreen unittest discovery and source-only diagnostics.
Only explicit test/setup logs and diagnostic reports are uploaded, with 14-day
retention. Private recordings/weights are excluded. Weight-dependent tests skip
when checkpoints are absent; recorded accuracy is validated locally. The
workflow starts when source changes are pushed; creating it locally does not
mean GitHub has run or passed it.

## Local demo package

Build a ZIP from current source, the three v6 checkpoints and one already checked
Development recording:

```powershell
python -m tools.build_demo --recording review_recordings\TAKE\audio.wav --output dist\GuitarAnalyzer-v6-demo.zip
python -m tools.build_demo --verify dist\GuitarAnalyzer-v6-demo.zip
```

The package includes Run demo.bat, DEMO.md and a SHA-256 manifest for every file.
It records the base Git commit and whether local changes exist; hashes identify
the actual snapshot. Sorted members/fixed timestamps make repeated builds from
identical inputs byte-for-byte reproducible. Existing ZIPs are preserved.
Verification uses the standard library and works before dependency setup. Hashes
detect changes against the manifest, not a maliciously rewritten manifest.

Extract the whole package into a writable folder and run Run demo.bat. Setup
downloads dependencies once, then opens the checked recording in Review with
main v6. Choose Replay model to run it; no input hardware is required. Guitar
Analyzer.bat still opens the normal launcher. Originals remain unchanged. The
reused example demonstrates behavior and is not an independent test. dist/ is
gitignored; no recording, checkpoint, virtualenv or ZIP is published automatically.
