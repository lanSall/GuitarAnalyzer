# Three new G-pattern takes — 2026-11-26

Local/uncommitted development evaluation. No inference code, model weights or
live settings were changed, and no training ran.

## Inputs and label check

Used the three 14-note takes:

- `20261126_173246_Melody2_015cce9c` — 11.872 seconds.
- `20261126_173755_Melody3_a0e680fb` — 13.080 seconds.
- `20261126_174024_Melody4_530e2fb4` — 13.280 seconds.

All are mono 48 kHz and originally had verified Development labels. The earlier
21.467-second Melody2 snapshot had no labels and was excluded. The older original
14-note benchmark currently has draft working labels and was not included in
this three-take comparison; its prior frozen results remain available.

Melody3 originally marked the low-string attacks at **5.010 s** and **6.120 s**
as open E2. The user explicitly confirmed **string 6, fret 3, G2**. Bass spectral
peaks near 98 Hz also support that correction. The user corrected the working
file while this analysis ran; its draft status was preserved. The evaluation
uses a separate frozen copy of the previously verified labels amended with
those two confirmed corrections. Working review WAVs and labels were not written
by this evaluation. A subsequent Melody4 save changed only its saved timestamp.

Input WAVs, original annotations, review metadata and the three checkpoint files
are preserved in `models/experiments/new_patterns_20261126_inputs_v1.zip`.
Confirmed evaluation copies and their label/source history are in
`models/experiments/new_patterns_20261126_confirmed_inputs/`.

## Complete runtime comparison

Matched output attacks by time alone within ±50 ms, using the retained analyzer
factories and the launcher's 0.7 continuous-detector threshold. Pitch or chart
order never chooses the matching. Each replay appends 0.6 seconds of analysis
silence so the final real attack can finish its decision.

| Take | Context rescue: exact positions | Always-listening: exact positions | Always-listening: missed outputs | Wrong pitch | Right pitch, wrong position | Extra outputs |
|---|---:|---:|---:|---:|---:|---:|
| Melody2 | 7/14 | 10/14 | 2 | 1 | 1 | 0 |
| Melody3 | 7/14 | 9/14 | 3 | 0 | 2 | 0 |
| Melody4 | 8/14 | 10/14 | 2 | 2 | 0 | 0 |
| **Total** | **22/42** | **29/42** | **7** | **3** | **3** | **0** |

Context rescue produced 25 time-matched outputs (17 missed); the continuous
pipeline produced 35 (7 missed). Its raw detector matched **42/42 labeled
attacks**, with **six extra candidates**: two/three/one in Melody2/3/4. Later
acceptance checks rejected those extra candidates. Zero extra final outputs does
not mean the detector itself had no extras.

The remaining errors have distinct causes:

- Three low-string G2 attacks were accepted as the still-ringing open B3. The
  same-pitch repeat exception admitted that old pitch on evidence of an attack
  somewhere in the signal. Broad-band attack evidence does not identify which
  pitch was newly plucked.
- Seven true candidates were rejected after detection: four low G2s, one open
  D3 and two open G3s. Melody2 at 4.520 s already predicts the correct G2 but its
  5.43 dB sustained rise falls just below the 6 dB gate.
- Three outputs had the right pitch on the wrong position: Melody2's last open
  G3 became D-string fret 5; two Melody3 open D3s became A-string fret 5.

## Diagnostic context probe

At the 42 supplied attack times, the existing context model's own heads predict
**42/42 pitches and 39/42 positions**. Its three position errors are open D3s
assigned to A-string fret 5 in Melody3. The same probe proposes a note for three
of the six extra detector candidates.

This is a diagnostic with attack times supplied, without the complete runtime
acceptance sequence. It is **not 39/42 demonstrated live accuracy**. It supports
testing a more selective use of context when the shared classifier repeats a
ringing pitch or a genuine new pitch fails the rise check. That experiment must
score false outputs and the older recordings as well as these three takes.
The current analyzer remains available with its existing behavior.

## Limits and artifacts

These are same-session, same-chord Development examples. Labels were assisted by
the continuous detector and human-confirmed; their timings inherit suggestion
positions. The apparent 42/42 detector recall is conditional on those labels and
does not establish recall on unseen or independently annotated playing. No fresh
session/holdout accuracy or native hardware performance is claimed.

Checkpoint/source checks found no matching WAV hashes in the context/pluck
training/validation manifests. The older shared model has no complete training
manifest, so its source exclusion cannot be established that way. All checkpoint
hashes and original WAVs were unchanged. The ZIP integrity check passed.

Canonical reports under `models/experiments/` (gitignored):

- `new_patterns_20261126_confirmed_baseline.json` — both complete pipelines.
- `new_patterns_20261126_confirmed_detector.json` — raw candidates and gates.
- `new_patterns_20261126_confirmed_context_probe.json` — supplied-time probe.
- `new_patterns_20261126_validation.json` — hash/label checks and report identities.

Earlier `baseline_v1`, `baseline_v2`, `detector_v1` and `context_probe_v1` reports
remain as intermediate observations. The v1 labels precede the G2 correction;
the v2 baseline excludes Melody3 because its working file became a draft during
the check. Use the **confirmed** reports above for the three-take results.
