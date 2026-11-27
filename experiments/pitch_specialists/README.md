# Pitch specialists — retired 2026-11-26

This experiment was removed locally at the user's request to delete dead ends.
Its six per-pitch CNNs did not improve string/fret accuracy over the existing
shared model. Both inherited the same DSP pitch errors; the experimental router
also added events. These small development sets do not prove the approach could
never work, but provide no reason to maintain it alongside the newer pipeline.

| Original evaluation | Specialists | Matched shared model |
|---|---:|---:|
| Correct labeled pitch supplied, 66 extracted take-3 clips | 66/66 | 66/66 |
| Ambiguous-pitch subset | 39/39 | 39/39 |
| DSP replay, same experimental router, 37 expected notes | 34/37, 2 extras | 34/37, 2 extras |
| Original pipeline with fingering | Not applicable | 34/37, 0 extras |

Deleted: specialist inference/training/evaluation/launcher code, its tests, and
`models/experiments/pitch_specialists.pt` / `shared_matched.pt`. The latter was a
separate comparison checkpoint, not the active `models/string_model.pt`.
Historical reports remain in `models/experiments/`; the local cleanup record
`retired_model_cleanup_20261126.json` records deleted and retained weight hashes.
No recordings, labels, active weights, resume checkpoints or baseline archives
were deleted. This cleanup is local/uncommitted, not published.

The launcher now offers DSP, trained string/chord models, context rescue and the
always-listening pluck CNN. Saved specialist preferences migrate to trained mode.
The regular/soft/repeated-note CNN presets were also consolidated into context
rescue; their useful shared implementation remains in use by the current models.

The conditional 66-clip score used notes DSP had previously identified correctly.
The 37-note exercises were repeatedly used in development. These historical
figures are not independent generalization or live-hardware accuracy claims.
