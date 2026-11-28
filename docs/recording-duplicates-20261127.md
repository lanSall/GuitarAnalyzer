# Review recording duplicate audit — 2026-11-27

Local audit only: **15 recordings, 13 unique decoded takes, two duplicate pairs.** No recording, label or metadata file was moved, deleted or merged.

Compared all decoded audio channels exactly, including sample rate and sample count. WAV-header/PEAK timestamps may differ even when the recorded samples are identical. Similar performances, shortened takes and gain changes are not treated as duplicates.

| Same audio | Copy with pluck labels | Unlabelled duplicate | Labels |
|---|---|---|---|
| 10.221 s | `20261126_190817_c1731106` | `20261126_191153_85133b6d` | 14 draft |
| 16.429 s | `20261127_125210_638fb27e` | `20261127_130650_cc28f123` | 42 verified |

The 42-pluck verified labels belong to `review_recordings/20261127_125210_638fb27e/audio.wav`; the later `130650_cc28f123` copy has no annotations. Both decoded WAVs are identical. The existing labels validate against their original WAV.

The older `190817_c1731106` copy has 14 draft labels; `191153_85133b6d` has none. The unlabelled older duplicate also contains completed replay metadata, whereas its labelled counterpart records an incomplete replay. They are audio duplicates with different sidecar information, so deleting or merging either automatically would discard information. Neither copy was altered.

Detailed per-file hashes and label summaries are recorded locally in `models/experiments/review_duplicate_audit_20261127_v1.json`. This audit does not change benchmark inclusion, confirm draft labels or train a model.

Saving the same review again now updates its metadata in the existing folder without rewriting the WAV or changing its annotation hash. Appending audio creates a new recording, keeping old labels with their original audio. Reopen the labelled copy when continuing to check its plucks.
