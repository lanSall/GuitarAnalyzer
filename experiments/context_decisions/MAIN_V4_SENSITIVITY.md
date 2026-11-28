# Main v4 sensitivity study — 2026-11-26

Historical research following promotion commit 1a98749; source/documentation published in the follow-up commit. Reports and checkpoint files remain local. Since November 28, main v6 is the default and v4 is a retained benchmark; the v4 policy is unchanged. Experimental v5 uses only detector threshold 0.60 instead of 0.70; same three checkpoints and 250 ms context. No training.

| Variant | Timed positions /70 | Timed extras | Exercise positions /172 | Exercise extras | Older positions /37 | Older extras |
|---|---:|---:|---:|---:|---:|---:|
| main | 70 | 1 | 155 | 6 | 37 | 0 |
| detector55 | 70 | 1 | 162 | 7 | 37 | 1 |
| detector60 | 70 | 1 | 161 | 6 | 37 | 0 |
| detector80 | 62 | 0 | 137 | 2 | 37 | 0 |
| rise4 | 70 | 1 | 155 | 8 | 37 | 1 |
| quiet78 | 70 | 3 | 155 | 6 | 37 | 0 |
| context60 | 70 | 1 | 155 | 6 | 37 | 0 |

The 0.60 candidate recovers six net exercise positions with unchanged aggregate extra counts. Fast open strings improve 4/11 → 7/11; fast soft open strings 9/11 → 10/11; fast C arpeggio 6/8 → 7/8. Fast G and low-E repeats each gain one. However normal-slow G repeats lose one previously correct placement and soft-slow G repeats gain an extra; the aggregate counts hide these tradeoffs. A more sensitive 0.55 threshold reaches 162/172 but adds extras in both the wider and older suites.

Lowering the pitch-rise threshold to 4 dB adds extras without recovering correct positions. Lowering the quiet floor to -78 dB adds two extras in the timed suite with no position gains. Lowering agreement context score to 0.60 changes no results. Raising detector threshold to 0.80 loses eight checked attacks. These policies are not promoted.

These are reused development takes, mostly same-session/model-assisted timed G labels. Exercise sequence alignment is not independent onset truth; repeated-pitch ghosts can substitute for misses. No general accuracy claim or calibration guarantee. All study input hashes were rechecked unchanged. Machine-readable details remain local under models/experiments/main_v4_sensitivity_20261126.json.

Main v6 is now recommended for this setup after the owner's live comparison.
V4 and experimental v5 remain available to compare fast/soft passages; save
failures and check the actual plucks. New independently timed takes are still
needed to test transfer beyond reused development recordings. See the
[v6 study and promotion](../attack_refinement/README.md).

Validation: all 165 tests pass. The public v5 factory reproduces 70/70 + one extra, 161/172 + six extras and 37/37 + no extras. Native audio was not retested.
