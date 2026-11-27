# Offline pitch-attack experiments

This package contains the 2026-11-26 CPU training and diagnostic studies. Neither
new pitch network is used by the launcher: real results were weaker than
synthetic validation. See [comparison and next options](../context_decisions/PITCH_AGREEMENT.md).
The selected policy is `context_decisions/agreement.py`.

`train.py` uses synthetic sequences from original isolated clips, excludes
exercise/review sources and a whole source session, checks exact training/validation
hash separation and saves completed-epoch checkpoints. Both networks retain
frequency position; the longer version uses155 ms future context. Training and
validation generators are independent. Existing inference outputs are protected.

For a new run (the initial filenames are occupied):

```powershell
.\.venv\Scripts\python.exe -m experiments.attack_pitch.train --long-context --out models/experiments/attack_pitch_trial2.pt --epochs 25 --steps 40 --batch-size 16 --threads 2
```

To resume an interrupted run, repeat its settings/output and add
`--resume models/experiments/attack_pitch_trial2.checkpoint.pt`. Source manifests,
architecture, total epochs and settings must match. Optimizer, schedule, best
weights, history and both random states are saved. An interruption after a saved
epoch reproduces the uninterrupted run; unsaved partial steps are replayed.

`screen.py`/`string_screen.py` supply verified attack times: classification
diagnostics without detection/rejection. `evaluate.py` replays the complete
pipeline and separates timed scores from chart-aligned regressions. `evidence.py`
collects all raw candidates, including rejected/false proposals, without editing
annotations. Reports cannot be overwritten.

`dictionary.py` tests NNLS and template correlation and additionally requires
SciPy. Live `cnn_plucks_v3` and trainers do not depend on SciPy; no package was
installed. `spectral.py` is the original study implementation retained with its
source archive; the exposed agreement policy has its own documented helper.
