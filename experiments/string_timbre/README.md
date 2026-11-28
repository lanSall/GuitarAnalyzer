# Conditional-string research — archived

The learned conditional string head did not transfer well to real playing. Its
source includes the old ringing-cancellation prototype; main v6 and the retained
v4 benchmark use `context_decisions/cancellation.py` and `phase.py`.

Archived on November 28, 2026. The original source, guide and research-only tests
are preserved byte-for-byte in [failed_models_20261128.zip](../archive/failed_models_20261128.zip),
alongside the other rejected learned-model study. `MANIFEST.json` inside the ZIP
records all 25 original file hashes and source commit
`74e8b638683545d49b7f3dbffe81204fc339cd0a`. No weights, recordings or reports were removed.

To reproduce an old study, use a **separate complete checkout at the manifest's
source commit** (`74e8b63`), then extract the archive into it. This preserves the
original flat Training imports; the current application uses package imports.
The extraction restores the original experiment paths and tests;
do not extract it into the active working copy unless deliberately restoring them.
From the active checkout, replacing the destination below with that separate copy:

```powershell
python -m zipfile -e experiments/archive/failed_models_20261128.zip C:\path\to\separate\GuitarAnalyzer
```

Read the restored original README for training/evaluation commands. Supply the
original local model/data/report artifacts separately. Historical NNLS probes also
require SciPy; it is not an application dependency. For an exact historical source
snapshot, use the manifest's source commit in that separate checkout.

Current v6/v4 inference, training of active models and accuracy benchmarks do not
need this archive. The retained policy replays use `experiments/evaluation_inputs.py`
for frozen input selection rather than importing an unsuccessful learned model.
