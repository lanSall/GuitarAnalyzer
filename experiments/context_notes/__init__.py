"""Opt-in before/after-context note model; independent weights and training."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "Training") not in sys.path:
    sys.path.insert(0, str(ROOT / "Training"))
DEFAULT_MODEL = ROOT / "models/experiments/context_notes.pt"
