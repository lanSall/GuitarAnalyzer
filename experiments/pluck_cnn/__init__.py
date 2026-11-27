"""Opt-in continuously evaluated attack detector; existing pitch/string models stay separate."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "Training") not in sys.path:
    sys.path.insert(0, str(ROOT / "Training"))
DEFAULT_MODEL = ROOT / "models/experiments/pluck_cnn_v1.pt"
