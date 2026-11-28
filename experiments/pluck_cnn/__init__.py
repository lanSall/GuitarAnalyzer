"""Opt-in continuously evaluated attack detector; existing pitch/string models stay separate."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = ROOT / "models/experiments/pluck_cnn_v1.pt"
