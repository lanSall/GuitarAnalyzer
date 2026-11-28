"""Opt-in before/after-context note model; independent weights and training."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = ROOT / "models/experiments/context_notes.pt"
