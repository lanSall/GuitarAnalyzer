"""Pitch-specific attacks, separate from the existing live models."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / 'Training') not in sys.path:
    sys.path.append(str(ROOT / 'Training'))
DEFAULT_MODEL = ROOT / 'models/experiments/attack_pitch_v1.pt'
