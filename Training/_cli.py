"""Compatibility for direct ``python Training/script.py`` commands only."""
from importlib import import_module
from pathlib import Path
import sys


def run(module: str) -> None:
    # A directly executed file starts with Training/ on its search path. Put the
    # project package first, keeping the caller's working directory/arguments.
    # Normal imports and python -m commands never use this bootstrap.
    root = str(Path(__file__).resolve().parents[1])
    if sys.path[0] != root:
        sys.path.insert(0, root)
    command = import_module(f"Training.{module}")
    raise SystemExit(command.main())
