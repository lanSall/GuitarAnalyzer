"""Editable annotation proposals from raw attacks, never verified ground truth."""
from bisect import bisect_left
from datetime import datetime
from uuid import uuid4
from typing import Any, Callable

import numpy as np

from .analyzer_options import CONTINUOUS_ANALYZERS, DEFAULT_ANALYZER, describe_analyzer, make_analyzer
from .sources import RingBuffer
from .records import PluckLabel


def suggest_plucks(audio: np.ndarray, sr: int,
                   progress: Callable[[int], None] = lambda value: None,
                   cancelled: Callable[[], bool] = lambda: False,
                   profile: str = DEFAULT_ANALYZER) -> dict[str, Any] | None:
    """Replay without hardware; retain attacks rejected by downstream note gates.

    Returns None on cancellation. Positions are optional model guesses. Original
    samples, label files and model weights are never written by this function.
    """
    if cancelled():
        return None
    if profile not in CONTINUOUS_ANALYZERS:
        raise ValueError("Pluck suggestions need a continuous pluck analyzer")
    analyzer = make_analyzer(profile, sr, chords="dsp")
    identity = describe_analyzer(analyzer, profile, chords="dsp")
    ring = RingBuffer(sr)
    padded = np.concatenate([audio, np.zeros(round(.6 * sr), np.float32)])
    block = max(1, round(.016 * sr))
    last_progress = -1
    for offset in range(0, len(padded), block):
        if cancelled():
            return None
        ring.write(padded[offset:offset + block])
        analyzer.process(ring)
        percent = min(100, (offset + block) * 100 // len(padded))
        if percent != last_progress:
            progress(percent)
            last_progress = percent
    if cancelled():
        return None
    positions = {round(note.time * sr): note.frets for note in analyzer.tab.notes}
    run_id = uuid4().hex
    events = []
    for candidate in analyzer.onsets.emitted:
        sample = round(candidate["time"] * sr)
        if not 0 <= sample < len(audio):
            continue
        frets = positions.get(sample, {})
        index, fret = next(iter(frets.items())) if len(frets) == 1 else (None, None)
        string = 6 - int(index) if index is not None else None
        fret = int(fret) if fret is not None else None
        events.append(dict(sample=sample, string=string, fret=fret, uncertain=True,
            suggestion=dict(run_id=run_id, sample=sample, string=string, fret=fret,
                            attack_score=float(candidate["score"]))))
    return dict(events=events, run=dict(id=run_id,
        generated_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        method="raw_continuous_pluck_candidates_with_optional_position_guesses",
        analyzer=identity, candidates=len(events)))


def merge_suggestions(existing: list[PluckLabel], proposed: list[PluckLabel], sr: int
                      ) -> tuple[list[PluckLabel], int]:
    """Add candidates farther than 50 ms from a label, retaining every edit."""
    merged = sorted([dict(e) for e in existing], key=lambda e: e["sample"])
    samples = [e["sample"] for e in merged]
    added = 0
    for event in sorted(proposed, key=lambda e: e["sample"]):
        index = bisect_left(samples, event["sample"])
        neighbors = samples[max(0, index - 1):index + 1]
        if any(abs(sample - event["sample"]) <= round(.05 * sr) for sample in neighbors):
            continue
        samples.insert(index, event["sample"])
        merged.insert(index, dict(event, uncertain=True))
        added += 1
    return merged, added
