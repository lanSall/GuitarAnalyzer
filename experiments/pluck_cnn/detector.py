"""Streaming framewise CNN scanning, without a DSP onset prerequisite."""
from collections import deque

import numpy as np
import torch

from . import DEFAULT_MODEL
from .model import SR, FFT, HOP, FUTURE, CHANGE_LAG, PluckPredictor


class CnnPluckDetector:
    def __init__(self, sr, model_path=DEFAULT_MODEL, threshold=None):
        if sr != SR:
            raise ValueError(f"Pluck CNN needs {SR} Hz")
        self.sr = sr
        self.predictor = PluckPredictor(model_path)
        self.threshold = self.predictor.threshold if threshold is None else float(threshold)
        if not 0 < self.threshold < 1:
            raise ValueError("Pluck confidence threshold must be between zero and one")
        self.refractory = round(.045*sr)  # Analyzer may set its usual picking/chord interval.
        self.lookahead = (FUTURE+1)*HOP
        self._next = 0
        self._last_total = 0
        self._recent = deque(maxlen=3)
        self._last_onset = -10**12
        self.scores = deque(maxlen=2000)
        self.emitted = []
        self.overruns = 0

    def scan(self, ring):
        total = ring.total
        if total < self._last_total:
            self._next = 0
            self._recent.clear()
            self._last_onset = -10**12
            self.emitted.clear()
            self.scores.clear()
        self._last_total = total
        end = total//HOP
        ready = end-FUTURE
        if ready <= self._next:
            return []
        start = max(0, self._next-FUTURE-CHANGE_LAG)
        earliest = start*HOP-(FFT-HOP)
        if max(0, earliest) < max(0, total-ring.size):
            self.overruns += 1
            self._next = (total-ring.size+FFT+HOP-1)//HOP+FUTURE+CHANGE_LAG
            self._recent.clear()
            return []
        audio = torch.from_numpy(ring.get_range(earliest, end*HOP)).reshape(1, -1)
        scores = self.predictor.probabilities(audio, pad=False)[0].numpy()
        emitted = []
        for frame in range(self._next, ready):
            score = float(scores[frame-start])
            self.scores.append((frame, score))
            self._recent.append((frame, score))
            if len(self._recent) == 3:
                before, center, after = self._recent
                onset = (center[0]+1)*HOP
                gap = max(self.refractory, self.predictor.gap_frames*HOP)
                if (center[1] >= self.threshold and center[1] >= before[1]
                        and center[1] > after[1] and onset-self._last_onset >= gap):
                    emitted.append(onset)
                    self.emitted.append(dict(time=onset/self.sr, score=center[1], reported_at=total/self.sr))
                    self._last_onset = onset
        self._next = ready
        return emitted


def make_analyzer(sr, path=DEFAULT_MODEL, threshold=None):
    from experiments.context_notes.analyzer import ContextFallbackAnalyzer
    analyzer = ContextFallbackAnalyzer(sr)
    analyzer.onsets = CnnPluckDetector(sr, path, threshold)
    analyzer.name = "EXPERIMENT: continuous pluck CNN + context pitch/string"
    return analyzer
