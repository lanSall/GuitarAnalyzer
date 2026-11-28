"""Prune completed detector diagnostics after classification, never tab events."""
import logging
import time


def prune_detector_history(analyzer, now):
    limit = getattr(analyzer, 'diagnostic_history_limit', None)
    if limit is None:
        return
    if limit < 1:
        raise ValueError('Diagnostic history limit must be positive')
    detector = getattr(analyzer, 'onsets', None)
    if detector is None:
        return
    counts = getattr(detector, 'diagnostic_dropped', {})
    for name in ('emitted', 'raw_candidates'):
        history = getattr(detector, name, None)
        if history is None:
            continue
        # Retain all recent entries used by pending classification/weak-onset checks.
        removable = max(0, len(history) - limit)
        count = 0
        while count < removable and history[count]['time'] < now - 1.:
            count += 1
        if count:
            del history[:count]
            counts[name] = counts.get(name, 0) + count
    detector.diagnostic_dropped = counts


class ProcessingStats:
    def __init__(self):
        self.started = time.monotonic()
        self.frames = self.slow = 0
        self.total = self.maximum = 0.

    def add(self, elapsed, budget, detector=None):
        self.frames += 1
        self.slow += elapsed > budget
        self.total += elapsed
        self.maximum = max(self.maximum, elapsed)
        if time.monotonic() - self.started >= 60:
            logging.getLogger(__name__).info(
                'Processing %d frames: mean %.2f ms, max %.2f ms, %d over %.1f ms; detector overruns %d',
                self.frames, self.total/self.frames*1000, self.maximum*1000, self.slow,
                budget*1000, getattr(detector, 'overruns', 0))
            self.__init__()
