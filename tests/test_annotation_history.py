"""History must isolate snapshots and preserve save/undo/trim semantics."""
from copy import deepcopy
import unittest

from guitar_hmi.annotation_history import AnnotationHistory


def labels(fret=3):
    return dict(events=[dict(sample=9600, string=6, fret=fret, uncertain=False)],
                suggestion_runs=[], no_notes=False, verified=True, partition='development')


class HistoryTests(unittest.TestCase):
    def test_snapshots_are_isolated_and_undo_restores_the_previous_selection(self):
        history = AnnotationHistory()
        original = labels()
        history.mark_saved(original)
        original['events'][0]['fret'] = 5
        changed = labels(1)
        self.assertTrue(history.record(changed, 9600))
        changed['events'][0]['fret'] = 4
        saved, selection = history.undo(labels(1), 24000)
        self.assertEqual(selection, 9600)
        self.assertEqual(saved, labels())
        self.assertFalse(history.restored(saved))
        redone, selection = history.redo(saved, 9600)
        self.assertEqual(selection, 24000)
        self.assertEqual(redone, labels(1))
        self.assertTrue(history.restored(redone))

    def test_save_preserves_undo_but_trim_reset_discards_previous_recording_history(self):
        history = AnnotationHistory()
        history.mark_saved(labels())
        history.record(labels(1), 9600)
        history.mark_saved(labels(1))
        self.assertTrue(history.can_undo)
        state, _ = history.undo(labels(1), 9600)
        self.assertTrue(history.restored(state))
        trimmed = deepcopy(labels(1))
        trimmed['events'][0]['sample'] = 0
        history.mark_saved(trimmed, reset=True)
        self.assertFalse(history.can_undo)
        self.assertFalse(history.can_redo)
        self.assertFalse(history.restored(trimmed))
