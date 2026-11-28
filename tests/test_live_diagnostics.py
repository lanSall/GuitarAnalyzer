"""Live pruning retains pending evidence and never changes the tab export."""
from types import SimpleNamespace
import unittest

from guitar_hmi.live_diagnostics import prune_detector_history


class LiveHistoryTests(unittest.TestCase):
    def test_offline_default_keeps_full_diagnostics(self):
        analyzer = SimpleNamespace(onsets=SimpleNamespace(emitted=[dict(time=i) for i in range(100)]))
        prune_detector_history(analyzer, 100)
        self.assertEqual(len(analyzer.onsets.emitted),100)

    def test_live_keeps_recent_evidence_counts_drops_and_leaves_tab_alone(self):
        tab = list(range(1000))
        detector = SimpleNamespace(emitted=[dict(time=i) for i in range(100)],
                                   raw_candidates=[dict(time=i) for i in range(200)])
        analyzer = SimpleNamespace(onsets=detector, diagnostic_history_limit=10, tab=tab)
        prune_detector_history(analyzer, 200)
        self.assertEqual(len(detector.emitted),10)
        self.assertEqual(len(detector.raw_candidates),10)
        self.assertEqual(detector.diagnostic_dropped, dict(emitted=90, raw_candidates=190))
        self.assertEqual(analyzer.tab,list(range(1000)))
        detector.emitted.extend([dict(time=200)]*20)
        prune_detector_history(analyzer,200.2)
        self.assertEqual(len(detector.emitted),20)
        self.assertTrue(all(item['time']==200 for item in detector.emitted))
        prune_detector_history(analyzer,202)
        self.assertEqual(len(detector.emitted),10)
