"""Guard fresh-session selection and honest error denominators."""
import json
import tempfile
import unittest
from pathlib import Path

from experiments.evaluate_fresh import select_takes, summarize


class FreshEvaluationTests(unittest.TestCase):
    def test_latest_retries_replace_only_the_same_exercise_and_take(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for folder, exercises in [("cnn_validation", ["open_strings", "c_arpeggio"]),
                                      ("repeat_validation", ["repeat_g", "repeat_high_fs", "repeat_low_e"])]:
                for exercise in exercises:
                    for take in range(1, 5):
                        path = root / folder / "old" / f"{exercise}_t{take}.json"
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_text(json.dumps(dict(exercise=exercise, take=take,
                                                        condition=f"condition{take}", recorded_at="2026-11-26T12:00:00")))
                        path.with_suffix(".wav").touch()
            retry = root / "cnn_validation/new/open_strings_t3.json"
            retry.parent.mkdir(parents=True)
            retry.write_text(json.dumps(dict(exercise="open_strings", take=3,
                                             condition="condition3", recorded_at="2026-11-26T12:30:00")))
            retry.with_suffix(".wav").touch()
            selected = select_takes(root)
            self.assertEqual(len(selected), 20)
            self.assertIn(retry, [p for p, _ in selected])
            self.assertNotIn(root / "cnn_validation/old/open_strings_t3.json", [p for p, _ in selected])
            retry.with_suffix(".wav").unlink()
            with self.assertRaisesRegex(ValueError, "Missing WAV"):
                select_takes(root)

    def test_expected_counts_include_missed_notes_and_extras_are_separate(self):
        result = dict(exercise="repeat_g", condition="soft_fast", expected=8,
                      aligned=4, pitch=3, exact=2, extras=1,
                      counts={"onsets": 9, "quiet": 3, "rise_rejected": 1, "accepted": 5})
        summary = summarize([result])
        self.assertEqual(summary["all"]["expected"], 8)
        self.assertEqual(summary["all"]["exact"], 2)
        self.assertEqual(summary["all"]["extras"], 1)
        self.assertEqual(summary["all"]["candidate_quiet"], 3)
        self.assertEqual(summary["repeats/soft_fast"], summary["all"])


if __name__ == "__main__":
    unittest.main()
