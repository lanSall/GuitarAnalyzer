"""The display pulses on received attacks, including delayed and repeated notes."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import unittest
from tests.qt_support import QtTestCase
from unittest.mock import patch

from PySide6.QtWidgets import QApplication

from guitar_hmi.analysis import Event, StringState
from guitar_hmi.ui import ATTACK_FLASH_S, FretboardWidget


def attack(strike_id, onset, index=0, fret=0):
    return Event(onset, onset + .25, "note", "test", {index: fret}, {index: strike_id})


class FretboardAttackTests(QtTestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.w = FretboardWidget()
        self.strings = [StringState(i) for i in range(6)]

    def tearDown(self):
        self.w.close()

    def _state(self, sid, onset, index=0, fret=0, midi=40):
        self.strings[index] = StringState(index, active=True, fret=fret, midi=midi,
            onset=onset, strike_id=sid, quality="ringing", level_db=-35)

    def test_delayed_prediction_flashes_on_display_arrival_and_fades(self):
        self._state(1, 1)
        with patch("guitar_hmi.ui.time.monotonic", return_value=100):
            self.w.set_state(self.strings, 1.3, [attack(1, 1)])
            self.assertEqual(self.w._attack_strength(0), 1)
        with patch("guitar_hmi.ui.time.monotonic", return_value=100 + ATTACK_FLASH_S + .01):
            self.assertEqual(self.w._attack_strength(0), 0)
        self.assertEqual(self.w._repeat_counts[0], 1)

    def test_same_note_replucks_flash_again_but_sustain_does_not(self):
        self._state(1, 1)
        with patch("guitar_hmi.ui.time.monotonic", return_value=100):
            self.w.set_state(self.strings, 1.3, [attack(1, 1)])
        # Mutating the same state object must not hide the changed identity.
        self.strings[0].strike_id = 2
        self.strings[0].onset = 1.4
        with patch("guitar_hmi.ui.time.monotonic", return_value=100.4):
            self.w.set_state(self.strings, 1.7, [attack(2, 1.4)])
            self.assertEqual(self.w._attack_strength(0), 1)
        self.assertEqual(self.w._repeat_counts[0], 2)
        with patch("guitar_hmi.ui.time.monotonic", return_value=101):
            self.strings[0].level_db = -42
            self.w.set_state(self.strings, 1.8, [])
            self.assertEqual(self.w._attack_strength(0), 0)
        self.assertEqual(self.w._repeat_counts[0], 2)

    def test_two_attacks_in_one_ui_frame_are_counted(self):
        self._state(2, 1.1)
        self.w.set_state(self.strings, 1.4, [attack(1, 1), attack(2, 1.1)])
        self.assertEqual(self.w._repeat_counts[0], 2)

    def test_pitch_or_release_resets_consecutive_count(self):
        self._state(1, 1)
        self.w.set_state(self.strings, 1.3, [attack(1, 1)])
        self._state(2, 1.4, fret=2, midi=42)
        self.w.set_state(self.strings, 1.7, [attack(2, 1.4, fret=2)])
        self.assertEqual(self.w._repeat_counts[0], 1)
        self.strings[0].active = False
        self.w.set_state(self.strings, 1.8, [])
        self.assertNotIn(0, self.w._repeat_counts)

    def test_model_revisions_do_not_create_another_pluck(self):
        self._state(1, 1)
        with patch("guitar_hmi.ui.time.monotonic", return_value=100):
            self.w.set_state(self.strings, 1.1, [attack(1, 1)])
        # The trained chord adapter can issue a replacement strike ID at the same onset.
        self._state(2, 1, fret=2, midi=42)
        with patch("guitar_hmi.ui.time.monotonic", return_value=101):
            self.w.set_state(self.strings, 1.3, [attack(2, 1, fret=2)])
            self.assertEqual(self.w._attack_strength(0), 0)
        self.assertEqual(self.w._repeat_counts[0], 1)

    def test_replay_reset_accepts_reused_ids_and_clears_counts(self):
        self._state(1, 1)
        self.w.set_state(self.strings, 1.3, [attack(1, 1)])
        self.w.reset_attacks()
        self.assertEqual(self.w._repeat_counts, {})
        with patch("guitar_hmi.ui.time.monotonic", return_value=102):
            self.w.set_state(self.strings, 1.3, [attack(1, 1)])
            self.assertEqual(self.w._attack_strength(0), 1)
        self.assertEqual(self.w._repeat_counts[0], 1)
        self.w.set_state([], 0, [])
        self.assertEqual(self.w._repeat_counts, {})


if __name__ == "__main__":
    unittest.main()
