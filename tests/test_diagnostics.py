"""Diagnostic reports omit audio; pythonw-style failures still reach disk."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from guitar_hmi.diagnostics import diagnostic_report


class DiagnosticsTests(unittest.TestCase):
    def test_no_audio_report_does_not_enumerate_or_record(self):
        with patch('sounddevice.query_devices', side_effect=AssertionError('must not enumerate')):
            report = diagnostic_report('dsp', audio=False)
        self.assertIsNone(report['audio_devices'])
        self.assertEqual(report['checkpoints'], [])
        self.assertNotIn('environment', report)
        self.assertNotIn('audio', report)

    def test_unhandled_exception_is_logged_without_a_console(self):
        with tempfile.TemporaryDirectory() as directory:
            code = ('import sys; sys.stdout=sys.stderr=None; '
                    'from guitar_hmi.diagnostics import initialize_logging; '
                    'initialize_logging("smoke"); '
                    'assert sys.stdout.encoding=="utf-8" and not sys.stdout.isatty(); '
                    'raise RuntimeError("visible-in-log")')
            env = dict(os.environ, GUITAR_LOG_DIR=directory, GUITAR_DISABLE_LOGGING='0')
            result = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, timeout=30)
            self.assertNotEqual(result.returncode, 0)
            logs = list(Path(directory).glob('*.log'))
            self.assertEqual(len(logs),1)
            self.assertIn('RuntimeError: visible-in-log',logs[0].read_text(encoding='utf-8'))
