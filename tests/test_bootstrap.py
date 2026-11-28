"""An interrupted installation must remain retryable even with an existing venv."""
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest

import bootstrap


class BootstrapTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root/'.venv/Scripts').mkdir(parents=True)
        (self.root/'.venv/Scripts/python.exe').touch()
        (self.root/'.venv/Scripts/pythonw.exe').touch()
        (self.root/'requirements-cpu.lock.txt').write_text('numpy==2.5.4\n', encoding='utf-8')
        (self.root/'requirements.txt').write_text('numpy\n', encoding='utf-8')
        self.versions = {'numpy': '2.5.4'}
        self.calls = []
        self.fail_install = False
        self.fail_import = False

    def runner(self, command, **kwargs):
        self.calls.append(command)
        if 'pip' in command:
            if self.fail_install:
                raise subprocess.CalledProcessError(1, command)
            self.versions = {'numpy': '2.5.4'}
        if '-c' in command and 'm.version' in command[2]:
            return SimpleNamespace(returncode=0, stdout=json.dumps(dict(python=[3,14,2], versions=self.versions)))
        if '-c' in command and self.fail_import:
            raise subprocess.CalledProcessError(1, command)
        return SimpleNamespace(returncode=0)

    def test_existing_matching_environment_is_checked_without_pip(self):
        bootstrap.prepare(self.root, self.runner)
        first = len(self.calls)
        bootstrap.prepare(self.root, self.runner)
        self.assertFalse(any('pip' in call for call in self.calls))
        self.assertEqual(len(self.calls)-first, 1)  # metadata is checked every time
        (self.root/'requirements.txt').write_text('numpy\n# updated\n', encoding='utf-8')
        first = len(self.calls)
        bootstrap.prepare(self.root, self.runner)
        self.assertEqual(len(self.calls)-first, 2)  # changed fingerprint rechecks native imports

    def test_failed_install_retries_with_existing_interpreter(self):
        self.versions = {}
        self.fail_install = True
        with self.assertRaises(subprocess.CalledProcessError):
            bootstrap.prepare(self.root, self.runner)
        self.assertFalse((self.root/'.venv/guitar-runtime-ready.json').exists())
        self.fail_install = False
        bootstrap.prepare(self.root, self.runner)
        self.assertEqual(sum('pip' in call for call in self.calls), 2)
        self.assertEqual(sum('ensurepip' in call for call in self.calls), 2)
        self.assertTrue((self.root/'.venv/guitar-runtime-ready.json').exists())

    def test_partial_venv_with_missing_pythonw_is_repaired(self):
        (self.root/'.venv/Scripts/pythonw.exe').unlink()
        bootstrap.prepare(self.root, self.runner)
        self.assertTrue(any('venv' in call for call in self.calls))

    def test_failed_native_import_never_marks_environment_ready(self):
        self.fail_import = True
        with self.assertRaises(subprocess.CalledProcessError):
            bootstrap.prepare(self.root, self.runner)
        self.assertFalse((self.root/'.venv/guitar-runtime-ready.json').exists())
        self.fail_import = False
        bootstrap.prepare(self.root, self.runner)
        self.assertTrue((self.root/'.venv/guitar-runtime-ready.json').exists())

    def test_supported_versions_match_locked_targets(self):
        for version in ((3,12,0), (3,13,2), (3,14,2)):
            self.assertTrue(bootstrap.supported_python(version))
        for version in ((3,10,0), (3,11,4), (3,14,1), (3,15,0)):
            self.assertFalse(bootstrap.supported_python(version))
