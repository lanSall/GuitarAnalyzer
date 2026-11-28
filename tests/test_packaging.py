"""Public training commands and inference imports must work independently of order."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class PackagingTests(unittest.TestCase):
    def test_legacy_training_scripts_accept_help_from_another_working_directory(self):
        names = ('Training', 'train_chords', 'templates', 'eval_chords',
                 'eval_exercises', 'exercise_clips')
        with tempfile.TemporaryDirectory() as directory:
            def check(name):
                return name, subprocess.run(
                    [sys.executable, str(ROOT/'Training'/f'{name}.py'), '--help'],
                    cwd=directory, capture_output=True, text=True, timeout=45)

            with ThreadPoolExecutor(max_workers=2) as pool:
                for name, result in pool.map(check, names):
                    with self.subTest(script=name):
                        self.assertEqual(result.returncode, 0, result.stderr)
                        self.assertIn('usage:', result.stdout)

    def test_package_commands_and_runtime_imports_do_not_mutate_sys_path(self):
        for modules in (['Training.features', 'Training.model', 'experiments.context_notes.model'],
                        ['experiments.context_notes.model', 'Training.model', 'Training.features']):
            script = f'''
import importlib,sys
before=list(sys.path)
for name in {modules!r}:
    importlib.import_module(name)
from guitar_hmi.analyzer_options import make_analyzer
make_analyzer('dsp',48000,model_path='nonexistent-legacy-checkpoint.pt')
assert sys.path==before
assert not any(name in sys.modules for name in ('data','features','model','predictor'))
'''
            result = subprocess.run([sys.executable, '-c', script], cwd=ROOT,
                                    capture_output=True, text=True, timeout=45)
            self.assertEqual(result.returncode, 0, result.stderr)
        result = subprocess.run([sys.executable, '-m', 'Training.Training', '--help'], cwd=ROOT,
                                capture_output=True, text=True, timeout=45)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--resume', result.stdout)

    def test_dsp_registry_stays_usable_without_importing_torch(self):
        result = subprocess.run([sys.executable, '-c',
            "import sys; from guitar_hmi.analyzer_options import make_analyzer; "
            "make_analyzer('dsp',48000); assert 'torch' not in sys.modules"],
            cwd=ROOT, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
