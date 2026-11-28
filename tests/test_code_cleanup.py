"""Guard inference isolation, checkpoint loading and the retired-source archive."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = [ROOT/'models/string_model.pt', ROOT/'models/experiments/context_notes.pt',
           ROOT/'models/experiments/pluck_cnn_v1.pt']


class CleanupTests(unittest.TestCase):
    def test_retired_source_archive_is_complete_and_outside_active_test_discovery(self):
        with zipfile.ZipFile(ROOT/'experiments/archive/failed_models_20261128.zip') as archive:
            self.assertIsNone(archive.testzip())
            manifest = json.loads(archive.read('MANIFEST.json'))
            self.assertEqual(manifest['format'], 'guitar-research-archive-v1')
            for name, entry in manifest['files'].items():
                self.assertEqual(hashlib.sha256(archive.read(name)).hexdigest(), entry['sha256'])
                if name.endswith('.py'):
                    self.assertFalse((ROOT/name).exists(), name)
            self.assertIn('tests/test_attack_pitch.py', manifest['files'])
            self.assertIn('tests/test_string_timbre.py', manifest['files'])

    @unittest.skipUnless(all(p.exists() for p in WEIGHTS), 'requires local weights')
    def test_v6_loads_each_checkpoint_once_without_research_evaluators(self):
        # A fresh process catches accidental import dependencies hidden by test order.
        script = '''
import json,sys
from pathlib import Path
from unittest.mock import patch
import torch
from guitar_hmi.analyzer_options import make_analyzer
load=torch.load
paths=[]
def tracked(path,*args,**kwargs):
    paths.append(str(Path(path).resolve()))
    return load(path,*args,**kwargs)
with patch('torch.load',side_effect=tracked):
    a=make_analyzer('cnn_plucks_v6',48000)
print(json.dumps(dict(paths=paths,modules=list(sys.modules),detector=type(a.onsets).__name__)))
'''
        result = subprocess.run([sys.executable, '-c', script], cwd=ROOT,
                                capture_output=True, text=True, timeout=45)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertCountEqual(report['paths'], [str(p.resolve()) for p in WEIGHTS])
        self.assertEqual(report['detector'], 'ConfidencePeakDetector')
        for name in report['modules']:
            self.assertFalse(name.startswith(('experiments.attack_pitch', 'experiments.string_timbre',
                                             'experiments.evaluate_', 'experiments.cross_string_study')),
                             name)
            self.assertNotIn(name, ('eval_exercises', 'Training.eval_exercises', 'scipy'))

    def test_retained_comparison_tools_import_without_archived_models_or_scipy(self):
        script = '''
import sys
from experiments.attack_refinement.evaluate import factory
from experiments.context_decisions.promotion_study import main
from experiments.evaluation_inputs import attack_clip
assert callable(factory('v6'))
assert not any(n.startswith(('experiments.attack_pitch','experiments.string_timbre','scipy'))
               for n in sys.modules)
'''
        result = subprocess.run([sys.executable, '-c', script], cwd=ROOT,
                                capture_output=True, text=True, timeout=45)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_importer_help_works_without_optional_packages_and_import_fails_before_writes(self):
        script = '''
import sys
from unittest.mock import patch
sys.modules['pyarrow']=None
sys.modules['requests']=None
import import_hf_dataset as importer
with patch.object(importer.shutil,'rmtree') as remove:
    with patch.object(sys,'argv',['import_hf_dataset.py','--help']):
        try: importer.main()
        except SystemExit as exc: assert exc.code==0
        else: raise AssertionError('help did not exit')
    with patch.object(sys,'argv',['import_hf_dataset.py']):
        try: importer.main()
        except SystemExit as exc: assert exc.code==2
        else: raise AssertionError('missing dependencies accepted')
    remove.assert_not_called()
'''
        result = subprocess.run([sys.executable, '-c', script], cwd=ROOT,
                                capture_output=True, text=True, timeout=45)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('requirements-import.txt', result.stderr)


if __name__ == '__main__':
    unittest.main()
