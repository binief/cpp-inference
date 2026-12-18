import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'PyTorch is not installed')
class TinyTrainingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location('tiny_training', ROOT / 'tools/train_tiny.py')
        cls.trainer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.trainer)
        if not shutil.which('g++'):
            raise unittest.SkipTest('g++ not installed')
        cls.tmp = tempfile.TemporaryDirectory()
        cls.binary = Path(cls.tmp.name) / 'parity'
        cmd = ['g++', '-std=c++17', '-O2', '-mavx2', '-mfma', '-fopenmp', '-Iinclude',
               'tests/tiny_parity.cpp', 'src/engine.cpp', 'src/model.cpp', 'src/tokenizer.cpp',
               'src/sampler.cpp', 'src/avx2_kernels.cpp', '-o', str(cls.binary)]
        subprocess.run(cmd, cwd=ROOT, check=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def compare(self, model_dir, prompt):
        c = json.loads((model_dir / 'config.json').read_text())
        vocab = json.loads((model_dir / 'vocab.json').read_text())
        model = self.trainer.TinyModel(c)
        model.load_binary(model_dir / 'weights.bin')
        ids = [c['bos_token_id']] + self.trainer.encode(prompt, vocab)
        with torch.no_grad():
            expected = model(torch.tensor([ids]))[0, -1]
        env = dict(os.environ, OMP_NUM_THREADS='2')
        lines = subprocess.check_output([str(self.binary), str(model_dir), prompt], cwd=ROOT, env=env, text=True).splitlines()
        self.assertEqual([int(x) for x in lines[0].split()], ids)
        actual = torch.tensor([float(x) for x in lines[1].split()])
        torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-4)

    def test_cpp_parity_before_and_after_training(self):
        self.compare(ROOT / 'examples/tiny_model', 'Fact:A=red;Question:A?Answer:')
        trained = Path(self.tmp.name) / 'trained'
        subprocess.run([sys.executable, str(ROOT / 'tools/train_tiny.py'), '--out', str(trained),
                        '--steps', '2', '--threads', '2'], cwd=ROOT, check=True, capture_output=True)
        self.compare(trained, 'Fact:B=blue;Question:B?Answer:')

    def test_unknown_bytes_are_rejected(self):
        vocab = json.loads((ROOT / 'examples/tiny_model/vocab.json').read_text())
        with self.assertRaises(ValueError):
            self.trainer.encode('space here', vocab)
