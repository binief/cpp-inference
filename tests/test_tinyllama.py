import importlib.util
import os
import sys
import json
import io
import contextlib
from unittest.mock import patch, Mock
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
try:
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'PyTorch and transformers are required')
class LlamaParityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not shutil.which('g++'):
            raise unittest.SkipTest('g++ is required')
        cls.tmp = tempfile.TemporaryDirectory()
        cls.binary = Path(cls.tmp.name) / 'cpu_llm_tokens'
        subprocess.run(['g++', '-std=c++17', '-O2', '-mavx2', '-mfma', '-fopenmp', '-Iinclude',
                        'src/tokens_main.cpp', 'src/engine.cpp', 'src/model.cpp', 'src/tokenizer.cpp',
                        'src/sampler.cpp', 'src/avx2_kernels.cpp', '-o', str(cls.binary)], cwd=ROOT, check=True)
        spec = importlib.util.spec_from_file_location('export_tinyllama', ROOT / 'tools/export_tinyllama.py')
        cls.exporter = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.exporter)
        torch.manual_seed(42)
        config = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
                             num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                             max_position_embeddings=32, bos_token_id=1, eos_token_id=2,
                             attention_bias=False, hidden_act='silu')
        cls.model = LlamaForCausalLM(config).eval()
        cls.out = Path(cls.tmp.name) / 'model'
        cls.exporter.export_weights(cls.model, cls.out, 32)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def call_engine(self, ids, *args):
        return subprocess.run([str(self.binary), '--model', str(self.out), *args],
                              input=' '.join(map(str, ids)), text=True, capture_output=True,
                              env=dict(os.environ, OMP_NUM_THREADS='2'), check=True)

    def test_logits_match_reference_at_multiple_positions(self):
        for ids in ([1], [1, 3, 10, 23], [1, 7, 9, 11, 22, 12, 5]):
            with self.subTest(ids=ids), torch.no_grad():
                expected = self.model(torch.tensor([ids])).logits[0, -1].float()
                result = self.call_engine(ids, '--logits')
                actual = torch.tensor([float(v) for v in result.stdout.split()])
                torch.testing.assert_close(actual, expected, rtol=3e-4, atol=3e-5)

    def test_greedy_generation_matches_reference(self):
        ids = [1, 4, 5]
        expected = []
        with torch.no_grad():
            for _ in range(4):
                token = int(self.model(torch.tensor([ids + expected])).logits[0, -1].argmax())
                if token == self.model.config.eos_token_id:
                    break
                expected.append(token)
        actual = self.call_engine(ids, '--max-tokens', '4')
        self.assertEqual([int(v) for v in actual.stdout.split()], expected)

    def test_persistent_worker_matches_one_shot(self):
        worker = subprocess.Popen([str(self.binary), '--model', str(self.out), '--server'],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                  env=dict(os.environ, OMP_NUM_THREADS='2'))
        try:
            self.assertEqual(worker.stdout.readline().strip(), 'READY')
            for ids in ([1, 4, 5], [1, 8, 3, 7], [1, 4, 5]):
                expected = self.call_engine(ids, '--max-tokens', '4').stdout.split()
                worker.stdin.write('4 ' + ' '.join(map(str, ids)) + '\n')
                worker.stdin.flush()
                result = worker.stdout.readline().split()
                self.assertIn(result[0], ('stop', 'length'))
                self.assertEqual(result[1:], expected)
        finally:
            worker.stdin.close()
            worker.wait(timeout=5)
            worker.stdout.close()

    def test_bad_input_and_context_are_rejected(self):
        for text, extra in [('999', []), ('', []), ('1 2 xx', []), (' '.join(['1']*31), ['--max-tokens', '2'])]:
            result = subprocess.run([str(self.binary), '--model', str(self.out), *extra], input=text,
                                    text=True, capture_output=True, env=dict(os.environ, OMP_NUM_THREADS='2'))
            self.assertNotEqual(result.returncode, 0)

    def test_tokenizer_bridge_and_context_check(self):
        import transformers
        spec = importlib.util.spec_from_file_location('run_tinyllama', ROOT / 'tools/run_tinyllama.py')
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        tokenizer = Mock()
        tokenizer.apply_chat_template.return_value = [1, 4, 5]
        tokenizer.decode.return_value = 'test answer'
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, 'config.json').write_text(json.dumps({'max_seq_len': 8}))
            args = ['run_tinyllama.py', '--model', tmp, '--prompt', 'hello', '--max-tokens', '2']
            with patch.object(sys, 'argv', args), \
                 patch.object(transformers.AutoTokenizer, 'from_pretrained', return_value=tokenizer), \
                 patch.object(runner.subprocess, 'run') as run, contextlib.redirect_stdout(io.StringIO()) as output:
                run.return_value.stdout = '8 9 '
                self.assertEqual(runner.main(), 0)
                self.assertEqual(run.call_args.kwargs['input'], '1 4 5')
                self.assertEqual(output.getvalue().strip(), 'test answer')
                tokenizer.decode.assert_called_with([8, 9], skip_special_tokens=True)
            args[-1] = '6'
            with patch.object(sys, 'argv', args), \
                 patch.object(transformers.AutoTokenizer, 'from_pretrained', return_value=tokenizer), \
                 patch.object(runner.subprocess, 'run') as run, contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(runner.main(), 1)
                run.assert_not_called()

    def test_unsupported_config_fails(self):
        self.model.config.rope_scaling = {'type': 'linear', 'factor': 2.0}
        try:
            with self.assertRaises(ValueError):
                self.exporter.export_weights(self.model, self.out)
        finally:
            self.model.config.rope_scaling = None
