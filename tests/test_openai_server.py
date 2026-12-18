import contextlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import unittest
from http.client import HTTPConnection
from http.server import HTTPServer

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('openai_server', ROOT / 'tools/openai_server.py')
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)


class FakeTokenizer:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        assert tokenize and add_generation_prompt
        return [1, 4, 5, 6]

    def decode(self, tokens, skip_special_tokens):
        assert skip_special_tokens
        return ' '.join(map(str, tokens))


class OpenAITest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not shutil.which('g++'):
            raise unittest.SkipTest('g++ is required')
        cls.tmp = tempfile.TemporaryDirectory()
        cls.binary = Path(cls.tmp.name) / 'worker'
        subprocess.run(['g++', '-std=c++17', '-O2', '-mavx2', '-mfma', '-fopenmp', '-Iinclude',
                        'src/tokens_main.cpp', 'src/engine.cpp', 'src/model.cpp', 'src/tokenizer.cpp',
                        'src/sampler.cpp', 'src/avx2_kernels.cpp', '-o', str(cls.binary)], cwd=ROOT, check=True)
        cls.backend = app.Backend.__new__(app.Backend)
        cls.backend.config = json.loads((ROOT / 'examples/tiny_model/config.json').read_text())
        cls.backend.tokenizer = FakeTokenizer()
        cls.backend.max_output = 10
        cls.backend.process = subprocess.Popen([str(cls.binary), '--model', str(ROOT / 'examples/tiny_model'), '--server'],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1, env=dict(os.environ, OMP_NUM_THREADS='2'))
        assert cls.backend.process.stdout.readline().strip() == 'READY'
        cls.http = HTTPServer(('127.0.0.1', 0), app.Handler)
        cls.http.backend = cls.backend
        cls.http.api_key = 'test-key'
        cls.thread = threading.Thread(target=cls.http.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.http.shutdown()
        cls.thread.join()
        cls.http.server_close()
        cls.backend.close()
        cls.tmp.cleanup()

    def request(self, method, path, body=None, key='test-key'):
        conn = HTTPConnection('127.0.0.1', self.http.server_port, timeout=10)
        headers = {'Authorization': 'Bearer ' + key} if key else {}
        if body is not None:
            headers['Content-Type'] = 'application/json'
            body = json.dumps(body)
        conn.request(method, path, body=body, headers=headers)
        response = conn.getresponse()
        data = json.loads(response.read())
        conn.close()
        return response.status, data

    def test_chat_reuses_real_worker_and_is_deterministic(self):
        body = {'model': 'tinyllama', 'messages': [{'role': 'user', 'content': 'hello'}], 'max_tokens': 3, 'temperature': 0}
        status, result = self.request('POST', '/v1/chat/completions', body)
        self.assertEqual(status, 200)
        self.assertEqual(result['object'], 'chat.completion')
        self.assertEqual(result['choices'][0]['message']['role'], 'assistant')
        self.assertEqual(result['usage']['prompt_tokens'], 4)
        self.assertLessEqual(result['usage']['completion_tokens'], 3)
        status2, second = self.request('POST', '/v1/chat/completions', body)
        self.assertEqual(status2, 200)
        self.assertEqual(result['choices'], second['choices'])
        self.assertEqual(result['usage'], second['usage'])
        self.assertIsNone(self.backend.process.poll())

    def test_models_and_auth(self):
        self.assertEqual(self.request('GET', '/v1/models', key=None)[0], 401)
        status, data = self.request('GET', '/v1/models')
        self.assertEqual(status, 200)
        self.assertEqual(data['data'][0]['id'], 'tinyllama')
        self.assertEqual(self.request('GET', '/health')[0], 200)
        self.assertEqual(self.request('GET', '/missing')[0], 404)

    def test_bad_requests(self):
        base = {'model': 'tinyllama', 'messages': [{'role': 'user', 'content': 'hello'}]}
        for extra in ({'stream': True}, {'temperature': 0.5}, {'n': 2}, {'top_p': 0.9},
                      {'max_tokens': 11}, {'tools': []}, {'messages': [{'role': 'tool', 'content': 'x'}]},
                      {'model': 'other'}, {'messages': [{'role': 'user', 'content': ['image']}]}):
            with self.subTest(extra=extra):
                status, result = self.request('POST', '/v1/chat/completions', dict(base, **extra))
                self.assertIn(status, (400, 404))
                self.assertIn('error', result)

    def test_worker_rejects_invalid_then_resets(self):
        self.backend.process.stdin.write('2 999999\n')
        self.backend.process.stdin.flush()
        self.assertEqual(self.backend.process.stdout.readline().strip(), 'error')
        self.assertEqual(self.request('POST', '/v1/chat/completions',
            {'model': 'tinyllama', 'messages': [{'role': 'user', 'content': 'ok'}], 'max_tokens': 2})[0], 200)


if __name__ == '__main__':
    unittest.main()
