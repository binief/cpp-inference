from contextlib import ExitStack
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import patch
from http.client import HTTPConnection
from http.server import HTTPServer

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('openai_server', ROOT / 'tools/openai_server.py')
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)


class FakeTokenizer:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        assert tokenize and add_generation_prompt
        self.last_messages = messages
        return [1, 4, 5, 6]

    def encode(self, text, add_special_tokens=False):
        return text.split()

    def decode(self, tokens, skip_special_tokens, clean_up_tokenization_spaces=False):
        assert skip_special_tokens
        return ' '.join(map(str, tokens))


class LengthTokenizer:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        assert tokenize and add_generation_prompt
        self.last_messages = messages
        chars = sum(len(message['content']) for message in messages)
        token_count = (chars + 15) // 16 + 4 * len(messages)
        return [1] * token_count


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
        cls.backend.search_backend = 'off'
        cls.backend.mcp_server = None
        cls.backend.playwright_command = app.DEFAULT_PLAYWRIGHT_COMMAND
        cls.backend.fetch_command = app.DEFAULT_FETCH_COMMAND
        cls.backend.free_search_command = app.DEFAULT_FREE_SEARCH_COMMAND
        cls.backend.search_count = 3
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

    def test_stream_matches_nonstream_and_reports_usage(self):
        body = {'model': 'tinyllama', 'messages': [{'role': 'user', 'content': 'hello'}], 'max_tokens': 5}
        status, complete = self.request('POST', '/v1/chat/completions', body)
        self.assertEqual(status, 200)
        conn = HTTPConnection('127.0.0.1', self.http.server_port, timeout=10)
        payload = dict(body, stream=True, stream_options={'include_usage': True})
        conn.request('POST', '/v1/chat/completions', json.dumps(payload),
                     {'Authorization': 'Bearer test-key', 'Content-Type': 'application/json'})
        response = conn.getresponse()
        self.assertEqual(response.status, 200)
        self.assertTrue(response.getheader('Content-Type').startswith('text/event-stream'))
        events = [line[6:] for line in response.read().decode().splitlines() if line.startswith('data: ')]
        conn.close()
        self.assertEqual(events[-1], '[DONE]')
        chunks = [json.loads(item) for item in events[:-1]]
        self.assertTrue(all(c['object'] == 'chat.completion.chunk' for c in chunks))
        self.assertEqual(len({c['id'] for c in chunks}), 1)
        self.assertEqual(chunks[0]['choices'][0]['delta']['role'], 'assistant')
        text = ''.join(c['choices'][0]['delta'].get('content', '') for c in chunks if c['choices'])
        self.assertEqual(text, complete['choices'][0]['message']['content'])
        self.assertEqual(chunks[-2]['choices'][0]['finish_reason'], complete['choices'][0]['finish_reason'])
        self.assertEqual(chunks[-1]['choices'], [])
        self.assertEqual(chunks[-1]['usage'], complete['usage'])
        # A subsequent request must not read leftovers from the previous stream.
        self.assertEqual(self.request('POST', '/v1/chat/completions', body)[1]['choices'], complete['choices'])

    def test_stream_flushes_text_before_generation_finishes(self):
        waiting = threading.Event()
        continue_generation = threading.Event()

        def delayed_events(_limit):
            yield ('token', 1)
            yield ('token', 4)
            waiting.set()
            continue_generation.wait(timeout=5)
            yield ('done', 'length')

        body = {'model': 'tinyllama', 'messages': [{'role': 'user', 'content': 'hello'}],
                'max_tokens': 2, 'stream': True}
        conn = HTTPConnection('127.0.0.1', self.http.server_port, timeout=10)
        try:
            with ExitStack() as stack:
                stack.enter_context(patch.object(self.backend, 'prepare', return_value=([1, 4], 2, [])))
                stack.enter_context(patch.object(self.backend, 'start_stream'))
                stack.enter_context(patch.object(self.backend, 'stream_events', side_effect=delayed_events))
                conn.request('POST', '/v1/chat/completions', json.dumps(body),
                             {'Authorization': 'Bearer test-key', 'Content-Type': 'application/json'})
                response = conn.getresponse()
                self.assertEqual(response.status, 200)
                self.assertTrue(response.getheader('Content-Type').startswith('text/event-stream'))

                def read_event():
                    line = response.readline()
                    self.assertTrue(line.startswith(b'data: '), line)
                    self.assertIn(response.readline(), (b'\n', b'\r\n'))
                    return json.loads(line[6:])

                self.assertEqual(read_event()['choices'][0]['delta']['role'], 'assistant')
                content = read_event()
                self.assertEqual(content['choices'][0]['delta']['content'], '1')
                self.assertTrue(waiting.wait(timeout=1))
                # The generator is paused before its done event, yet text has
                # already reached the client as a flushed SSE chunk.
                continue_generation.set()
                remaining = response.read().decode('utf-8')
                self.assertIn('data: [DONE]', remaining)
        finally:
            continue_generation.set()
            conn.close()

    def test_stream_invalid_requests_fail_before_sse(self):
        body = {'model': 'tinyllama', 'messages': [{'role': 'user', 'content': 'hello'}],
                'stream': True, 'stream_options': {'include_usage': 'yes'}}
        status, data = self.request('POST', '/v1/chat/completions', body)
        self.assertEqual(status, 400)
        self.assertIn('error', data)
        body['stream'] = False
        body['stream_options'] = {'include_usage': True}
        self.assertEqual(self.request('POST', '/v1/chat/completions', body)[0], 400)

    def test_stream_decoder_buffers_incomplete_utf8(self):
        class Tokenizer:
            def decode(self, ids, **kwargs):
                return {(): '', (1,): 'Hi ', (1, 2): 'Hi \ufffd', (1, 2, 3): 'Hi é',
                        (1, 2, 3, 4): 'Hi é world'}[tuple(ids)]
        decoder = app.StreamDecoder(Tokenizer())
        pieces = [decoder.push(i) for i in (1, 2, 3, 4)]
        pieces.append(decoder.push(final=True))
        self.assertEqual(''.join(pieces), 'Hi é world')
        self.assertNotIn('\ufffd', ''.join(pieces))

    def test_models_and_auth(self):
        self.assertEqual(self.request('GET', '/v1/models', key=None)[0], 401)
        status, data = self.request('GET', '/v1/models')
        self.assertEqual(status, 200)
        self.assertEqual(data['data'][0]['id'], 'tinyllama')
        self.assertEqual(self.request('GET', '/health')[0], 200)
        self.assertEqual(self.request('GET', '/missing')[0], 404)

    def test_bad_requests(self):
        base = {'model': 'tinyllama', 'messages': [{'role': 'user', 'content': 'hello'}]}
        for extra in ({'stream': 'true'}, {'temperature': 0.5}, {'n': 2}, {'top_p': 0.9},
                      {'max_tokens': 11}, {'tools': []}, {'messages': [{'role': 'tool', 'content': 'x'}]},
                      {'model': 'other'}, {'messages': [{'role': 'user', 'content': ['image']}]}):
            with self.subTest(extra=extra):
                status, result = self.request('POST', '/v1/chat/completions', dict(base, **extra))
                self.assertIn(status, (400, 404))
                self.assertIn('error', result)

    def test_live_search_is_injected_and_sources_are_returned(self):
        results = [{'title': 'Kerala gold rate today', 'url': 'https://example.test/gold',
                    'snippet': 'Today\'s quoted rate is INR 6,250 per gram.'}]
        body = {'model': 'tinyllama', 'messages': [{'role': 'user', 'content': 'What is today\'s gold rate in INR?'}],
                'max_tokens': 3}
        self.backend.search_backend = 'brave'
        try:
            with patch.object(app, 'search_web', return_value=results) as search:
                status, data = self.request('POST', '/v1/chat/completions', body)
            self.assertEqual(status, 200)
            self.assertEqual(search.call_args.args[0], body['messages'][0]['content'])
            self.assertEqual(search.call_args.args[2], 3)
            answer = data['choices'][0]['message']['content']
            self.assertIn('Live web search excerpts and sources', answer)
            self.assertIn('https://example.test/gold', answer)
            prompt = self.backend.tokenizer.last_messages
            self.assertIn(app.SEARCH_POLICY, prompt[0]['content'])
            self.assertIn('INR 6,250 per gram', prompt[-1]['content'])
        finally:
            self.backend.search_backend = 'off'

    def test_playwright_fetch_search_is_injected_and_sources_are_returned(self):
        results = [{'title': 'Kerala gold rate today', 'url': 'https://example.test/gold',
                    'snippet': 'Fetched page: INR 6,250 per gram.'}]
        body = {'model': 'tinyllama', 'messages': [{'role': 'user', 'content': 'What is today\'s gold rate in INR?'}],
                'max_tokens': 3}
        self.backend.search_backend = 'mcp'
        try:
            with patch.object(app, 'search_with_mcp', return_value=results) as search:
                status, data = self.request('POST', '/v1/chat/completions', body)
            self.assertEqual(status, 200)
            self.assertEqual(search.call_args.args[0], body['messages'][0]['content'])
            self.assertEqual(search.call_args.args[1], app.DEFAULT_PLAYWRIGHT_COMMAND)
            self.assertEqual(search.call_args.args[2], app.DEFAULT_FETCH_COMMAND)
            self.assertEqual(search.call_args.args[3], 3)
            answer = data['choices'][0]['message']['content']
            self.assertIn('Live web search excerpts and sources', answer)
            self.assertIn('https://example.test/gold', answer)
            prompt = self.backend.tokenizer.last_messages
            self.assertIn(app.SEARCH_POLICY, prompt[0]['content'])
            self.assertIn('Fetched page: INR 6,250 per gram.', prompt[-1]['content'])
        finally:
            self.backend.search_backend = 'off'

    def test_free_search_backend_is_injected_and_sources_are_returned(self):
        results = [{'title': 'Kerala gold rate today', 'url': 'https://example.test/gold',
                    'snippet': 'Free Search fetched page: INR 6,250 per gram.'}]
        body = {'model': 'tinyllama', 'messages': [{'role': 'user', 'content': 'What is today\'s gold rate in INR?'}],
                'max_tokens': 3}
        self.backend.search_backend = 'free-search'
        try:
            with patch.object(app, 'search_free_mcp', return_value=results) as search:
                status, data = self.request('POST', '/v1/chat/completions', body)
            self.assertEqual(status, 200)
            self.assertEqual(search.call_args.args, (
                body['messages'][0]['content'], app.DEFAULT_FREE_SEARCH_COMMAND, 3))
            answer = data['choices'][0]['message']['content']
            self.assertIn('Live web search excerpts and sources', answer)
            self.assertIn('https://example.test/gold', answer)
            prompt = self.backend.tokenizer.last_messages
            self.assertIn(app.SEARCH_POLICY, prompt[0]['content'])
            self.assertIn('Free Search fetched page: INR 6,250 per gram.', prompt[-1]['content'])
        finally:
            self.backend.search_backend = 'off'

    def test_live_search_excerpts_are_trimmed_to_fit_context(self):
        original_limit = self.backend.config['max_seq_len']
        original_tokenizer = self.backend.tokenizer
        original_backend = self.backend.search_backend
        results = [
            {'title': f'Source {index}', 'url': f'https://example.test/{index}',
             'snippet': (f'Current price fact {index}. ' * 250)}
            for index in range(1, 4)
        ]
        body = {'model': 'tinyllama',
                'messages': [{'role': 'user', 'content': 'What are the current prices?'}],
                'max_tokens': 10}
        self.backend.config['max_seq_len'] = 120
        self.backend.tokenizer = LengthTokenizer()
        self.backend.search_backend = 'brave'
        try:
            with patch.object(app, 'search_web', return_value=results):
                tokens, limit, used_results = self.backend.prepare(body)
            self.assertEqual(limit, 10)
            self.assertEqual(len(used_results), 3)
            self.assertLessEqual(len(tokens) + limit, self.backend.config['max_seq_len'])
            self.assertTrue(all(len(used['snippet']) < len(original['snippet'])
                                for used, original in zip(used_results, results)))
            self.assertTrue(all(used['snippet'].endswith('…') for used in used_results))
            self.assertIn('Source 3', self.backend.tokenizer.last_messages[-1]['content'])

            # With less remaining context, retain the top-ranked sources and drop the tail.
            self.backend.config['max_seq_len'] = 90
            with patch.object(app, 'search_web', return_value=results):
                tokens, limit, used_results = self.backend.prepare(body)
            self.assertEqual([item['title'] for item in used_results], ['Source 1', 'Source 2'])
            self.assertLessEqual(len(tokens) + limit, self.backend.config['max_seq_len'])
            self.assertNotIn('Source 3', self.backend.tokenizer.last_messages[-1]['content'])
        finally:
            self.backend.config['max_seq_len'] = original_limit
            self.backend.tokenizer = original_tokenizer
            self.backend.search_backend = original_backend

    def test_oversized_conversation_still_returns_context_length_error(self):
        original_limit = self.backend.config['max_seq_len']
        original_tokenizer = self.backend.tokenizer
        original_backend = self.backend.search_backend
        self.backend.config['max_seq_len'] = 120
        self.backend.tokenizer = LengthTokenizer()
        self.backend.search_backend = 'brave'
        body = {'model': 'tinyllama',
                'messages': [{'role': 'user', 'content': 'context ' * 1000}],
                'max_tokens': 10}
        results = [{'title': 'Example', 'url': 'https://example.test/', 'snippet': 'A fact.'}]
        try:
            with patch.object(app, 'search_web', return_value=results):
                status, data = self.request('POST', '/v1/chat/completions', body)
            self.assertEqual(status, 400)
            self.assertEqual(data['error']['code'], 'context_length_exceeded')
            self.assertIn('shorten the conversation', data['error']['message'])
        finally:
            self.backend.config['max_seq_len'] = original_limit
            self.backend.tokenizer = original_tokenizer
            self.backend.search_backend = original_backend

    def test_followup_search_uses_previous_user_question(self):
        messages = [
            {'role': 'user', 'content': 'What is today\'s gold rate in INR?'},
            {'role': 'assistant', 'content': 'Unverified previous answer.'},
            {'role': 'user', 'content': 'Which site did you check?'},
        ]
        self.assertEqual(app.build_search_query(messages),
                         'What is today\'s gold rate in INR? Which site did you check?')

    def test_chained_contextual_followups_keep_the_topic(self):
        messages = [
            {"role": "user", "content": "Who won the 2024 Kerala school games?"},
            {"role": "assistant", "content": "Unverified previous answer."},
            {"role": "user", "content": "What about the runner-up?"},
            {"role": "assistant", "content": "Another unverified answer."},
            {"role": "user", "content": "How many points did they score?"},
        ]
        self.assertEqual(
            app.build_search_query(messages),
            "Who won the 2024 Kerala school games? What about the runner-up? "
            "How many points did they score?",
        )

    def test_missing_brave_key_fails_closed(self):
        body = {'model': 'tinyllama', 'messages': [{'role': 'user', 'content': 'today gold price India'}]}
        self.backend.search_backend = 'brave'
        try:
            with patch.dict(os.environ, {'BRAVE_SEARCH_API_KEY': ''}):
                status, data = self.request('POST', '/v1/chat/completions', body)
            self.assertEqual(status, 503)
            self.assertEqual(data['error']['code'], 'web_search_error')
            self.assertIn('Set BRAVE_SEARCH_API_KEY', data['error']['message'])
            self.assertIsNone(self.backend.process.poll())
        finally:
            self.backend.search_backend = 'off'

    def test_search_failure_does_not_fall_back_to_model_memory(self):
        body = {'model': 'tinyllama', 'messages': [{'role': 'user', 'content': 'latest Kerala news'}]}
        self.backend.search_backend = 'brave'
        try:
            with patch.object(app, 'search_web', side_effect=app.SearchError('provider unavailable')):
                status, data = self.request('POST', '/v1/chat/completions', body)
            self.assertEqual(status, 503)
            self.assertEqual(data['error']['code'], 'web_search_error')
            self.assertIn('no model-only answer was generated', data['error']['message'])
            self.assertIsNone(self.backend.process.poll())
        finally:
            self.backend.search_backend = 'off'

    def test_empty_search_results_fail_closed_before_generation(self):
        body = {"model": "tinyllama", "messages": [{"role": "user", "content": "latest Kerala news"}]}
        self.backend.search_backend = "brave"
        try:
            with patch.object(app, "search_web", return_value=[]), \
                 patch.object(self.backend.tokenizer, "apply_chat_template") as tokenize:
                status, data = self.request("POST", "/v1/chat/completions", body)
            self.assertEqual(status, 503)
            self.assertEqual(data["error"]["code"], "web_search_error")
            self.assertIn("no model-only answer was generated", data["error"]["message"])
            tokenize.assert_not_called()
        finally:
            self.backend.search_backend = "off"

    def test_stream_includes_live_sources(self):
        result = [{'title': 'Kerala news today', 'url': 'https://example.test/news',
                   'snippet': 'A current local report.'}]
        body = {'model': 'tinyllama', 'messages': [{'role': 'user', 'content': 'Today\'s news in Kerala'}],
                'max_tokens': 3, 'stream': True, 'stream_options': {'include_usage': True}}
        self.backend.search_backend = 'brave'
        conn = HTTPConnection('127.0.0.1', self.http.server_port, timeout=10)
        try:
            with patch.object(app, 'search_web', return_value=result):
                conn.request('POST', '/v1/chat/completions', json.dumps(body),
                             {'Authorization': 'Bearer test-key', 'Content-Type': 'application/json'})
                response = conn.getresponse()
                self.assertEqual(response.status, 200)
                events = [line[6:] for line in response.read().decode().splitlines()
                          if line.startswith('data: ')]
            self.assertEqual(events[-1], '[DONE]')
            chunks = [json.loads(event) for event in events[:-1]]
            visible = ''.join(chunk['choices'][0]['delta'].get('content', '')
                              for chunk in chunks if chunk['choices'])
            self.assertIn('Live web search excerpts and sources', visible)
            self.assertIn('https://example.test/news', visible)
            usage = next(chunk['usage'] for chunk in chunks if not chunk['choices'])
            self.assertGreater(usage['completion_tokens'], 0)
        finally:
            self.backend.search_backend = 'off'
            conn.close()

    def test_worker_rejects_invalid_then_resets(self):
        self.backend.process.stdin.write('2 999999\n')
        self.backend.process.stdin.flush()
        self.assertEqual(self.backend.process.stdout.readline().strip(), 'error')
        self.assertEqual(self.request('POST', '/v1/chat/completions',
            {'model': 'tinyllama', 'messages': [{'role': 'user', 'content': 'ok'}], 'max_tokens': 2})[0], 200)


if __name__ == '__main__':
    unittest.main()
