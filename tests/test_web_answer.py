import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

spec = importlib.util.spec_from_file_location("web_answer", Path(__file__).resolve().parents[1] / "tools/web_answer.py")
web = importlib.util.module_from_spec(spec)
spec.loader.exec_module(web)


class Response:
    def __init__(self, data):
        self.data = data
    def __enter__(self):
        return self
    def __exit__(self, *args):
        pass
    def read(self, n):
        return self.data[:n]


class WebAnswerTest(unittest.TestCase):
    def test_search_and_prompt(self):
        data = {"web": {"results": [{"title": "<b>Example</b>", "url": "https://example.org/a", "description": "A &amp; B"}]}}
        def opener(request, timeout):
            self.assertEqual(request.get_header("X-subscription-token"), "secret")
            self.assertNotIn("secret", request.full_url)
            self.assertIn("q=hello+world", request.full_url)
            self.assertIn("country=IN", request.full_url)
            self.assertEqual(timeout, 15)
            return Response(json.dumps(data).encode())
        results = web.search_web("hello world", "secret", opener=opener, country="IN")
        self.assertEqual(results[0]["snippet"], "A & B")
        self.assertIn("[1] Example", web.make_prompt("question", results))
        self.assertIn("untrusted", web.make_prompt("question", results))

    def test_bad_results_and_failures(self):
        for raw in (b"{}", b"not json", json.dumps({"web": {"results": [{"url": "file:///x", "title": "x", "description": "y"}]}}).encode()):
            with self.subTest(raw=raw), self.assertRaises(web.SearchError):
                web.search_web("test", "secret", opener=lambda *a, **k: Response(raw))
        with self.assertRaises(web.SearchError):
            web.search_web("test", "")
        def fail(*args, **kwargs):
            raise HTTPError("https://example.org", 429, "error", {}, None)
        with self.assertRaisesRegex(web.SearchError, "429"):
            web.search_web("test", "secret", opener=fail)

    def test_main_handoff_and_search_only(self):
        results = [{"title": "Example", "url": "https://example.org", "snippet": "Fact"}]
        with patch.dict(os.environ, {"BRAVE_SEARCH_API_KEY": "secret"}), \
             patch.object(web, "search_web", return_value=results), \
             patch.object(web.subprocess, "run") as run, contextlib.redirect_stdout(io.StringIO()):
            run.return_value.returncode = 0
            self.assertEqual(web.main(["question", "--backend", "brave", "--model", "model dir"]), 0)
            command = run.call_args.args[0]
            self.assertIn("model dir", command)
            self.assertIn("Fact", command[command.index("--prompt") + 1])
            run.reset_mock()
            self.assertEqual(web.main(["question", "--backend", "brave", "--search-only"]), 0)
            run.assert_not_called()

    def test_tinyllama_handoff(self):
        results = [{"title": "Example", "url": "https://example.org", "snippet": "Fact"}]
        with patch.object(web, "search_web", return_value=results), \
             patch.object(web.subprocess, "run") as run, contextlib.redirect_stdout(io.StringIO()):
            run.return_value.returncode = 0
            self.assertEqual(web.main(["question", "--backend", "brave", "--model", "model", "--engine-mode", "tinyllama"]), 0)
            command = run.call_args.args[0]
            self.assertTrue(command[1].endswith("run_tinyllama.py"))
            self.assertEqual(command[command.index("--engine") + 1], "./build/cpu_llm_tokens")
            self.assertIn("Fact", command[command.index("--prompt") + 1])

    def test_mcp_real_stdio_handshake_and_summaries(self):
        script = r'''
import json, sys
print("server startup diagnostic", flush=True)
for line in sys.stdin:
    msg = json.loads(line)
    method = msg.get("method")
    if method == "initialize":
        print(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": {"protocolVersion": "2024-11-05"}}), flush=True)
    elif method == "tools/call":
        assert msg["params"]["name"] == "get-web-search-summaries"
        assert msg["params"]["arguments"] == {"query": "test query", "limit": 2}
        print("server log: running search", flush=True)
        text = "Search summaries:\n\n**1. Example**\nURL: https://example.org/\nDescription: Useful text\n\n---\n"
        print(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": {"content": [{"type": "text", "text": text}]}}), flush=True)
'''
        with tempfile.TemporaryDirectory() as tmp:
            server = Path(tmp) / 'fake_server.py'
            server.write_text(script)
            results = web.search_mcp('test query', str(server), 2, node=sys.executable, timeout=5)
            self.assertEqual(results, [{'title': 'Example', 'url': 'https://example.org/', 'snippet': 'Useful text'}])

    def test_mcp_server_exit_includes_stderr_diagnostic(self):
        script = '''
import sys
sys.stdin.readline()
print("MCP startup failed: missing package", file=sys.stderr, flush=True)
sys.exit(7)
'''
        with tempfile.TemporaryDirectory() as tmp:
            server = Path(tmp) / 'broken_server.py'
            server.write_text(script)
            with self.assertRaises(web.SearchError) as raised:
                web.search_mcp('test', str(server), node=sys.executable, timeout=5)
            self.assertIn('MCP server exited before returning search results', str(raised.exception))
            self.assertIn('exit code 7', str(raised.exception))
            self.assertIn('MCP startup failed: missing package', str(raised.exception))

    def test_mcp_timeout(self):
        with tempfile.TemporaryDirectory() as tmp:
            server = Path(tmp) / 'stall.py'
            server.write_text('import time; time.sleep(10)')
            with self.assertRaisesRegex(web.SearchError, 'timed out'):
                web.search_mcp('test', str(server), node=sys.executable, timeout=0.1)

    def test_mcp_errors_and_backend_dispatch(self):
        with self.assertRaises(web.SearchError):
            web.parse_mcp_summaries({'isError': True}, 1)
        with self.assertRaises(web.SearchError):
            web.parse_mcp_summaries({'content': [{'type': 'text', 'text': 'no results'}]}, 1)
        result = [{'title': 'Example', 'url': 'https://example.org', 'snippet': 'Fact'}]
        with patch.object(web, 'search_mcp', return_value=result) as search, \
             contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(web.main(['q', '--backend', 'mcp', '--mcp-server', 'server.js', '--search-only']), 0)
            search.assert_called_once_with('q', 'server.js', 3)

    def test_mcp_is_the_default_backend(self):
        results = [{'title': 'Example', 'url': 'https://example.org', 'snippet': 'Fact'}]
        expected_path = str(Path(__file__).resolve().parents[1] / 'build/web-search-mcp/dist/index.js')
        with patch.dict(os.environ, {'MCP_SERVER_PATH': ''}):
            with patch.object(web, 'search_mcp', return_value=results) as search:
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(web.main(['question', '--search-only']), 0)
                search.assert_called_once_with('question', expected_path, 3)

    def test_mcp_install_dir_sets_the_default_server_path(self):
        results = [{"title": "Example", "url": "https://example.org", "snippet": "Fact"}]
        with patch.dict(os.environ, {"MCP_SERVER_PATH": "", "MCP_INSTALL_DIR": "/tmp/custom-mcp"}):
            with patch.object(web, "search_mcp", return_value=results) as search:
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(web.main(["question", "--search-only"]), 0)
                search.assert_called_once_with("question", "/tmp/custom-mcp/dist/index.js", 3)

    def test_no_results_never_generates(self):
        with patch.object(web, "search_web", side_effect=web.SearchError("none")), \
             patch.object(web.subprocess, "run") as run, contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(web.main(["question", "--backend", "brave", "--model", "model"]), 1)
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
