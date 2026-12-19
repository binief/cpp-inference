import json
import sys
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.request import Request, urlopen


REPO_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_DIR = REPO_ROOT / "experiments" / "qwen3_cpu"
sys.path.insert(0, str(RUNTIME_DIR))

import web_search_proxy as proxy  # noqa: E402


class Qwen3WebSearchProxyTest(unittest.TestCase):
    def make_request(self):
        request, wants_stream, _ = proxy.prepare_chat_request({
            "model": "qwen3",
            "messages": [{"role": "user", "content": "What is a transformer model?"}],
            "max_tokens": 64,
        })
        self.assertFalse(wants_stream)
        return request

    def test_no_search_happens_when_model_does_not_call_tool(self):
        searches = []
        responses = [{
            "choices": [{"message": {"role": "assistant", "content": "A stable answer."}}],
        }]

        result = proxy.run_tool_loop(
            self.make_request(),
            call_completion=lambda _body: responses.pop(0),
            search=lambda query, count: searches.append((query, count)),
            count_tokens=lambda _body: 100,
            context_size=65536,
            max_tool_rounds=1,
        )

        self.assertEqual(searches, [])
        self.assertEqual(result["choices"][0]["message"]["content"], "A stable answer.")

    def test_model_tool_call_triggers_search_and_receives_results(self):
        search_calls = []
        sent_bodies = []
        responses = [
            {
                "choices": [{
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [{
                            "id": "call_web_1",
                            "type": "function",
                            "function": {
                                "name": "web_search",
                                "arguments": "{\"query\":\"today's headlines\",\"count\":2}",
                            },
                        }],
                    },
                }],
            },
            {
                "choices": [{
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "Current headlines are [1]."},
                }],
            },
        ]

        def call_completion(body):
            sent_bodies.append(body)
            return responses.pop(0)

        def search(query, count):
            search_calls.append((query, count))
            return [{
                "title": "Today's report",
                "url": "https://example.test/news",
                "snippet": "A current report excerpt.",
            }]

        result = proxy.run_tool_loop(
            self.make_request(), call_completion, search,
            count_tokens=lambda _body: 100,
            context_size=65536,
            max_tool_rounds=1,
        )

        self.assertEqual(search_calls, [("today's headlines", 2)])
        self.assertEqual(result["choices"][0]["message"]["content"], "Current headlines are [1].")
        final_messages = sent_bodies[1]["messages"]
        self.assertEqual(final_messages[-2]["content"], "")
        self.assertEqual(final_messages[-1]["role"], "tool")
        self.assertEqual(final_messages[-1]["tool_call_id"], "call_web_1")
        self.assertIn("https://example.test/news", final_messages[-1]["content"])
        self.assertEqual(sent_bodies[1]["tool_choice"], "none")

    def test_prepare_adds_search_policy_without_mutating_client_body(self):
        body = {
            "messages": [{"role": "user", "content": "What happened today?"}],
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        request, wants_stream, include_usage = proxy.prepare_chat_request(body)
        self.assertTrue(wants_stream)
        self.assertTrue(include_usage)
        self.assertIn("web_search", request["tools"][0]["function"]["name"])
        self.assertIn("time-sensitive", request["messages"][0]["content"])
        self.assertIn("exact titles and URLs", request["messages"][0]["content"])
        self.assertFalse(request["stream"])
        self.assertTrue(body["stream"])
        self.assertNotIn("tools", body)
        self.assertNotIn("web_search", body["messages"][0]["content"])

    def test_http_chat_completions_and_sse_use_internal_nonstreaming_calls(self):
        class FakeProxy:
            upstream_url = "http://127.0.0.1:8080"

            def __init__(self):
                self.requests = []

            def complete(self, body):
                self.requests.append(body)
                return {
                    "id": "chatcmpl-test",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "qwen3",
                    "choices": [{
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "A concise answer."},
                    }],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16},
                }

        fake_proxy = FakeProxy()
        server = ThreadingHTTPServer(
            ("127.0.0.1", 0), proxy.create_handler(fake_proxy, "qwen3")
        )
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base_url = f"http://127.0.0.1:{server.server_address[1]}"
        try:
            for stream in (False, True):
                payload = {
                    "model": "qwen3",
                    "messages": [{"role": "user", "content": "Explain a stable concept."}],
                    "stream": stream,
                    "stream_options": {"include_usage": True},
                }
                request = Request(
                    base_url + "/v1/chat/completions",
                    data=json.dumps(payload).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlopen(request, timeout=5) as response:
                    result = response.read().decode()
                    content_type = response.headers.get("Content-Type", "")
                if stream:
                    self.assertIn("text/event-stream", content_type)
                    self.assertIn("A concise answer.", result)
                    self.assertIn('"usage":{"prompt_tokens":12', result)
                    self.assertIn("data: [DONE]", result)
                else:
                    self.assertIn("application/json", content_type)
                    self.assertEqual(json.loads(result)["choices"][0]["message"]["content"],
                                     "A concise answer.")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

        self.assertEqual(len(fake_proxy.requests), 2)
        self.assertEqual(fake_proxy.requests[0]["tool_choice"], "auto")
        self.assertFalse(fake_proxy.requests[1]["stream"])
        self.assertNotIn("stream_options", fake_proxy.requests[1])

    def test_invalid_tool_arguments_fail_closed(self):
        request = self.make_request()
        response = {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "tool_calls": [{
                        "id": "bad-call",
                        "type": "function",
                        "function": {"name": "web_search", "arguments": "not-json"},
                    }],
                },
            }],
        }
        with self.assertRaises(proxy.ProxyError):
            proxy.run_tool_loop(
                request,
                call_completion=lambda _body: response,
                search=lambda _query, _count: self.fail("invalid arguments must not search"),
                count_tokens=lambda _body: 100,
                context_size=65536,
                max_tool_rounds=1,
            )


if __name__ == "__main__":
    unittest.main()
