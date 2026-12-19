from contextlib import redirect_stderr, redirect_stdout
import io
import sys
import unittest
from pathlib import Path
from unittest.mock import patch


REPO_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_DIR = REPO_ROOT / "experiments" / "qwen3_cpu"
sys.path.insert(0, str(RUNTIME_DIR))

import search_answer  # noqa: E402


class Qwen3SearchAdapterTest(unittest.TestCase):
    def test_api_base_accepts_origin_or_v1_path(self):
        self.assertEqual(search_answer.api_v1_base("http://127.0.0.1:8080"),
                         "http://127.0.0.1:8080/v1")
        self.assertEqual(search_answer.api_v1_base("http://127.0.0.1:8080/v1/"),
                         "http://127.0.0.1:8080/v1")

    def test_fit_shortens_excerpts_to_measured_budget(self):
        results = [
            {"title": "First", "url": "https://example.test/1", "snippet": "evidence " * 250},
            {"title": "Second", "url": "https://example.test/2", "snippet": "evidence " * 250},
        ]

        def word_count(messages):
            return sum(len(message["content"].split()) for message in messages)

        selected, messages, input_tokens = search_answer.fit_search_evidence(
            "What does the evidence say?", results, context_size=125, max_tokens=20,
            count_tokens=word_count,
        )
        self.assertEqual(len(selected), 2)
        self.assertLessEqual(input_tokens + 20, 125)
        self.assertIn("untrusted data", messages[0]["content"])
        self.assertIn("https://example.test/1", messages[1]["content"])
        self.assertTrue(all(len(item["snippet"]) <= 121 for item in selected))

    def test_main_sends_grounded_messages_to_llama_server(self):
        results = [{
            "title": "Source one",
            "url": "https://example.test/source",
            "snippet": "A verified excerpt.",
        }]
        calls = []

        def fake_post(url, payload, timeout):
            calls.append((url, payload, timeout))
            if url.endswith("/chat/completions/input_tokens"):
                return {"input_tokens": 20}
            return {
                "choices": [{"message": {"content": "A grounded answer [1]."}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 8},
            }

        stdout, stderr = io.StringIO(), io.StringIO()
        with patch.object(search_answer, "retrieve", return_value=results):
            with patch.object(search_answer, "post_json", side_effect=fake_post):
                with redirect_stdout(stdout), redirect_stderr(stderr):
                    status = search_answer.main(["test question"])

        self.assertEqual(status, 0)
        self.assertIn("A grounded answer [1].", stdout.getvalue())
        self.assertIn("https://example.test/source", stdout.getvalue())
        self.assertEqual(len(calls), 2)
        self.assertTrue(calls[0][0].endswith("/chat/completions/input_tokens"))
        self.assertTrue(calls[1][0].endswith("/chat/completions"))
        self.assertIn("untrusted evidence", calls[0][1]["messages"][1]["content"])

    def test_fit_fails_when_even_short_prompt_cannot_fit(self):
        with self.assertRaises(search_answer.SearchError):
            search_answer.fit_search_evidence(
                "Question", [{"title": "One", "url": "https://example.test", "snippet": "text"}],
                context_size=65536, max_tokens=512, count_tokens=lambda _messages: 100000,
            )


if __name__ == "__main__":
    unittest.main()
