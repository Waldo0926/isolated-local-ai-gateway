import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from unittest import mock

from scripts.benchmark_latency import build_payload, main, run_once


class _FakeResponse:
    def __init__(self, payload: dict) -> None:
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *_args) -> None:
        return None


class TestBenchmarkLatency(unittest.TestCase):
    def test_build_payload_omits_reasoning_effort_by_default(self) -> None:
        payload = build_payload(model="qwen3:14b", prompt="hello", max_tokens=64)
        self.assertEqual(payload["model"], "qwen3:14b")
        self.assertEqual(payload["max_tokens"], 64)
        self.assertNotIn("reasoning_effort", payload)

    def test_build_payload_includes_reasoning_effort_when_provided(self) -> None:
        payload = build_payload(
            model="MiniCPM5-15B-A2.5B",
            prompt="hello",
            max_tokens=120,
            reasoning_effort="none",
        )
        self.assertEqual(payload["reasoning_effort"], "none")

    def test_run_once_reads_usage_and_normalizes_url(self) -> None:
        resp_data = {
            "choices": [{"message": {"content": "  Loopback limits exposure.  "}}],
            "usage": {"completion_tokens": 12},
        }
        captured = {}

        def fake_urlopen(req, timeout):
            captured["url"] = req.full_url
            captured["timeout"] = timeout
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return _FakeResponse(resp_data)

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            elapsed, tokens, text = run_once(
                base_url="http://127.0.0.1:11435/v1/",
                model="MiniCPM5-15B-A2.5B",
                prompt="test",
                max_tokens=32,
                timeout=15.0,
                reasoning_effort="none",
            )

        self.assertGreaterEqual(elapsed, 0.0)
        self.assertEqual(tokens, 12)
        self.assertEqual(text, "Loopback limits exposure.")
        self.assertEqual(captured["url"], "http://127.0.0.1:11435/v1/chat/completions")
        self.assertEqual(captured["body"]["reasoning_effort"], "none")

    def test_run_once_estimates_tokens_when_usage_missing(self) -> None:
        resp_data = {"choices": [{"message": {"content": "abcdefghij"}}]}
        with mock.patch("urllib.request.urlopen", return_value=_FakeResponse(resp_data)):
            _dt, tokens, text = run_once(
                base_url="http://127.0.0.1:11435/v1",
                model="qwen3:14b",
                prompt="test",
                max_tokens=32,
                timeout=10.0,
            )
        self.assertEqual(text, "abcdefghij")
        self.assertEqual(tokens, 5)

    def test_main_prints_markdown_table_and_median_summary(self) -> None:
        buf = io.StringIO()
        side_effects = [(1.0, 100, "a"), (2.0, 100, "b"), (0.5, 100, "c")]
        with (
            mock.patch.object(sys, "argv", ["benchmark_latency.py", "--model", "m1", "--runs", "3"]),
            mock.patch("scripts.benchmark_latency.run_once", side_effect=side_effects),
            redirect_stdout(buf),
        ):
            main()

        out = buf.getvalue()
        self.assertIn("| Run | Latency (s) | Est. Tokens | Throughput (tok/s) |", out)
        self.assertIn("Summary (m1): median latency = 1.00s, median throughput = 100.0 tok/s", out)


if __name__ == "__main__":
    unittest.main()
