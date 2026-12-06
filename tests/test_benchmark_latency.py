import unittest

from scripts.benchmark_latency import build_payload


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


if __name__ == "__main__":
    unittest.main()
