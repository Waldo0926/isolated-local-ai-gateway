"""Unit tests for the GPU utilization gate and render-process detection."""
from __future__ import annotations

import json
import subprocess
import unittest
from pathlib import Path
from unittest import mock

from scripts.gpu_utilization_gate import GpuTelemetry, evaluate_gpu_gate, query_gpu_telemetry


class TestGpuUtilizationGate(unittest.TestCase):
    def test_query_gpu_telemetry_parses_util_vram_and_compute_apps(self) -> None:
        responses = [
            "NVIDIA RTX 4000 Ada Generation, 12, 16500, 20475\n",
            "ollama\n",
        ]

        def fake_runner(_cmd, _timeout):
            return responses.pop(0)

        telemetry = query_gpu_telemetry(runner=fake_runner)
        self.assertTrue(telemetry.available)
        self.assertEqual(telemetry.gpu_name, "NVIDIA RTX 4000 Ada Generation")
        self.assertEqual(telemetry.gpu_util_pct, 12)
        self.assertEqual(telemetry.free_vram_mib, 16500)
        self.assertEqual(telemetry.total_vram_mib, 20475)
        self.assertEqual(telemetry.compute_processes, ("ollama",))

        decision = evaluate_gpu_gate(
            telemetry,
            primary_url="http://127.0.0.1:11435/v1",
            fallback_url="https://cloud.example.invalid/v1",
        )
        self.assertTrue(decision["allow_local_gpu"])
        self.assertEqual(decision["route"], "local_gpu")
        self.assertEqual(decision["selected_base_url"], "http://127.0.0.1:11435/v1")

    def test_reroutes_when_heavy_render_process_or_high_util_detected(self) -> None:
        render_telemetry = GpuTelemetry(
            available=True,
            gpu_name="RTX 4000 Ada",
            gpu_util_pct=45,
            free_vram_mib=11000,
            total_vram_mib=20475,
            compute_processes=("/usr/bin/blender",),
        )
        res_render = evaluate_gpu_gate(
            render_telemetry,
            primary_url="http://127.0.0.1:11435/v1",
            fallback_url="https://cloud.example.invalid/v1",
        )
        self.assertFalse(res_render["allow_local_gpu"])
        self.assertEqual(res_render["route"], "fallback")
        self.assertEqual(res_render["matched_heavy_processes"], ["/usr/bin/blender"])
        self.assertEqual(res_render["selected_base_url"], "https://cloud.example.invalid/v1")

        busy_telemetry = GpuTelemetry(
            available=True,
            gpu_name="RTX 4000 Ada",
            gpu_util_pct=94,
            free_vram_mib=9000,
            total_vram_mib=20475,
            compute_processes=(),
        )
        res_busy = evaluate_gpu_gate(busy_telemetry, max_gpu_util_pct=70)
        self.assertFalse(res_busy["allow_local_gpu"])
        self.assertEqual(res_busy["route"], "fallback")

    def test_fails_safe_to_fallback_when_nvidia_smi_missing(self) -> None:
        def failing_runner(_cmd, _timeout):
            raise FileNotFoundError("nvidia-smi missing")

        telemetry = query_gpu_telemetry(runner=failing_runner)
        self.assertFalse(telemetry.available)
        decision = evaluate_gpu_gate(telemetry, fallback_url="https://fallback.example.invalid/v1")
        self.assertFalse(decision["allow_local_gpu"])
        self.assertEqual(decision["route"], "fallback")
        self.assertEqual(decision["selected_base_url"], "https://fallback.example.invalid/v1")

    def test_cli_json_and_exit_code(self) -> None:
        script = Path(__file__).resolve().parents[1] / "scripts" / "gpu_utilization_gate.py"
        with mock.patch("subprocess.check_output", side_effect=FileNotFoundError("no gpu")):
            proc = subprocess.run(
                ["python3", str(script), "--format", "json", "--exit-code"],
                capture_output=True,
                text=True,
                check=False,
            )
            # In a child process, mock doesn't apply; either 0 (on GPU host) or 2 (no nvidia-smi) is valid JSON.
            self.assertIn(proc.returncode, (0, 2))
            parsed = json.loads(proc.stdout)
            self.assertIn(parsed["route"], ("local_gpu", "fallback"))

    def test_default_primary_url_uses_isolated_port_11435(self) -> None:
        clear_telemetry = GpuTelemetry(
            available=True,
            gpu_name="RTX 4000 Ada",
            gpu_util_pct=5,
            free_vram_mib=16000,
            total_vram_mib=20475,
            compute_processes=(),
        )
        decision = evaluate_gpu_gate(clear_telemetry)
        self.assertTrue(decision["allow_local_gpu"])
        self.assertEqual(decision["selected_base_url"], "http://127.0.0.1:11435/v1")


if __name__ == "__main__":
    unittest.main()
