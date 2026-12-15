#!/usr/bin/env python3
"""GPU utilization and render-job gate for routing real-time LLM traffic safely on a shared workstation."""
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
from dataclasses import asdict, dataclass
from typing import Any, Callable, Sequence

DEFAULT_HEAVY_PROCESSES = ("blender", "ffmpeg", "comfyui", "flashvsr", "seedvr", "resolve")


@dataclass(frozen=True)
class GpuTelemetry:
    available: bool
    gpu_name: str | None
    gpu_util_pct: int | None
    free_vram_mib: int | None
    total_vram_mib: int | None
    compute_processes: tuple[str, ...]
    error: str | None = None


def _default_runner(cmd: Sequence[str], timeout: float) -> str:
    return subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=timeout, text=True)


def query_gpu_telemetry(
    *,
    runner: Callable[[Sequence[str], float], str] | None = None,
    timeout: float = 2.0,
) -> GpuTelemetry:
    """Query GPU utilization, VRAM headroom, and active compute processes via nvidia-smi."""
    run_cmd = runner or _default_runner
    try:
        gpu_out = run_cmd(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            timeout,
        ).strip()
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        return GpuTelemetry(
            available=False,
            gpu_name=None,
            gpu_util_pct=None,
            free_vram_mib=None,
            total_vram_mib=None,
            compute_processes=(),
            error=f"nvidia-smi unavailable: {type(exc).__name__}",
        )

    if not gpu_out:
        return GpuTelemetry(
            available=False,
            gpu_name=None,
            gpu_util_pct=None,
            free_vram_mib=None,
            total_vram_mib=None,
            compute_processes=(),
            error="empty nvidia-smi GPU output",
        )

    parts = [p.strip() for p in gpu_out.splitlines()[0].split(",")]
    if len(parts) < 4:
        return GpuTelemetry(
            available=False,
            gpu_name=None,
            gpu_util_pct=None,
            free_vram_mib=None,
            total_vram_mib=None,
            compute_processes=(),
            error=f"unexpected nvidia-smi output: {gpu_out!r}",
        )

    try:
        gpu_name = parts[0]
        gpu_util_pct = int(float(parts[1]))
        free_vram_mib = int(float(parts[2]))
        total_vram_mib = int(float(parts[3]))
    except ValueError as exc:
        return GpuTelemetry(
            available=False,
            gpu_name=parts[0],
            gpu_util_pct=None,
            free_vram_mib=None,
            total_vram_mib=None,
            compute_processes=(),
            error=f"failed to parse nvidia-smi counters: {exc}",
        )

    processes: list[str] = []
    try:
        proc_out = run_cmd(
            [
                "nvidia-smi",
                "--query-compute-apps=process_name",
                "--format=csv,noheader",
            ],
            timeout,
        ).strip()
        for line in proc_out.splitlines():
            clean = line.strip()
            if clean and clean.lower() not in {"[not supported]", "no running processes found"}:
                processes.append(clean)
    except (OSError, subprocess.SubprocessError):
        pass

    return GpuTelemetry(
        available=True,
        gpu_name=gpu_name,
        gpu_util_pct=gpu_util_pct,
        free_vram_mib=free_vram_mib,
        total_vram_mib=total_vram_mib,
        compute_processes=tuple(processes),
    )


def evaluate_gpu_gate(
    telemetry: GpuTelemetry,
    *,
    max_gpu_util_pct: int = 70,
    min_free_vram_mib: int = 4096,
    heavy_processes: Sequence[str] = DEFAULT_HEAVY_PROCESSES,
    primary_url: str = "http://127.0.0.1:11434/v1",
    fallback_url: str = "",
) -> dict[str, Any]:
    """Decide whether real-time traffic should stay on local GPU or yield to fallback."""
    reasons: list[str] = []
    matched_heavy: list[str] = []

    if not telemetry.available:
        reasons.append(telemetry.error or "gpu_unavailable")
    else:
        if telemetry.gpu_util_pct is not None and telemetry.gpu_util_pct > max_gpu_util_pct:
            reasons.append(f"gpu_util {telemetry.gpu_util_pct}% > max {max_gpu_util_pct}%")
        if telemetry.free_vram_mib is not None and telemetry.free_vram_mib < min_free_vram_mib:
            reasons.append(f"free_vram {telemetry.free_vram_mib} MiB < min {min_free_vram_mib} MiB")

        patterns = [p.strip().lower() for p in heavy_processes if p.strip()]
        for proc in telemetry.compute_processes:
            lowered = proc.lower()
            if any(pat in lowered for pat in patterns):
                matched_heavy.append(proc)
        if matched_heavy:
            reasons.append(f"heavy_gpu_job active: {', '.join(matched_heavy)}")

    allow_local = telemetry.available and not reasons
    route = "local_gpu" if allow_local else "fallback"
    selected_url = primary_url if allow_local else fallback_url

    return {
        "allow_local_gpu": allow_local,
        "route": route,
        "selected_base_url": selected_url,
        "reasons": reasons,
        "matched_heavy_processes": matched_heavy,
        "thresholds": {
            "max_gpu_util_pct": max_gpu_util_pct,
            "min_free_vram_mib": min_free_vram_mib,
        },
        "telemetry": asdict(telemetry),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check nvidia-smi load and heavy 3D/video processes to gate local GPU routing."
    )
    parser.add_argument("--max-gpu-util", type=int, default=70, help="Max allowed GPU utilization %% (default: 70)")
    parser.add_argument("--min-free-vram", type=int, default=4096, help="Min free VRAM MiB (default: 4096)")
    parser.add_argument(
        "--heavy-processes",
        default=",".join(DEFAULT_HEAVY_PROCESSES),
        help="Comma-separated process substrings that trigger fallback routing",
    )
    parser.add_argument("--primary-url", default="http://127.0.0.1:11434/v1")
    parser.add_argument("--fallback-url", default="")
    parser.add_argument("--timeout", type=float, default=2.0)
    parser.add_argument("--format", choices=("json", "shell"), default="json")
    parser.add_argument(
        "--exit-code",
        action="store_true",
        help="Exit 0 when local GPU is clear, or 2 when busy/unavailable (fallback)",
    )
    args = parser.parse_args()

    telemetry = query_gpu_telemetry(timeout=args.timeout)
    heavy = tuple(p.strip() for p in args.heavy_processes.split(",") if p.strip())
    decision = evaluate_gpu_gate(
        telemetry,
        max_gpu_util_pct=args.max_gpu_util,
        min_free_vram_mib=args.min_free_vram,
        heavy_processes=heavy,
        primary_url=args.primary_url,
        fallback_url=args.fallback_url,
    )

    if args.format == "shell":
        print(f"GPU_ROUTE={shlex.quote(decision['route'])}")
        print(f"ALLOW_LOCAL_GPU={'1' if decision['allow_local_gpu'] else '0'}")
        print(f"OPENAI_BASE_URL={shlex.quote(decision['selected_base_url'])}")
    else:
        print(json.dumps(decision, ensure_ascii=False, indent=2))

    if args.exit_code and not decision["allow_local_gpu"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
