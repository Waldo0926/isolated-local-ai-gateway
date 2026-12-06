#!/usr/bin/env python3
"""Benchmark latency and token throughput of an OpenAI-compatible local gateway endpoint."""
from __future__ import annotations

import argparse
import json
import statistics
import time
from typing import Any
import urllib.request


def build_payload(
    model: str,
    prompt: str,
    max_tokens: int,
    reasoning_effort: str | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    return payload


def run_once(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    timeout: float,
    reasoning_effort: str | None = None,
) -> tuple[float, int, str]:
    payload = json.dumps(
        build_payload(
            model=model,
            prompt=prompt,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
        )
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    elapsed = time.perf_counter() - t0
    text = data["choices"][0]["message"]["content"].strip()
    tokens = int(data.get("usage", {}).get("completion_tokens", max(1, len(text) // 2)))
    return elapsed, tokens, text


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark an OpenAI-compatible local LLM gateway.")
    parser.add_argument("--base-url", default="http://127.0.0.1:11435/v1")
    parser.add_argument("--model", default="qwen3:14b")
    parser.add_argument("--prompt", default="In one sentence, explain why loopback-only binding improves security.")
    parser.add_argument("--max-tokens", type=int, default=80)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument(
        "--reasoning-effort",
        default=None,
        help="Optional reasoning_effort value to include in the chat completion JSON payload (e.g. none, low, medium, high).",
    )
    args = parser.parse_args()

    latencies: list[float] = []
    tps_list: list[float] = []
    print("| Run | Latency (s) | Est. Tokens | Throughput (tok/s) |")
    print("| --- | ---: | ---: | ---: |")
    for i in range(1, args.runs + 1):
        dt, toks, _ = run_once(
            args.base_url,
            args.model,
            args.prompt,
            args.max_tokens,
            args.timeout,
            reasoning_effort=args.reasoning_effort,
        )
        tps = toks / dt if dt > 0 else 0.0
        latencies.append(dt)
        tps_list.append(tps)
        print(f"| {i} | {dt:.2f} | {toks} | {tps:.1f} |")

    print()
    print(
        f"Summary ({args.model}): median latency = {statistics.median(latencies):.2f}s, "
        f"median throughput = {statistics.median(tps_list):.1f} tok/s"
    )


if __name__ == "__main__":
    main()
