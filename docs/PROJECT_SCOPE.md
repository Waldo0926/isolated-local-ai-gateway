# Project Scope & Requirements

## 1. Objectives

1. Operate a private OpenAI-compatible LLM gateway and RAG workbench on a shared single-GPU Linux workstation (20 GB VRAM) with **zero data or UI overlap** with other local services.
2. Guarantee predictable GPU coexistence with 4K 3D rendering workloads via explicit VRAM headroom budgets and automatic idle unloading.
3. Expose local inference and private search capabilities to a hardened public cloud VPS using **least-privilege, zero-shell reverse SSH tunneling** with no open inbound firewall ports on the workstation.
4. Provide reproducible tooling for SQLite-to-Markdown RAG knowledge base export and latency regression benchmarking.

## 2. In Scope

- User-level `systemd` unit templates for isolated Ollama (`127.0.0.1:11435`) and resilient reverse SSH tunnel.
- Hardened OpenSSH `Match User` + `authorized_keys` restriction templates (`permitlisten` loopback only).
- Isolated Open WebUI Docker Compose stack bound exclusively to `127.0.0.1`.
- Generic, schema-documented SQLite knowledge base sharded Markdown exporter (`scripts/export_sqlite_kb_to_markdown.py`).
- OpenAI-compatible latency/throughput benchmark CLI (`scripts/benchmark_latency.py`).
- Automated CI tests (`tests/`) verifying exporter correctness and secret-hygiene guardrails.

## 3. Out of Scope

- Public internet exposure of Ollama or Open WebUI without an authenticated tunnel/VPN.
- Multi-node GPU clustering or Kubernetes scheduling.
- Hardcoding any production IPs, credentials, domain names, or proprietary datasets.

## 4. Acceptance Criteria

- [x] Isolated Ollama instance runs under a non-root user service with separate model storage and `OLLAMA_KEEP_ALIVE=5m`.
- [x] Primary model fits within a 10 GB VRAM ceiling (`qwen3:14b` ≈ 9.3 GB), leaving ~10 GB free on a 20 GB card.
- [x] Reverse tunnel account has `/usr/sbin/nologin` shell and cannot forward arbitrary ports.
- [x] Knowledge base exporter produces deterministic, size-bounded Markdown shards validated by unit tests.
- [ ] Full-speed (uncontended GPU) latency benchmark report published under `docs/benchmarks/`.
