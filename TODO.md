# TODO

## Completed
- [x] Define five-boundary tenant isolation architecture (user systemd + separate model store + loopback-only ports)
- [x] Establish 20 GB VRAM budget rule (`qwen3:14b` primary + `qwen2.5:7b` fast fallback, `KEEP_ALIVE=5m`)
- [x] Create least-privilege reverse SSH tunnel templates (`nologin` + `Match User` + `authorized_keys restrict`)
- [x] Implement sharded SQLite-to-Markdown RAG exporter (`scripts/export_sqlite_kb_to_markdown.py`) with unit tests
- [x] Implement OpenAI-compatible latency benchmark CLI (`scripts/benchmark_latency.py`)
- [x] Run uncontended GPU latency benchmark (`qwen3:14b` vs `qwen2.5:7b`) and publish report in [docs/benchmarks/rtx-4000-ada-20gb.md](docs/benchmarks/rtx-4000-ada-20gb.md)
- [x] Add GPU utilization gate (`nvidia-smi` check) to auto-route real-time traffic away during heavy 3D/video jobs (`scripts/gpu_utilization_gate.py`, `services/rag_gpu_server.py`)
- [x] Add PyTorch / LoRA fine-tuning reproducible container template (`deploy/docker-compose.ml.yml`)
- [x] Add optional `0600` discovery file with PID liveness check and optional Bearer auth to `services/rag_gpu_server.py`
- [x] Add IDE integration guide (VS Code / Cursor / Codex OpenAI-compatible base URL via SSH tunnel) ([docs/IDE_INTEGRATION.md](docs/IDE_INTEGRATION.md))

## Next
- [ ] Pin Python dependencies in `deploy/docker-compose.ml.yml` into a locked requirements file / pre-built image layer so container restarts do not run unpinned `pip install`
