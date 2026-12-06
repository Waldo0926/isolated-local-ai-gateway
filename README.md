# isolated-local-ai-gateway

[![CI](https://github.com/Waldo0926/isolated-local-ai-gateway/actions/workflows/ci.yml/badge.svg)](https://github.com/Waldo0926/isolated-local-ai-gateway/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![GPU](https://img.shields.io/badge/GPU-20GB_VRAM_Budget-76B900?logo=nvidia&logoColor=white)
![Security](https://img.shields.io/badge/Exposure-Loopback_Only-16a34a)
![License](https://img.shields.io/badge/License-MIT-0ea5e9)

**English** · [简体中文](README.zh-CN.md)

A production-oriented reference architecture and toolkit for running an **isolated local LLM gateway, on-demand GPU RAG embedding/reranker service, and private ML workbench on a shared single-GPU Linux workstation (20 GB VRAM)**, with zero LAN/internet exposure, dynamic VRAM reclamation for co-located 3D rendering workloads, least-privilege reverse SSH tunneling, and automated SQLite-to-Markdown knowledge base sharding.

> **Sanitization notice:** All hostnames, IP addresses (`198.51.100.10`), ports, and sample records in this repository are synthetic placeholders. No private infrastructure credentials, internal topology, or production user data are committed.

---

## Why this project exists

When sharing a single workstation GPU (e.g., an RTX 4000 Ada 20 GB) between heavy offline creative pipelines (4K Cycles 3D rendering, diffusion video restoration) and private AI/RAG services, naive deployments fail in three ways:

1. **Tenant & data leakage**: Sharing one Ollama daemon or Open WebUI instance mixes private knowledge bases, chat logs, and models across workspaces.
2. **CUDA OOM contention**: Loading an 18.5 GB MoE model leaves no headroom for a 5 to 9 GB 4K 3D render job.
3. **Over-privileged tunnels**: Opening public ports or enabling global `AllowTcpForwarding yes` on a hardened cloud VPS breaks defense-in-depth.

This repository packages the exact engineering solution used to solve all three cleanly.

---

## Key Capabilities

- **Physical & Logical Isolation**: Dedicated user-level `systemd` Ollama daemon (`127.0.0.1:11435`, separate `OLLAMA_MODELS` directory), on-demand GPU RAG microservice (`services/rag_gpu_server.py` on `127.0.0.1:11436`), isolated Open WebUI container (`127.0.0.1:3012`), and optional PyTorch / LoRA JupyterLab workbench (`deploy/docker-compose.ml.yml` on `127.0.0.1:8888`). Every service binds strictly to loopback (`127.0.0.1`).
- **Deterministic VRAM Budgeting & Measured Model Tiers**: Enforces `OLLAMA_KEEP_ALIVE=5m` and `OLLAMA_MAX_LOADED_MODELS=1` so idle VRAM drops to **0 GB**. Based on measured RTX 4000 Ada benchmarks ([docs/benchmarks/rtx-4000-ada-20gb.md](docs/benchmarks/rtx-4000-ada-20gb.md)), the recommended split is **`MiniCPM5-15B-A2.5B`** (9.2 GB VRAM, 141.4 tok/s) for daytime operation alongside 4K renders (~10 GB headroom), **`gemma4:26b`** (~16.9 GiB VRAM, 69.7 tok/s) for nighttime or solo-GPU highest RAG quality, alongside the **`qwen3:14b`** (9.3 GB) and **`qwen2.5:7b`** (4.7 GB) baselines.
- **On-Demand GPU Embedding & Reranking (`services/rag_gpu_server.py`)**: FastAPI service on `127.0.0.1:11436` exposing `/v1/embeddings` (`BAAI/bge-m3`), `/v1/rerank` (`BAAI/bge-reranker-v2-m3`), `/health`, and `/unload`. Loads models lazily onto CUDA fp16 and automatically frees GPU VRAM after `RAG_IDLE_UNLOAD_SECONDS` (default 300 s).
- **Least-Privilege Reverse SSH Tunnel**: Uses a dedicated `/usr/sbin/nologin` account on the remote VPS combined with `sshd_config.d` `Match User` + `authorized_keys` `restrict,port-forwarding,permitlisten` rules to expose only whitelisted loopback ports (`:11435` LLM API, `:18888` private search) without weakening global SSH hardening.
- **Automated Knowledge Base Sharding**: `scripts/export_sqlite_kb_to_markdown.py` converts normalized SQLite Q&A, FAQ, articles, and chunked guides into size-capped (~1.8 MB) Markdown bundles optimized for Open WebUI RAG ingestion.
- **Latency & Contention Benchmarking**: `scripts/benchmark_latency.py` measures latency and throughput (including optional `--reasoning-effort`) against any OpenAI-compatible endpoint and emits a Markdown report to catch GPU contention regressions before promoting a route to production.

---

## Architecture Overview

```mermaid
flowchart LR
    subgraph VPS["Public Cloud VPS (Hardened SSH)"]
        BOT["Bot / App Client"]
        TUN_USER["nologin tunnel user<br/>127.0.0.1:11435 & :18888"]
        BOT --> TUN_USER
    end

    subgraph WORKSTATION["Single-GPU Workstation (20 GB VRAM)"]
        direction TB
        subgraph TENANT_B["Isolated Personal Stack (127.0.0.1 only)"]
            OLLAMA["ollama-isolated<br/>127.0.0.1:11435<br/>KEEP_ALIVE=5m"]
            RAG["rag_gpu_server.py<br/>127.0.0.1:11436<br/>bge-m3 + reranker"]
            WEBUI["Private Open WebUI<br/>127.0.0.1:3012"]
            MLLAB["PyTorch / LoRA Lab<br/>127.0.0.1:8888"]
            KB["Sharded Markdown KB<br/>(SQLite Exporter)"]
            WEBUI --> OLLAMA
            WEBUI -.-> RAG
            KB -.-> WEBUI
        end
        subgraph OTHER["Co-located GPU Workloads"]
            RENDER["4K 3D Rendering<br/>(5 to 9 GB VRAM headroom)"]
        end
    end

    OLLAMA -- "Reverse SSH Tunnel<br/>(restrict + permitlisten)" --> TUN_USER
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/benchmarks/rtx-4000-ada-20gb.md](docs/benchmarks/rtx-4000-ada-20gb.md), and [docs/PROJECT_SCOPE.md](docs/PROJECT_SCOPE.md) for the full design, VRAM budget analysis, and measured contention trade-offs.

---

## Quick Start

```bash
# 1. Run unit tests (synthetic SQLite KB + exporter and benchmark payload validation)
python3 -m unittest discover -s tests -v

# 2. Export a SQLite knowledge base into RAG-ready sharded Markdown
python3 scripts/export_sqlite_kb_to_markdown.py \
  --db ./sample_kb.sqlite \
  --out ./out/kb

# 3. Benchmark an OpenAI-compatible local gateway endpoint
python3 scripts/benchmark_latency.py \
  --base-url http://127.0.0.1:11435/v1 \
  --model MiniCPM5-15B-A2.5B \
  --reasoning-effort none \
  --runs 3

# 4. Run the on-demand GPU embedding & reranker microservice (loopback only)
uvicorn services.rag_gpu_server:app --host 127.0.0.1 --port 11436
```

Deployment templates live under `deploy/`:
- `deploy/systemd/ollama-isolated.service.template`
- `deploy/systemd/reverse-tunnel.service.template`
- `deploy/sshd/99-restricted-tunnel.conf.template`
- `deploy/docker-compose.webui.yml`
- `deploy/docker-compose.ml.yml` (PyTorch / LoRA / JupyterLab workbench on `127.0.0.1:8888`, configured via `JUPYTER_TOKEN` in `.env`)

---

## Documentation

| Document | English | 中文 |
|---|---|---|
| Overview | [README.md](README.md) | [README.zh-CN.md](README.zh-CN.md) |
| Project Scope & Requirements | [docs/PROJECT_SCOPE.md](docs/PROJECT_SCOPE.md) | [docs/PROJECT_SCOPE.zh-CN.md](docs/PROJECT_SCOPE.zh-CN.md) |
| Architecture & VRAM Budget | [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | [docs/ARCHITECTURE.zh-CN.md](docs/ARCHITECTURE.zh-CN.md) |
| RTX 4000 Ada 20 GB Benchmarks | [docs/benchmarks/rtx-4000-ada-20gb.md](docs/benchmarks/rtx-4000-ada-20gb.md) | N/A |
| Roadmap & Progress | [TODO.md](TODO.md) | [TODO.zh-CN.md](TODO.zh-CN.md) |
| Security & Threat Model | [SECURITY.md](SECURITY.md) | N/A |
| AI Agent Guidelines | [AGENTS.md](AGENTS.md) | N/A |

## License

MIT. See [LICENSE](LICENSE).
