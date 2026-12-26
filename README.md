# isolated-local-ai-gateway

[![CI](https://github.com/Waldo0926/isolated-local-ai-gateway/actions/workflows/ci.yml/badge.svg)](https://github.com/Waldo0926/isolated-local-ai-gateway/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![GPU](https://img.shields.io/badge/GPU-20GB_VRAM_Budget-76B900?logo=nvidia&logoColor=white)
![Security](https://img.shields.io/badge/Exposure-Loopback_Only-16a34a)
![License](https://img.shields.io/badge/License-MIT-0ea5e9)

**English** · [简体中文](README.zh-CN.md)

Sanitized configs, services, scripts, and RTX 4000 Ada (20 GB VRAM) benchmarks from running a separate personal LLM and RAG stack on a shared Linux workstation that also runs 4K 3D rendering and video jobs.

> **Sanitization notice:** Hostnames, IP addresses (`198.51.100.10`), ports, and sample records in this repository are synthetic placeholders. No private keys, internal hosts, or user data are included.

## Background and constraints

I needed to offload RAG evaluation, batch translation, and local model experiments from a small cloud VPS onto a 20 GB VRAM Linux workstation without touching the existing system Ollama/WebUI setup or breaking co-located 4K Blender Cycles and diffusion video jobs.

Three practical constraints shaped the setup:

1. **Separate workspace**: Putting personal models and SQLite knowledge bases into the host's existing Ollama/Open WebUI would mix models and chat histories.
2. **VRAM headroom**: A 4K Cycles render uses roughly 5 to 9 GB VRAM. Keeping an 18 GB model loaded all day causes CUDA OOM, while running a 4K diffusion batch slows a cold `qwen2.5:7b` request to 34.2 s (11.4 tok/s). Because a WeChat webhook times out at 5 s, the workstation is used for offline evaluation, night batch translation, and cloud API fallback rather than as the sole real-time route.
3. **Hardened VPS SSH**: The remote VPS disables global TCP forwarding (`AllowTcpForwarding no`), so the reverse SSH tunnel had to be scoped to one `/usr/sbin/nologin` user and two loopback ports.

## What is in this repo

- **Loopback-only service templates (`deploy/`)**: User-level `systemd` unit for a second Ollama instance (`127.0.0.1:11435`, separate `OLLAMA_MODELS`, `OLLAMA_KEEP_ALIVE=5m`, `OLLAMA_MAX_LOADED_MODELS=1`), reverse SSH tunnel unit, `sshd_config.d` `Match User` rule (`PermitListen` restricted to `:11435` and `:18888`), private Open WebUI Compose (`127.0.0.1:3012`), and a PyTorch/JupyterLab container template (`127.0.0.1:8888`).
- **VRAM-guarded RAG embedding & reranker service (`services/rag_gpu_server.py`)**: FastAPI service on `127.0.0.1:11436` serving `/v1/embeddings` (`BAAI/bge-m3`), `/v1/rerank` (`BAAI/bge-reranker-v2-m3`), `/health`, and `/unload`. Before touching CUDA it checks free VRAM via `nvidia-smi`; if free VRAM is below `RAG_MIN_FREE_VRAM_MIB` (default 2800 MiB) or CUDA throws OOM, reranking falls back to a resident ONNX INT8 CPU engine (or PyTorch CPU), and loaded GPU models unload after 300 s idle. Supports optional `RAG_AUTH_TOKEN` / `RAG_AUTO_TOKEN=1` Bearer authentication on mutating/inference routes and an atomic `0600` discovery JSON (`RAG_DISCOVERY_FILE`) with `PID` liveness checks (`read_discovery_file()`).
- **SQLite KB exporter (`scripts/export_sqlite_kb_to_markdown.py`)**: Exports curated Q&A, articles, FAQs, and chunked guides from SQLite into size-capped (~1.8 MB) Markdown files for Open WebUI RAG ingestion.
- **Latency benchmark CLI (`scripts/benchmark_latency.py`)**: Sends repeated requests to any OpenAI-compatible `/v1/chat/completions` endpoint (with optional `--reasoning-effort`) and prints a Markdown latency/throughput table.
- **GPU utilization gate (`scripts/gpu_utilization_gate.py`)**: Queries `nvidia-smi` for GPU utilization, free VRAM headroom, and active render/video processes (`blender`, `ffmpeg`, `comfyui`, `flashvsr`, `seedvr`), switching `route` to `"fallback"` when contended (and wired into `services/rag_gpu_server.py` via `RAG_MAX_GPU_UTIL_PCT`).
- **IDE integration guide ([docs/IDE_INTEGRATION.md](docs/IDE_INTEGRATION.md))**: Step-by-step SSH port forwarding and OpenAI-compatible configuration for VS Code Continue, Cursor, and Codex CLI.
- **Measured benchmarks ([docs/benchmarks/rtx-4000-ada-20gb.md](docs/benchmarks/rtx-4000-ada-20gb.md))**: 11 local models benchmarked on an RTX 4000 Ada 20 GB (idle throughput, 200-question RAG evaluation with paired McNemar tests, 8-paragraph translation accuracy, and GPU contention latency).

## Measured highlights (RTX 4000 Ada 20 GB)

| Model | Memory Footprint | Warm Median | Throughput | 200-Q RAG Correct Link | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| `MiniCPM5-15B-A2.5B` (`Q4_K_M`) | 9.2 GB VRAM (100% GPU) | 0.36 s | 141.4 tok/s | 52% (93/180) | Daytime choice (~10 GB headroom) |
| `gemma4:26b` (MoE) | ~16.9 GiB VRAM (100% GPU) | 0.90 s | 69.7 tok/s | 53% (96/180) | Off-peak / solo GPU choice (75% OOD abstain) |
| `qwen3.5:9b` | 5.5 GB VRAM (100% GPU) | 1.07 s | 52.3 tok/s | 47% (85/180) | Lightweight fallback (~14 GB headroom) |
| `qwen2.5:7b` under 4K diffusion | Contended GPU | 34.2 s | 11.4 tok/s | N/A | Shows why contended GPU cannot serve 4 s webhooks |

Full tables and paired McNemar test numbers are in [docs/benchmarks/rtx-4000-ada-20gb.md](docs/benchmarks/rtx-4000-ada-20gb.md).

## Architecture

```mermaid
flowchart LR
    subgraph VPS["Cloud VPS (Hardened SSH)"]
        BOT["Bot / App Client"]
        TUN_USER["nologin tunnel user<br/>127.0.0.1:11435 & :18888"]
        BOT --> TUN_USER
    end

    subgraph WORKSTATION["Shared Linux Workstation (20 GB VRAM)"]
        direction TB
        subgraph STACK["Isolated Personal Stack (127.0.0.1 only)"]
            OLLAMA["ollama-isolated<br/>127.0.0.1:11435<br/>KEEP_ALIVE=5m"]
            RAG["rag_gpu_server.py<br/>127.0.0.1:11436<br/>VRAM guard + ONNX CPU fallback"]
            WEBUI["Private Open WebUI<br/>127.0.0.1:3012"]
            MLLAB["PyTorch / JupyterLab<br/>127.0.0.1:8888"]
            KB["Sharded Markdown KB<br/>(SQLite Exporter)"]
            WEBUI --> OLLAMA
            WEBUI -.-> RAG
            KB -.-> WEBUI
        end
        subgraph OTHER["Co-located GPU Jobs"]
            RENDER["4K 3D Rendering & Video<br/>(5 to 9 GB VRAM)"]
        end
    end

    OLLAMA -- "Reverse SSH Tunnel<br/>(restrict + permitlisten)" --> TUN_USER
```

## Quick start

```bash
# 1. Run unit tests (KB exporter, latency benchmark CLI, GPU utilization gate, and RAG VRAM guard / CPU fallback)
python3 -m unittest discover -s tests -v

# 2. Export a SQLite knowledge base into sharded Markdown files
python3 scripts/export_sqlite_kb_to_markdown.py \
  --db ./sample_kb.sqlite \
  --out ./out/kb

# 3. Benchmark an OpenAI-compatible local gateway endpoint
python3 scripts/benchmark_latency.py \
  --base-url http://127.0.0.1:11435/v1 \
  --model MiniCPM5-15B-A2.5B \
  --reasoning-effort none \
  --runs 3

# 4. Run the RAG embedding and reranker service on loopback
uvicorn services.rag_gpu_server:app --host 127.0.0.1 --port 11436
```

## Documentation

| Document | English | 中文 |
| --- | --- | --- |
| Overview | [README.md](README.md) | [README.zh-CN.md](README.zh-CN.md) |
| Scope & Boundaries | [docs/PROJECT_SCOPE.md](docs/PROJECT_SCOPE.md) | [docs/PROJECT_SCOPE.zh-CN.md](docs/PROJECT_SCOPE.zh-CN.md) |
| Architecture & VRAM Budget | [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | [docs/ARCHITECTURE.zh-CN.md](docs/ARCHITECTURE.zh-CN.md) |
| IDE Integration Guide | [docs/IDE_INTEGRATION.md](docs/IDE_INTEGRATION.md) | [docs/IDE_INTEGRATION.zh-CN.md](docs/IDE_INTEGRATION.zh-CN.md) |
| RTX 4000 Ada 20 GB Benchmarks | [docs/benchmarks/rtx-4000-ada-20gb.md](docs/benchmarks/rtx-4000-ada-20gb.md) | N/A |
| Progress & TODO | [TODO.md](TODO.md) | [TODO.zh-CN.md](TODO.zh-CN.md) |
| Security Notes | [SECURITY.md](SECURITY.md) | N/A |

## License

MIT. See [LICENSE](LICENSE).
