# Architecture & VRAM Budget Design

## 1. Multi-Tenant Isolation Model

Every personal component is isolated across **five boundaries**:

| Boundary | Shared / Host Default | Isolated Personal Stack |
|---|---|---|
| Process owner | System `ollama` daemon | User-level `systemd` (`Linger=yes`) |
| Listen address | `127.0.0.1:11434` / LAN gateway | `127.0.0.1:11435` (Ollama), `:11436` (GPU RAG), `:3012` (Open WebUI), `:8888` (ML Lab) only |
| Model weights | `/usr/share/ollama/.ollama/models` | `${STACK_ROOT}/ollama/models` |
| WebUI state & vectors | System data volume | `${STACK_ROOT}/open-webui` |
| Remote access | N/A | Dedicated SSH port-forwarding or `nologin` reverse tunnel |

## 2. 20 GB VRAM Budget & Model Selection Rationale

On an RTX 4000 Ada (20 GB VRAM, ~19.5 GiB usable), choosing the largest model that barely fits is an anti-pattern when the GPU also serves 4K Cycles rendering (5 to 9 GB peak VRAM). Full latency, 200-question RAG shootout, and translation measurements are recorded in [docs/benchmarks/rtx-4000-ada-20gb.md](benchmarks/rtx-4000-ada-20gb.md):

| Candidate Model | Measured Footprint | 20 GB Fit | Coexistence with 4K 3D Render (5 to 9 GB) | Role / Decision |
|---|---|---|---|---|
| **`MiniCPM5-15B-A2.5B`** (`Q4_K_M` MoE) | **~9.2 GB VRAM** | **100% GPU (141.4 tok/s)** | **Safe (~10 GB headroom)** | **Daytime primary** |
| **`gemma4:26b`** (MoE, multimodal) | **~16.9 GiB VRAM** | **100% GPU (69.7 tok/s)** | Off-peak / solo GPU | **Nighttime / solo RAG quality leader** |
| **`qwen3:14b`** (dense baseline) | **~9.3 GB VRAM** | **100% GPU + generous KV cache** | **Safe (~10 GB headroom)** | **Stable dense baseline** |
| **`qwen2.5:7b`** (lightweight baseline) | **~4.7 GB VRAM** | **100% GPU even under heavy load** | **Safe (~14.8 GB headroom)** | **Fast fallback** |
| `qwen3:30b-a3b` | ~18.5 GB | Fits tightly solo | Fails (OOM under render) | Rejected for shared card |
| `qwen3.5:35b-a3b` | ~20.5 to 21.5 GB | Spills to CPU RAM | Fails (severe slowdown / OOM) | Rejected |

Combined with `OLLAMA_KEEP_ALIVE=5m` and `OLLAMA_MAX_LOADED_MODELS=1`, idle VRAM consumption drops to **0 GB** within five minutes. On Ollama `0.40+`, callers pass `"reasoning_effort": "none"` (available via `--reasoning-effort` in `scripts/benchmark_latency.py`) to suppress thinking traces cleanly.

## 3. On-Demand GPU RAG & ML Workbench

- **GPU + CPU-Fallback Embedding & Reranker (`services/rag_gpu_server.py`, `127.0.0.1:11436`)**: Hosts `BAAI/bge-m3` (`/v1/embeddings`) and `BAAI/bge-reranker-v2-m3` (`/v1/rerank`). Queries free VRAM via `nvidia-smi` without initializing a CUDA context (`RAG_MIN_FREE_VRAM_MIB=2800`): when VRAM is available, it lazy-loads CUDA fp16 models and unloads them after `RAG_IDLE_UNLOAD_SECONDS=300` (or via `POST /unload`); when a large LLM occupies the GPU, reranking automatically routes to a resident ONNX INT8 CPU engine (`RAG_ONNX_RERANK_PATH`) with zero VRAM allocation and automatic OOM fallback. Supports optional `RAG_AUTH_TOKEN` / `RAG_AUTO_TOKEN=1` Bearer auth and atomic `0600` discovery metadata (`RAG_DISCOVERY_FILE`) with `PID` liveness verification.
- **PyTorch / LoRA Workbench (`deploy/docker-compose.ml.yml`, `127.0.0.1:8888`)**: Reproducible CUDA 12.4 container with JupyterLab, `peft`, `trl`, `datasets`, `bitsandbytes`, and `accelerate`, accessed solely via SSH port forwarding (`ssh -L 8888:127.0.0.1:8888`) with token authentication (`JUPYTER_TOKEN`).

## 4. Observed GPU Contention Lesson

During end-to-end tunnel testing while a 3-stage 4K diffusion video restoration batch job saturated the GPU:
- **Uncontended GPU baseline**: up to `141.4 tok/s` (`MiniCPM5-15B-A2.5B`) / `69.7 tok/s` (`gemma4:26b`)
- **Under 100% diffusion saturation**: dropped to `~11.4 tokens/s` (cold load ~34 s)

**Architectural rule derived from measurement**: Real-time callers with strict latency budgets (e.g., 4-second passive webhook replies) must treat the workstation GPU as a **fallback / off-peak / batch evaluation backend** unless GPU queue arbitration confirms the card is idle.

## 5. Defense-in-Depth Reverse SSH Tunnel

Instead of relaxing global `AllowTcpForwarding no` on the cloud VPS:
1. Create a dedicated system user `tunnel-svc` with `/usr/sbin/nologin`.
2. Add an isolated `sshd_config.d/99-restricted-tunnel.conf` `Match User` block allowing **only** `AllowTcpForwarding remote`, `GatewayPorts no`, and explicit `PermitListen 127.0.0.1:11435 127.0.0.1:18888`.
3. Mirror the restriction inside `authorized_keys` (`restrict,port-forwarding,permitlisten=...`) so compromise of either layer alone cannot widen access.
