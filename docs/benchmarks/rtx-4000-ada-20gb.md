# RTX 4000 Ada (20 GB VRAM) Latency & Contention Benchmark

Measured on an isolated user-level Ollama `0.40.13` instance (`127.0.0.1:11435`, `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`, `OLLAMA_KEEP_ALIVE=5m`) running on an NVIDIA RTX 4000 Ada Generation (20 GB VRAM, ~19.5 GiB usable).

## 1. Idle GPU Benchmark (100% GPU Residency)

Prompt: two-sentence Chinese university policy explanation (`max_tokens=120`, `temperature=0.0`, 1 warmup + 3 measured runs).

| Model & Setting | VRAM Used (`ollama ps`) | GPU Split | Warm Median Latency | Throughput | Thinking Active? |
| --- | --- | --- | ---: | ---: | --- |
| `qwen2.5:7b` | 4.6 GB | 100% GPU | **0.70 s** | **68.2 tok/s** | No |
| `qwen3:14b` (`reasoning_effort="none"`) | **9.3 GB** | **100% GPU** | **1.57 s** | **35.1 tok/s** | **No** |
| `qwen3:14b` (`/no_think` suffix only) | 9.3 GB | 100% GPU | 3.42 s | 35.1 tok/s | Yes (consumed token budget) |
| `qwen3:14b` (default thinking) | 9.3 GB | 100% GPU | 3.43 s | 35.0 tok/s | Yes |

### Key Implementation Findings

1. **Always pass `"reasoning_effort": "none"` for latency-sensitive Qwen3 calls on Ollama `0.40+`**: Appending `/no_think` to the prompt alone did **not** suppress reasoning traces through the OpenAI-compatible `/v1/chat/completions` endpoint; passing `"reasoning_effort": "none"` reliably disabled thinking and cut latency by more than half (`3.43 s -> 1.57 s`).
2. **Verified 10 GB Headroom for Co-located 4K Rendering**: `qwen3:14b` occupies **9.3 GB** at `4096` context (`100% GPU`), leaving **~10.2 GB** free on a 20 GB card while active, and **0 GB** after 5 idle minutes.

## 2. Contended GPU Comparison (During 4K Diffusion Batch)

| Condition | Model | Measured Latency | Throughput | Safe for 4 s Webhook? |
| --- | --- | ---: | ---: | --- |
| Idle GPU (uncontended) | `qwen2.5:7b` | 0.70 s (warm) / 3.47 s (cold) | 68.2 tok/s | Yes |
| Idle GPU (uncontended) | `qwen3:14b` (`reasoning_effort=none`) | 1.57 s (warm) | 35.1 tok/s | Yes (warm) |
| 100% saturated by 4K diffusion batch | `qwen2.5:7b` (cold over SSH tunnel) | 34.2 s | 11.4 tok/s | **No** |

**Takeaway**: Without a GPU-idle check, a shared workstation should act as an off-peak batch engine or rate-limit fallback rather than the sole real-time path for hard-timeout webhooks.
