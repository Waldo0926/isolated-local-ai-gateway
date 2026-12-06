# RTX 4000 Ada (20 GB VRAM) Latency & Model Shootout Benchmark

Measured on an isolated user-level Ollama instance (`127.0.0.1:11435`, `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`, `OLLAMA_KEEP_ALIVE=5m`) running on an NVIDIA RTX 4000 Ada Generation (20 GB VRAM, ~19.5 GiB usable) with 62 GiB host RAM. Baseline 2025 models were tested on Ollama `0.40.13`; 2026 models (`qwen4:35b-a3b`, `gemma4:26b`, `qwen3.8:27b`, `qwen3.5:9b`) were benchmarked on an isolated user-space Ollama `0.40.21` binary.

## 1. Idle GPU Benchmark (Uncontended, `reasoning_effort="none"`)

Prompt: two-sentence Chinese university policy explanation (`max_tokens=120`, `temperature=0.0`, 1 warmup + 3 measured runs).

| Model | Disk Size | Actual Memory Footprint | GPU / Host Split | Warm Median Latency | Throughput | Safe 24×7 Alongside 4K Render? |
| --- | ---: | --- | --- | ---: | ---: | --- |
| **`MiniCPM5-15B-A2.5B`** (`Q4_K_M`, MoE) | 9.1 GB | **9.2 GB VRAM** | **100% GPU** | **0.36 s** | **141.4 tok/s** | **Yes (~10 GB headroom)** |
| `glm-4.7-flash` (MoE) | 19 GB | 19 GB VRAM | 100% GPU | 0.50 s | 90.2 tok/s | Off-peak / solo |
| **`gemma4:26b` (MoE, multimodal)** | 18 GB | ~16.9 GiB VRAM | **100% GPU** | **0.90 s** | **69.7 tok/s** | Off-peak / solo |
| `qwen2.5:7b` (legacy baseline) | 4.7 GB | 4.6 GB VRAM | 100% GPU | 0.70 s | 68.2 tok/s | Yes |
| `inkling-2-mini` (Looped MoE) | 17–19 GB | 16–19 GB VRAM | 100% GPU | 2.55 s | 62.8 tok/s | Unusable (`reasoning_effort=none` returns empty `content`) |
| `Qwen4-35B-A3B-Uncensored` (`Q4_K_M`, MoE+PLE) | 38 GB | 32 GB total | 56% GPU / 44% RAM | 2.24 s | 53.5 tok/s | Off-peak / solo |
| **`qwen3.5:9b` (multimodal)** | 6.6 GB | **5.5 GB VRAM** | **100% GPU** | **1.07 s** | **52.3 tok/s** | **Yes (~14 GB headroom)** |
| `qwen4:35b-a3b` (official MoE+PLE, 1M ctx) | 36 GB | 32 GB total | 56% GPU / 44% RAM | 1.68 s | 46.5 tok/s | Off-peak / solo |
| `bonsai-2:27b` (low-bit ternary) | 8.3 GB | 8.0 GB VRAM | 100% GPU | 1.43 s | 35.6 tok/s | Yes (~11 GB headroom) |
| `qwen3:14b` (legacy baseline) | 9.3 GB | 9.3 GB VRAM | 100% GPU | 1.57 s | 35.1 tok/s | Yes (~10 GB headroom) |
| `qwen3.8:27b` (dense) | 17 GB | ~15.8 GiB VRAM | **100% GPU** | 1.80 s | 29.4 tok/s | Off-peak / solo |

### Thinking Toggle Verification (`qwen3:14b` reference)

| Setting | Warm Median Latency | Throughput | Thinking Active? |
| --- | ---: | ---: | --- |
| `reasoning_effort="none"` | **1.57 s** | 35.1 tok/s | **No** |
| `/no_think` prompt suffix only | 3.42 s | 35.1 tok/s | Yes (still consumed token budget) |
| Default thinking | 3.43 s | 35.0 tok/s | Yes |

## 2. 200-Question RAG Evaluation Shootout (Paired McNemar Verified)

Evaluated over an identical 200-question sample from a 1,208-question bilingual university Q&A dataset under strict quote-only verification and a 4-second webhook latency target (`WXBOT_LLM_TIMEOUT=8`).

### 2a. Same-Codebase Round 2 (67% Retrieval Base, Paired McNemar Tests)

| Model | Correct Link | Answered | Abstain (20 OOD) | Uncited Drop | Unsupported Quote | Timeout | P50 / P95 | >4 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`gemma4:26b` (Nighttime King)** | **53%** (96/180) | 81% | **75%** (15/20) | **0%** | **6%** | **1%** | **1.4s / 3.0s** | **0%** |
| **`MiniCPM5-15B-A2.5B` (Daytime King)** | **52%** (93/180) | **85%** | 60% (12/20) | 1% | 12% | 2% | 1.5s / 3.3s | 2% |
| `glm-4.7-flash` | 47% (84/180) | 84% | 70% (14/20) | **0%** | 9% | 9% | 2.0s / 3.7s | 3% |
| `bonsai-2:27b` | 39% (70/180) | 68% | **75%** (15/20) | **0%** | **6%** | 32% | 3.2s / 4.9s | 12% |

Paired McNemar (`link_in_reply`, N=180):
- `gemma4:26b` vs `glm-4.7-flash`: **16 wins vs 4 losses** (`chi2 = 6.05, p = 0.0139`, statistically significant).
- `gemma4:26b` vs `MiniCPM5-15B-A2.5B`: **9 wins vs 6 losses** (`p = 0.61`), while `gemma4:26b` leads abstain **3 vs 0** (75% vs 60%) and halves unsupported quotes (6% vs 12%).
- `MiniCPM5-15B-A2.5B` vs `glm-4.7-flash`: **14 wins vs 5 losses** (`chi2 = 3.37, p = 0.0665`) at half the VRAM (9.2 GB vs 19 GB).

### 2b. Round 1 Baseline (71% Retrieval Base)

| Model | Correct Link | Answered | Abstain (20 OOD) | Uncited Drop | Unsure | Unsupported Quote | Timeout | P50 / P95 | >4 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`gemma4:26b`** | **52%** (93/180) | **84%** | 70% (14/20) | **0%** | 18% | 9% | **2%** | **1.8s / 3.5s** | 2% |
| `qwen3.5:9b` | 47% (85/180) | 83% | 35% (7/20) | 1% | 4% | 9% | 12% | 2.4s / 4.0s | 4% |
| `Qwen4-35B-A3B-Uncensored` | 43% (78/180) | 66% | **75%** (15/20) | **0%** | 24% | 6% | 22% | 3.0s / 4.5s | 8% |
| `qwen3.8:27b` | 41% (74/180) | 69% | **75%** (15/20) | **0%** | 11% | **5%** | 34% | 3.5s / 5.0s | 14% |
| `qwen4:35b-a3b` (official) | 38% (69/180) | 62% | **75%** (15/20) | 6% | 25% | **5%** | 22% | 3.1s / 4.5s | 10% |
| `qwen2.5:7b` (legacy) | 34% (62/180) | 63% | **75%** (15/20) | **0%** | 36% | 13% | 4% | **1.8s / 3.5s** | **0%** |

## 3. Official Documentation Translation Benchmark (8 Paragraphs + Glossary Protection)

| Model | Programmatic `facts_kept` | Warm Total (8 Paras) | Manual Review Notes |
| --- | :---: | ---: | --- |
| **`MiniCPM5-15B-A2.5B`** | **8/8 PASS** | **2.7 s** | Fastest overall; most fluent para 4; leaked `firsthand` in para 5 |
| `glm-4.7-flash` | **8/8 PASS** | **4.5 s** | Zero English leakage (cleanly translated `first hand`); awkward word order in para 4 |
| **`gemma4:26b`** | **8/8 PASS** | **5.0 s** | Zero English leakage (cleanly translated `first hand`); minor awkward phrasing in para 4 |
| `qwen3.5:9b` | 8/8 PASS | 7.4 s | Fast & lightweight, but word-order glitch in para 4 + leaked `firsthand` in para 5 |
| `Qwen4-35B-A3B-Uncensored` | 8/8 PASS | 8.9 s | Natural Chinese in para 4, clean output, leaked `firsthand` in para 5 |
| `qwen4:35b-a3b` (official) | 8/8 PASS | 11.2 s | Natural Chinese in para 4, but echoed source English once in para 2 + leaked `firsthand` in para 5 |
| `qwen3.8:27b` | 8/8 PASS | 12.6 s | Reversed `off campus` -> `on campus` in para 4 + leaked `firsthand` in para 5 |
| `bonsai-2:27b` | 8/8 PASS | 13.0 s | Left untranslated `campus` in para 4, repeated term in para 6 |
| `qwen3:14b` (legacy) | 8/8 PASS | 32.9 s | Clean and reliable, but 6.6× slower than `gemma4:26b` |
| `qwen2.5:7b` (legacy) | 7/8 PASS | ~12 s | Hallucinated 13 unit codes in para 8 |
| `inkling-2-mini` | 0/8 FAIL | — | Empty `content` under `reasoning_effort="none"` on Ollama `0.40.21` |

### Key Implementation Findings

1. **Full-GPU MoE beats hybrid GPU+RAM MoE on long RAG prompts**: `gemma4:26b` (100% GPU, ~16.9 GiB) runs at **69.7 tok/s** with P50 **1.8 s** and **2% timeout** on 1,500-token RAG contexts. `qwen4:35b-a3b` (56% GPU / 44% RAM via PLE lookup table) hits ~47–53 tok/s on short prompts, but CPU+RAM prefill pushes long-context P50 to **3.0–3.1 s** with **22% timeout** under hard webhook budgets.
2. **Always pass `"reasoning_effort": "none"` on Ollama `0.40+`**: Appending `/no_think` alone did not suppress reasoning traces via `/v1/chat/completions`.
3. **Co-located GPU Hygiene**: Keep ComfyUI Flux jobs from pinning ~16 GiB VRAM indefinitely by calling `POST /free` (`{"unload_models": true, "free_memory": true}`) in a `finally` block after each generation, and keep `OLLAMA_KEEP_ALIVE=5m` so idle LLM VRAM returns to 0 GB.

## 4. Contended GPU Comparison (During 4K Diffusion Batch)

| Condition | Model | Measured Latency | Throughput | Safe for 4 s Webhook? |
| --- | --- | ---: | ---: | --- |
| Idle GPU (uncontended) | `gemma4:26b` (`reasoning_effort=none`) | 0.90 s (warm) | 69.7 tok/s | Yes (solo GPU) |
| Idle GPU (uncontended) | `qwen3.5:9b` (`reasoning_effort=none`) | 1.07 s (warm) | 52.3 tok/s | Yes (even with 4K render) |
| 100% saturated by 4K diffusion batch | `qwen2.5:7b` (cold over SSH tunnel) | 34.2 s | 11.4 tok/s | **No** |

**Takeaway**: Without a GPU-idle check, a shared workstation should act as an off-peak batch engine or rate-limit fallback rather than the sole real-time path for hard-timeout webhooks.
