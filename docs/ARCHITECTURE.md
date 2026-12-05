# Architecture & VRAM Budget Design

## 1. Multi-Tenant Isolation Model

Every personal component is isolated across **five boundaries**:

| Boundary | Shared / Host Default | Isolated Personal Stack |
|---|---|---|
| Process owner | System `ollama` daemon | User-level `systemd` (`Linger=yes`) |
| Listen address | `127.0.0.1:11434` / LAN gateway | `127.0.0.1:11435` & `127.0.0.1:3012` only |
| Model weights | `/usr/share/ollama/.ollama/models` | `${STACK_ROOT}/ollama/models` |
| WebUI state & vectors | System data volume | `${STACK_ROOT}/open-webui` |
| Remote access | N/A | Dedicated SSH port-forwarding or `nologin` reverse tunnel |

## 2. 20 GB VRAM Budget & Model Selection Rationale

On an RTX 4000 Ada (20 GB VRAM, ~19.5 GiB usable), choosing the largest model that barely fits is an anti-pattern when the GPU also serves 4K Cycles rendering (5–9 GB peak VRAM):

| Candidate Model | Quantized Footprint | 20 GB Fit | Coexistence with 4K 3D Render (5–9 GB) | Decision |
|---|---|---|---|---|
| `qwen3.5:35b-a3b` | ~20.5–21.5 GB | Spills to CPU RAM | Fails (severe slowdown / OOM) | Rejected |
| `qwen3:30b-a3b` | ~18.5 GB | Fits tightly solo | Fails (OOM under render) | Rejected for shared card |
| **`qwen3:14b`** | **~9.3 GB** | **100% GPU + generous KV cache** | **Safe (~10 GB headroom)** | **Selected primary** |
| **`qwen2.5:7b`** | **~4.7 GB** | **100% GPU even under heavy load** | **Safe (~14.8 GB headroom)** | **Selected fast fallback** |

Combined with `OLLAMA_KEEP_ALIVE=5m` and `OLLAMA_MAX_LOADED_MODELS=1`, idle VRAM consumption drops to **0 GB** within five minutes.

## 3. Observed GPU Contention Lesson

During end-to-end tunnel testing while a 3-stage 4K diffusion video restoration batch job saturated the GPU:
- **Uncontended GPU baseline**: `~95 tokens/s`
- **Under 100% diffusion saturation**: dropped to `~11.4 tokens/s` (cold load ~34 s)

**Architectural rule derived from measurement**: Real-time callers with strict latency budgets (e.g., 4-second passive webhook replies) must treat the workstation GPU as a **fallback / off-peak / batch evaluation backend** unless GPU queue arbitration confirms the card is idle.

## 4. Defense-in-Depth Reverse SSH Tunnel

Instead of relaxing global `AllowTcpForwarding no` on the cloud VPS:
1. Create a dedicated system user `tunnel-svc` with `/usr/sbin/nologin`.
2. Add an isolated `sshd_config.d/99-restricted-tunnel.conf` `Match User` block allowing **only** `AllowTcpForwarding remote`, `GatewayPorts no`, and explicit `PermitListen 127.0.0.1:11435 127.0.0.1:18888`.
3. Mirror the restriction inside `authorized_keys` (`restrict,port-forwarding,permitlisten=...`) so compromise of either layer alone cannot widen access.
