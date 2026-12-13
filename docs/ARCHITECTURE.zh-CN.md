# 系统架构与显存预算设计

## 1. 五维物理与逻辑隔离模型

| 隔离维度 | 默认系统服务 | 独立个人栈 |
|---|---|---|
| 进程归属 | 系统级服务 | 非 root 用户级 `systemd`（配合 `Linger=yes` 开机自启） |
| 监听地址 | 默认端口 / 局域网网关 | 严格仅监听 `127.0.0.1:11435`（Ollama）、`:11436`（GPU RAG）、`:3012`（Open WebUI）与 `:8888`（ML Lab） |
| 模型存储 | 系统默认目录 | `${STACK_ROOT}/ollama/models` |
| WebUI 与向量库 | 系统数据卷 | `${STACK_ROOT}/open-webui` |
| 远程访问 | 不互通 | 本机 SSH 端口转发或远端无 Shell 反向隧道 |

## 2. 20 GB 显存预算与模型选型决策

在一张 20 GB 显存（实际可用约 19.5 GiB）显卡同时需要承担 4K 3D 渲染（峰值 5 至 9 GB）的前提下，盲目上“刚好塞满显存”的最大模型是工程反模式。完整延迟、200 题 RAG 评测与翻译实测见 [docs/benchmarks/rtx-4000-ada-20gb.md](benchmarks/rtx-4000-ada-20gb.md)：

| 候选模型 | 实测占用 | 20 GB 适配性 | 与 4K 3D 渲染共存（5 至 9 GB） | 定位 / 结论 |
|---|---|---|---|---|
| **`MiniCPM5-15B-A2.5B`**（`Q4_K_M` MoE） | **约 9.2 GB 显存** | **全显存运行（141.4 tok/s）** | **留出约 10 GB 安全空间** | **白天主力首选** |
| **`gemma4:26b`**（MoE，多模态） | **约 16.9 GiB 显存** | **全显存运行（69.7 tok/s）** | 仅适合夜间 / 独享卡 | **夜间 / 独享高质量主力** |
| **`qwen3:14b`**（稠密基线） | **约 9.3 GB 显存** | **全显存运行 + 充裕上下文** | **留出约 10 GB 安全空间** | **稳定稠密基线** |
| **`qwen2.5:7b`**（轻量基线） | **约 4.7 GB 显存** | **高负载期仍可流畅运行** | **留出约 14.8 GB 空间** | **极速备选** |
| `qwen3:30b-a3b` | 约 18.5 GB | 仅独享时可装下 | 撞上渲染即 OOM | 共享卡场景否决 |
| `qwen3.5:35b-a3b` | 约 20.5 至 21.5 GB | 溢出到内存 | 严重掉速 / OOM | 否决 |

叠加 `OLLAMA_KEEP_ALIVE=5m` 与 `OLLAMA_MAX_LOADED_MODELS=1` 后，空闲 5 分钟即自动释放显存归零。在 Ollama `0.40+` 环境下，调用方应传递 `"reasoning_effort": "none"`（可在 `scripts/benchmark_latency.py` 中通过 `--reasoning-effort` 指定）以可靠关闭思考链。

## 3. 按需 GPU 向量检索与 ML 实验环境

- **GPU与CPU自动回落Embedding及Reranker（`services/rag_gpu_server.py`，`127.0.0.1:11436`）**：托管`BAAI/bge-m3`（`/v1/embeddings`）与`BAAI/bge-reranker-v2-m3`（`/v1/rerank`）。每次推理前先通过`nvidia-smi`检查剩余显存而不提前初始化CUDA上下文（默认阈值`RAG_MIN_FREE_VRAM_MIB=2800`）：显存充足时采用CUDA fp16懒加载并在空闲满`RAG_IDLE_UNLOAD_SECONDS`（默认300秒）或调用`POST /unload`后卸载清显存；当大模型占满显存时，重排请求自动切至常驻内存的ONNX INT8 CPU引擎（`RAG_ONNX_RERANK_PATH`），零显存占用且具备OOM自动回落保护。可选开启`RAG_AUTH_TOKEN` / `RAG_AUTO_TOKEN=1` Bearer鉴权与`0600`权限发现文件（`RAG_DISCOVERY_FILE`，附带`PID`存活校验）。
- **PyTorch / LoRA 实验环境（`deploy/docker-compose.ml.yml`，`127.0.0.1:8888`）**：基于 CUDA 12.4 的可复现容器模板，预装 JupyterLab、`peft`、`trl`、`datasets`、`bitsandbytes` 与 `accelerate`，仅通过 SSH 端口转发（`ssh -L 8888:127.0.0.1:8888`）配合 `JUPYTER_TOKEN` 访问。

## 4. 实测 GPU 争抢教训

我们在后台运行 3 阶段 4K 扩散模型视频超分期间对反向隧道做了端到端压测：
- **空闲满血 GPU 基准**：最高可达 `141.4 tok/s`（`MiniCPM5-15B-A2.5B`）/ `69.7 tok/s`（`gemma4:26b`）
- **扩散模型 100% 占卡期间**：下降至约 `11.4 tokens/s`（冷启动总耗时约 34 秒）

**由此确立的架构铁律**：对存在硬超时限制（如 4 秒被动回复死线）的实时业务，不可在无显存空闲检测的前提下将工作站 GPU 设为唯一主路由，应优先用作 **429 限流兜底、离线评测与夜间批量推理节点**。

## 5. 纵深防御的最小权限反向隧道

不放宽云端 VPS 全局 `AllowTcpForwarding no` 加固项，而是双层锁定：
1. 新建 `/usr/sbin/nologin` 专用隧道账号；
2. 通过 `sshd_config.d/99-restricted-tunnel.conf` 的 `Match User` 块仅放行 `AllowTcpForwarding remote`、`GatewayPorts no` 和白名单 `PermitListen`；
3. 在 `authorized_keys` 中再次叠加 `restrict,port-forwarding,permitlisten=...`，任何单层配置失误均不会扩大攻击面。
