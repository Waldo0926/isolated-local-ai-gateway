# isolated-local-ai-gateway

[![CI](https://github.com/Waldo0926/isolated-local-ai-gateway/actions/workflows/ci.yml/badge.svg)](https://github.com/Waldo0926/isolated-local-ai-gateway/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![GPU](https://img.shields.io/badge/GPU-20GB_VRAM_Budget-76B900?logo=nvidia&logoColor=white)
![Security](https://img.shields.io/badge/Exposure-Loopback_Only-16a34a)
![License](https://img.shields.io/badge/License-MIT-0ea5e9)

[English](README.md) · **简体中文**

在一台同时跑4K 3D渲染与视频处理任务的20GB显存Linux工作站上，隔离部署个人Ollama、按需GPU/CPU回退RAG服务与受限反向SSH隧道的脱敏配置、脚本及RTX 4000 Ada实测记录。

> **脱敏说明**：仓库中所有主机名、IP（`198.51.100.10`）、端口与测试样例均为占位符，不含真实服务器密钥、内网拓扑或用户数据。

## 背景与约束

我需要把云端小VPS上吃算力的离线RAG评测、夜间翻译和本地模型实验迁到一台20GB显存Linux工作站，但有三个现实限制：

1. **不能动机器上原有环境**：工作站原本就有系统级Ollama和Open WebUI，直接混用会导致模型列表、知识库和对话记录串在一起。
2. **必须给渲染留显存，也不能盲目当实时主路由**：同机跑一次4K Blender Cycles渲染通常占5至9GB显存，常驻18GB大模型会直接触发CUDA OOM；而后台跑4K扩散视频批处理时，`qwen2.5:7b`冷启动耗时拉长到34.2秒（11.4 tok/s）。微信被动回复有5秒超时限制，因此这条本地链路只承担离线评测、夜间翻译和云端免费接口限流时的备路，不作为唯一实时主路由。
3. **VPS全局禁用了SSH端口转发**：公网VPS加固时配了`AllowTcpForwarding no`，不能为了打通隧道放开全局配置，必须限制到单个`/usr/sbin/nologin`账号和指定回环端口。

## 仓库内容

- **仅监听回环的部署模板（`deploy/`）**：用户级`systemd`独立Ollama服务（`127.0.0.1:11435`，独立`OLLAMA_MODELS`目录，`OLLAMA_KEEP_ALIVE=5m`，`OLLAMA_MAX_LOADED_MODELS=1`）、反向SSH隧道服务、VPS侧`sshd_config.d` `Match User`白名单配置（仅放行`:11435`和`:18888`）、独立Open WebUI Compose（`127.0.0.1:3012`）与PyTorch/JupyterLab实验容器模板（`127.0.0.1:8888`）。
- **带显存门控与CPU回退的RAG服务（`services/rag_gpu_server.py`）**：监听`127.0.0.1:11436`，提供`/v1/embeddings`（`BAAI/bge-m3`）、`/v1/rerank`（`BAAI/bge-reranker-v2-m3`）、`/health`和`/unload`。加载CUDA模型前先用`nvidia-smi`查剩余显存，低于`RAG_MIN_FREE_VRAM_MIB`（默认2800 MiB）或发生CUDA OOM时，重排直接走常驻ONNX INT8 CPU引擎（不可用时退回PyTorch CPU），GPU模型空闲300秒后自动卸载。可选开启`RAG_AUTH_TOKEN` / `RAG_AUTO_TOKEN=1`的Bearer鉴权以及`0600`权限本地发现文件（`RAG_DISCOVERY_FILE`，附带`PID`存活校验`read_discovery_file()`）。
- **SQLite知识库分片导出脚本（`scripts/export_sqlite_kb_to_markdown.py`）**：将问答库、文章、FAQ和指南分段按来源整理并切分为约1.8MB一份的Markdown文件，供Open WebUI导入。
- **延迟与吞吐测试脚本（`scripts/benchmark_latency.py`）**：对任意OpenAI兼容`/v1/chat/completions`接口执行多轮采样（支持`--reasoning-effort`），输出Markdown统计表。
- **GPU忙碌度门禁脚本（`scripts/gpu_utilization_gate.py`）**：通过`nvidia-smi`读取GPU利用率、剩余显存与活跃计算进程（`blender`、`ffmpeg`、`comfyui`、`flashvsr`、`seedvr`），遇到争卡时将路由切至`fallback`（同时集成进`services/rag_gpu_server.py`的`RAG_MAX_GPU_UTIL_PCT`检查）。
- **本地IDE接入指南（[docs/IDE_INTEGRATION.zh-CN.md](docs/IDE_INTEGRATION.zh-CN.md)）**：记录从笔记本通过受限SSH本地端口转发连接VS Code Continue、Cursor与Codex CLI的配置方法。
- **RTX 4000 Ada 20GB实测报告（[docs/benchmarks/rtx-4000-ada-20gb.md](docs/benchmarks/rtx-4000-ada-20gb.md)）**：记录11个本地模型在空闲吞吐、200题RAG评测（含配对McNemar检验）、8段官方指南翻译以及4K任务争卡场景下的实测数据。

## RTX 4000 Ada 20GB实测摘要

| 模型 | 显存占用 | 热态中位延迟 | 吞吐 | 200题RAG正确带链 | 用途与备注 |
| --- | --- | ---: | ---: | ---: | --- |
| `MiniCPM5-15B-A2.5B`（`Q4_K_M`） | 9.2GB VRAM（100% GPU） | 0.36s | 141.4 tok/s | 52%（93/180） | 白天主力（留约10GB余量） |
| `gemma4:26b`（MoE） | 约16.9GiB VRAM（100% GPU） | 0.90s | 69.7 tok/s | 53%（96/180） | 夜间/独享卡主力（75%拒答） |
| `qwen3.5:9b` | 5.5GB VRAM（100% GPU） | 1.07s | 52.3 tok/s | 47%（85/180） | 轻量备选（留约14GB余量） |
| `qwen2.5:7b`（4K扩散争卡期） | GPU满载争抢 | 34.2s | 11.4 tok/s | N/A | 证明争卡期不能扛4秒实时回复 |

完整表格和配对McNemar检验数据见[docs/benchmarks/rtx-4000-ada-20gb.md](docs/benchmarks/rtx-4000-ada-20gb.md)。

## 架构

```mermaid
flowchart LR
    subgraph VPS["云端 VPS（SSH 加固）"]
        BOT["Bot / 应用客户端"]
        TUN_USER["nologin 隧道账号<br/>127.0.0.1:11435 与 :18888"]
        BOT --> TUN_USER
    end

    subgraph WORKSTATION["共享 Linux 工作站（20 GB 显存）"]
        direction TB
        subgraph STACK["隔离个人栈（仅监听 127.0.0.1）"]
            OLLAMA["ollama-isolated<br/>127.0.0.1:11435<br/>KEEP_ALIVE=5m"]
            RAG["rag_gpu_server.py<br/>127.0.0.1:11436<br/>显存门控 + ONNX CPU 回退"]
            WEBUI["私有 Open WebUI<br/>127.0.0.1:3012"]
            MLLAB["PyTorch / JupyterLab<br/>127.0.0.1:8888"]
            KB["分片 Markdown 知识库<br/>（SQLite 导出）"]
            WEBUI --> OLLAMA
            WEBUI -.-> RAG
            KB -.-> WEBUI
        end
        subgraph OTHER["同机其他 GPU 任务"]
            RENDER["4K 3D 渲染与视频处理<br/>（占 5 至 9 GB 显存）"]
        end
    end

    OLLAMA -- "反向 SSH 隧道<br/>（restrict + permitlisten）" --> TUN_USER
```

## 快速开始

```bash
# 1. 运行单元测试（覆盖知识库分片导出、压测脚本、GPU 忙碌度门禁与 RAG 显存门控/CPU 回退）
python3 -m unittest discover -s tests -v

# 2. 将SQLite知识库导出为分片Markdown
python3 scripts/export_sqlite_kb_to_markdown.py \
  --db ./sample_kb.sqlite \
  --out ./out/kb

# 3. 测试本地OpenAI兼容接口延迟与吞吐
python3 scripts/benchmark_latency.py \
  --base-url http://127.0.0.1:11435/v1 \
  --model MiniCPM5-15B-A2.5B \
  --reasoning-effort none \
  --runs 3

# 4. 在回环地址启动RAG向量与重排服务
uvicorn services.rag_gpu_server:app --host 127.0.0.1 --port 11436
```

## 文档索引

| 文档 | 英文 | 中文 |
| --- | --- | --- |
| 概览 | [README.md](README.md) | [README.zh-CN.md](README.zh-CN.md) |
| 范围与边界 | [docs/PROJECT_SCOPE.md](docs/PROJECT_SCOPE.md) | [docs/PROJECT_SCOPE.zh-CN.md](docs/PROJECT_SCOPE.zh-CN.md) |
| 架构与显存预算 | [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | [docs/ARCHITECTURE.zh-CN.md](docs/ARCHITECTURE.zh-CN.md) |
| IDE接入指南 | [docs/IDE_INTEGRATION.md](docs/IDE_INTEGRATION.md) | [docs/IDE_INTEGRATION.zh-CN.md](docs/IDE_INTEGRATION.zh-CN.md) |
| RTX 4000 Ada 20GB实测 | [docs/benchmarks/rtx-4000-ada-20gb.md](docs/benchmarks/rtx-4000-ada-20gb.md) | 无 |
| 进度与待办 | [TODO.md](TODO.md) | [TODO.zh-CN.md](TODO.zh-CN.md) |
| 安全说明 | [SECURITY.md](SECURITY.md) | 无 |

## 许可协议

MIT，见[LICENSE](LICENSE)。
