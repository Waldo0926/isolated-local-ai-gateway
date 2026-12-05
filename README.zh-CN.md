# isolated-local-ai-gateway（单卡多租户显存隔离本地 AI 平台与最小权限隧道网关）

[![CI](https://github.com/Waldo0926/isolated-local-ai-gateway/actions/workflows/ci.yml/badge.svg)](https://github.com/Waldo0926/isolated-local-ai-gateway/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![GPU](https://img.shields.io/badge/GPU-20GB_VRAM_Budget-76B900?logo=nvidia&logoColor=white)
![Security](https://img.shields.io/badge/Exposure-Loopback_Only-16a34a)
![License](https://img.shields.io/badge/License-MIT-0ea5e9)

[English](README.md) · **简体中文**

一套面向真实生产环境的**单卡（20 GB 显存）多租户隔离本地大模型平台与最小权限反向隧道网关**工程实践——在保证零局域网/公网暴露的前提下，为同机共存的 4K 3D 渲染任务预留约 10 GB 安全显存空间，并通过无 Shell 反向 SSH 隧道把本地大模型与私有检索安全暴露给云端 VPS，附带 SQLite 知识库自动分片导出与端到端延迟压测工具。

> **脱敏说明**：本仓库中的所有主机名、IP（`198.51.100.10`）、端口与测试数据均为脱敏占位符，不含任何真实服务器密钥、生产内网拓扑或用户隐私数据。

---

## 项目背景与解决的核心工程问题

在一台 20 GB 显存（如 RTX 4000 Ada）的共享 Linux 工作站上同时承担离线重渲染（Blender 4K Cycles / AI 视频超分）和个人 AI/RAG 推理时，常规部署方式常遇到三个致命痛点：

1. **多租户数据混杂**：共用同一个 Ollama 进程或 Open WebUI 实例会导致个人知识库、模型列表与对话历史互相可见。
2. **显存撞车 OOM**：直接拉取 18.5 GB 的 30B MoE 模型会把卡吃满，一旦同机触发 5–9 GB 的 4K 3D 渲染即刻报 `CUDA Out of Memory`。
3. **隧道权限过宽**：在已做安全加固的公网 VPS 上为了打通内网算力而全局放开 `AllowTcpForwarding yes`，会破坏既有纵深防御。

本项目将解决这三类问题的完整配置模板、脚本、实测决策与自动化测试沉淀为可复现的工程仓库。

---

## 核心特性

- **物理与逻辑双重隔离**：通过用户级 `systemd` 运行独立 Ollama 实例（`127.0.0.1:11435`，独立 `OLLAMA_MODELS` 目录），配套独立 Open WebUI 容器（`127.0.0.1:3012`）；所有端口严格仅监听 `127.0.0.1`。
- **可验证的显存留白策略**：强制 `OLLAMA_KEEP_ALIVE=5m` 与 `OLLAMA_MAX_LOADED_MODELS=1`，主力模型锁定 9.3 GB（`qwen3:14b`），轻量快响备选 4.7 GB（`qwen2.5:7b`）——空闲时占 **0 GB 显存**，推理时仍给同机 4K 渲染留出 **~10 GB 安全余量**。
- **最小权限无 Shell 反向隧道**：在远端云 VPS 上新建 `/usr/sbin/nologin` 专用隧道账号，叠加 `sshd_config.d` `Match User` 与 `authorized_keys` `restrict,port-forwarding,permitlisten` 双重限制，仅允许监听指定本机回环端口。
- **RAG 知识库自动分片导出**：`scripts/export_sqlite_kb_to_markdown.py` 将结构化 SQLite 问答库、FAQ、文章与官方指南分块自动按来源归类并按 ~1.8 MB 切分导出，开箱适配 Open WebUI 向量化导入。
- **GPU 争抢与延迟基准压测**：`scripts/benchmark_latency.py` 对任意 OpenAI 兼容接口执行多轮延迟/吞吐采样并输出 Markdown 报告，避免在后台高负载期盲目切换线上路由。

---

## 快速开始

```bash
# 1. 运行自动化单元测试（使用合成 SQLite 知识库验证分片与导出）
python3 -m unittest discover -s tests -v

# 2. 将 SQLite 知识库导出为分片 Markdown 文件包
python3 scripts/export_sqlite_kb_to_markdown.py \
  --db ./sample_kb.sqlite \
  --out ./out/kb

# 3. 压测本地 OpenAI 兼容接口延迟与吞吐
python3 scripts/benchmark_latency.py \
  --base-url http://127.0.0.1:11435/v1 \
  --model qwen3:14b \
  --runs 3
```

---

## 文档导航

| 文档 | 英文 | 中文 |
|---|---|---|
| 项目概览 | [README.md](README.md) | [README.zh-CN.md](README.zh-CN.md) |
| 需求范围与边界 | [docs/PROJECT_SCOPE.md](docs/PROJECT_SCOPE.md) | [docs/PROJECT_SCOPE.zh-CN.md](docs/PROJECT_SCOPE.zh-CN.md) |
| 系统架构与显存预算 | [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | [docs/ARCHITECTURE.zh-CN.md](docs/ARCHITECTURE.zh-CN.md) |
| 开发进度与待办 | [TODO.md](TODO.md) | [TODO.zh-CN.md](TODO.zh-CN.md) |
| 安全模型 | [SECURITY.md](SECURITY.md) | — |
| AI 协作规范 | [AGENTS.md](AGENTS.md) | — |

## 开源许可

MIT — 详见 [LICENSE](LICENSE)。
