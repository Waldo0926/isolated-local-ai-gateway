# 本地 IDE 接入指南

本文说明如何在笔记本上的 VS Code、Cursor 或 Codex CLI 中，通过受限 SSH 隧道安全接入工作站隔离网关，全程不向公网暴露任何大模型端口。

> **脱敏说明**：请将文中的 RFC 5737 占位地址（`198.51.100.10`）与 SSH 别名（`workstation-gpu`）替换为你自己的私有主机配置。

## 1. 接入前先过 GPU 忙碌度门禁

工作站隔离 Ollama（`127.0.0.1:11435`）与 4K Blender Cycles / 视频批处理共用一张 20 GB 显存的 RTX 4000 Ada。切入交互式编码补全前，建议先跑一遍门禁脚本：

```bash
python3 scripts/gpu_utilization_gate.py \
  --max-gpu-util 70 \
  --min-free-vram 4096 \
  --primary-url http://127.0.0.1:11435/v1 \
  --fallback-url https://api.example.invalid/v1 \
  --format shell \
  --exit-code
```

只要检测到 `blender`、`ffmpeg` 或 `comfyui` 进程正在占用 GPU、GPU 利用率超过 70%，或剩余显存低于 4096 MiB，门禁会返回 `route="fallback"` 且退出码为 `2`，避免交互请求掉进 34 秒争卡排队。

## 2. 建立纯回环本地 SSH 端口转发

在笔记本的 `~/.ssh/config` 增加转发配置：

```sshconfig
Host workstation-gpu
  HostName 198.51.100.10
  User tunnel-guest
  IdentityFile ~/.ssh/id_ed25519
  ExitOnForwardFailure yes
  LocalForward 127.0.0.1:11435 127.0.0.1:11435
  LocalForward 127.0.0.1:11436 127.0.0.1:11436
```

开启不分配远端 Shell 的转发连接：

```bash
ssh -N workstation-gpu
```

在本地确认端口已打通：

```bash
curl -s http://127.0.0.1:11435/v1/models
```

## 3. 配置常见编码客户端

所有客户端均连接到本地回环地址 `http://127.0.0.1:11435/v1`。

### VS Code（Continue 或其他 OpenAI 兼容插件）

在插件配置里填写模型与本地转发地址：

```json
{
  "models": [
    {
      "title": "Workstation MiniCPM5-15B",
      "provider": "openai",
      "model": "MiniCPM5-15B-A2.5B",
      "apiBase": "http://127.0.0.1:11435/v1",
      "apiKey": "ollama-local"
    }
  ]
}
```

若工作站同机有其他渲染任务、需要更大显存余量，可将 `model` 换为 `qwen3.5:9b`。

### Cursor

1. 打开 **Settings** -> **Models** -> **OpenAI API Key**。
2. 填入任意占位密钥（例如 `ollama-local`），隔离 Ollama 实例仅靠回环绑定控制访问。
3. 开启 **Override OpenAI Base URL** 并填写 `http://127.0.0.1:11435/v1`。
4. 添加自定义模型名称（如 `MiniCPM5-15B-A2.5B` 或 `gemma4:26b`）。

### Codex CLI

可在 `~/.codex/config.toml` 中增加指向本地转发端口的自定义 provider：

```toml
[model_providers.workstation_local]
name = "Workstation Ollama"
base_url = "http://127.0.0.1:11435/v1"
wire_api = "chat"
```

## 4. 可选连接本地 RAG 重排服务

如果同时调用工作站上的 `services/rag_gpu_server.py`（`127.0.0.1:11436`）且开启了 `RAG_AUTH_TOKEN` 或 `RAG_AUTO_TOKEN=1` 鉴权，请求 `/v1/embeddings` 与 `/v1/rerank` 时需要带上 `Authorization: Bearer <token>` 请求头；本机同用户脚本可通过 `read_discovery_file()` 校验 PID 存活后读取 `0600` 发现文件里的端口与令牌。
