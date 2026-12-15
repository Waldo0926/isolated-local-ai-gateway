# IDE Integration Guide

This guide explains how to connect VS Code, Cursor, or Codex CLI on a laptop to the isolated workstation LLM gateway without exposing any port to the public internet.

> **Sanitization notice:** Replace the RFC 5737 documentation host (`198.51.100.10`) and SSH alias (`workstation-gpu`) with your own private SSH configuration.

## 1. Check GPU contention before routing real-time traffic

The isolated workstation (`127.0.0.1:11435`) shares a 20 GB RTX 4000 Ada with 4K Blender Cycles and video jobs. Run the utilization gate over SSH (or on the workstation) before pointing interactive IDE requests at the local GPU:

```bash
python3 scripts/gpu_utilization_gate.py \
  --max-gpu-util 70 \
  --min-free-vram 4096 \
  --primary-url http://127.0.0.1:11435/v1 \
  --fallback-url https://api.example.invalid/v1 \
  --format shell \
  --exit-code
```

If `blender`, `ffmpeg`, or `comfyui` is active, utilization exceeds 70%, or free VRAM drops below 4096 MiB, the gate switches `route` to `"fallback"` and exits with code `2` so interactive coding requests avoid 34 s contended-GPU queues.

## 2. Open a loopback-only SSH tunnel from your laptop

Configure `~/.ssh/config` on your laptop:

```sshconfig
Host workstation-gpu
  HostName 198.51.100.10
  User tunnel-guest
  IdentityFile ~/.ssh/id_ed25519
  ExitOnForwardFailure yes
  LocalForward 127.0.0.1:11435 127.0.0.1:11435
  LocalForward 127.0.0.1:11436 127.0.0.1:11436
```

Start the tunnel in the background (`-N` runs no remote command):

```bash
ssh -N workstation-gpu
```

Verify the forwarded OpenAI-compatible model endpoint locally:

```bash
curl -s http://127.0.0.1:11435/v1/models
```

## 3. Configure local coding clients

All OpenAI-compatible clients connect strictly to `http://127.0.0.1:11435/v1`.

### VS Code (Continue / OpenAI-compatible extensions)

Set the provider base URL and model in your extension configuration:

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

For fast inline autocomplete when 4K jobs need extra headroom, switch `model` to `qwen3.5:9b`.

### Cursor

1. Open **Settings** -> **Models** -> **OpenAI API Key**.
2. Set the placeholder API key (`ollama-local`) because Ollama only enforces local loopback binding.
3. Enable **Override OpenAI Base URL** and set `http://127.0.0.1:11435/v1`.
4. Add custom model IDs (`MiniCPM5-15B-A2.5B` or `gemma4:26b`).

### Codex CLI

Point an OpenAI-compatible profile at the forwarded loopback port:

```toml
# ~/.codex/config.toml (example custom provider)
[model_providers.workstation_local]
name = "Workstation Ollama"
base_url = "http://127.0.0.1:11435/v1"
wire_api = "chat"
```

## 4. Optional local RAG endpoint access

When using `services/rag_gpu_server.py` (`127.0.0.1:11436`) with Bearer authentication enabled (`RAG_AUTH_TOKEN` or `RAG_AUTO_TOKEN=1`), pass `Authorization: Bearer <token>` on `/v1/embeddings` and `/v1/rerank`. On the workstation host, local helpers can read the `0600` discovery file via `read_discovery_file()` after verifying the service PID is alive.
