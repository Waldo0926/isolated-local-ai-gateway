# 项目范围与需求说明

## 1. 核心目标

1. 在单张 20 GB 显存的共享 Linux 工作站上，构建与宿主机其他服务**物理与逻辑完全隔离**的个人 OpenAI 兼容大模型网关及 RAG 知识库工作台。
2. 通过明确的显存预算上限与空闲自动卸载策略，确保与同机 4K 3D 渲染任务和平共存、不发生 `CUDA OOM`。
3. 通过**无 Shell、最小权限反向 SSH 隧道**将本地大模型与私有搜索引擎安全映射到云端 VPS，工作站侧零入站公网端口暴露。
4. 提供可复现的 SQLite 知识库分片导出工具与端到端延迟压测脚本。

## 2. 纳入范围

- 独立用户级 `systemd` 服务模板（隔离 Ollama + 自愈反向 SSH 隧道）。
- 遵循最小权限原则的 OpenSSH `Match User` 与 `authorized_keys` 加固模板。
- 仅绑定 `127.0.0.1` 的独立 Open WebUI Docker Compose 模板。
- 通用 SQLite 知识库分片 Markdown 导出工具（`scripts/export_sqlite_kb_to_markdown.py`）。
- OpenAI 兼容接口延迟与吞吐基准压测脚本（`scripts/benchmark_latency.py`）。
- 自动化单元测试与 GitHub Actions CI。

## 3. 明确不做

- 将本地 Ollama 或 Open WebUI 直接裸露在公网或办公局域网。
- 多机分布式集群调度。
- 在仓库中提交任何真实服务器 IP、密钥、凭据或业务私有数据。

## 4. 验收标准

- [x] 独立个人 Ollama 以非 root 用户级服务运行，模型目录独立，且配置 `OLLAMA_KEEP_ALIVE=5m`。
- [x] 主力模型显存占用严格控制在 10 GB 以内（`qwen3:14b` ≈ 9.3 GB），为 20 GB 卡留出约 10 GB 安全缓冲。
- [x] 远端隧道账号无交互式 Shell（`/usr/sbin/nologin`），且被锁定仅允许监听白名单回环端口。
- [x] 知识库分片导出脚本具备完整单元测试并通过 CI。
- [ ] 在空闲满血 GPU 状态下补齐压测报告至 `docs/benchmarks/`。
