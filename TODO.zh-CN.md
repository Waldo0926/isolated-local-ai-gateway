# TODO / 待办清单

## 已完成
- [x] 完成五维物理与逻辑隔离架构设计（用户级 systemd + 独立模型目录 + 纯回环端口）
- [x] 确立 20 GB 显存留白规则（`qwen3:14b` 主力 + `qwen2.5:7b` 快响备选，`KEEP_ALIVE=5m`）
- [x] 沉淀最小权限无 Shell 反向 SSH 隧道模板（`nologin` + `Match User` + `authorized_keys restrict`）
- [x] 实现 SQLite 知识库分片 Markdown 导出器（`scripts/export_sqlite_kb_to_markdown.py`）与单元测试
- [x] 实现 OpenAI 兼容接口延迟与吞吐压测工具（`scripts/benchmark_latency.py`）
- [x] 在空闲满血 GPU 状态下跑 `qwen3:14b` vs `qwen2.5:7b` 基准测试并发布报告至 [docs/benchmarks/rtx-4000-ada-20gb.md](docs/benchmarks/rtx-4000-ada-20gb.md)
- [x] 增加 GPU 忙碌度检测门禁（重渲染期间自动熔断实时路由：`scripts/gpu_utilization_gate.py`、`services/rag_gpu_server.py`）
- [x] 补充可复现 PyTorch / LoRA 微调容器模板（`deploy/docker-compose.ml.yml`）
- [x] 为 `services/rag_gpu_server.py` 补充可选 `0600` 服务发现文件（含 PID 存活校验）与可选 Bearer 鉴权
- [x] 补充本地 IDE（VS Code / Cursor / Codex CLI）通过 SSH 隧道接入本地网关的实操指南（[docs/IDE_INTEGRATION.zh-CN.md](docs/IDE_INTEGRATION.zh-CN.md)）

## 接下来
- [ ] 将 `deploy/docker-compose.ml.yml` 中的 Python 依赖固定到锁定文件或预构建镜像层，避免每次启动执行未锁版本的 `pip install`
