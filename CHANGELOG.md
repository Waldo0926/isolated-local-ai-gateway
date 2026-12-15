# Changelog

## 2026-12-16

- Added `scripts/gpu_utilization_gate.py` and wired GPU utilization / active render-process gating (`RAG_MAX_GPU_UTIL_PCT`, `RAG_BUSY_PROCESSES`) into `services/rag_gpu_server.py`, plus bilingual IDE integration guides (`docs/IDE_INTEGRATION.md`, `docs/IDE_INTEGRATION.zh-CN.md`), unit tests (`tests/test_gpu_utilization_gate.py`), and synchronized `TODO*.md` / `README*.md`.
- 新增`scripts/gpu_utilization_gate.py`，并在`services/rag_gpu_server.py`中集成GPU利用率与重负载进程门控（`RAG_MAX_GPU_UTIL_PCT`、`RAG_BUSY_PROCESSES`），补充中英文IDE接入指南（`docs/IDE_INTEGRATION.md`、`docs/IDE_INTEGRATION.zh-CN.md`）与单元测试，并同步更新`TODO*.md`与`README*.md`。
- CI now type checks `scripts/` and `services/` with mypy 2.4.1 (`mypy.ini`, `check_untyped_defs`). No code changes were needed.
- CI 新增 mypy 2.4.1 类型检查（`mypy.ini`，开启 `check_untyped_defs`），覆盖 `scripts/` 和 `services/`，现有代码无需改动。

## 2026-12-14

- Added the localized Mermaid architecture diagram section (`## 架构`) to `README.zh-CN.md` for full structural parity with `README.md`.
- 在 `README.zh-CN.md` 补全 `## 架构` 中文 Mermaid 架构图，与 `README.md` 章节结构保持一致。

## 2026-12-13

- Added optional Bearer token authentication (`RAG_AUTH_TOKEN`, `RAG_AUTO_TOKEN=1`) and atomic `0600` local service discovery JSON (`RAG_DISCOVERY_FILE`) with `PID` liveness checks (`read_discovery_file()`, `remove_discovery_file()`) to `services/rag_gpu_server.py` while keeping `/health` unauthenticated without exposing tokens.
- Added unit tests in `tests/test_rag_gpu_server.py` and updated `.env.example`, `README*.md`, `TODO*.md`, and `docs/ARCHITECTURE*.md`.
- 为`services/rag_gpu_server.py`新增可选Bearer鉴权（`RAG_AUTH_TOKEN`、`RAG_AUTO_TOKEN=1`）与`0600`权限本地服务发现文件（`RAG_DISCOVERY_FILE`，含`PID`存活校验`read_discovery_file()`与清理`remove_discovery_file()`），`/health`接口保持可读且不泄露Token；同步补充单元测试与中英文文档。
