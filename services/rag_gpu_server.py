"""On-demand GPU + CPU-Fallback Embedding (BAAI/bge-m3) & Reranker (BAAI/bge-reranker-v2-m3) microservice.

Binds strictly to 127.0.0.1:11436.
- Queries free GPU VRAM via nvidia-smi (zero CUDA context allocation) before loading onto CUDA.
- When free VRAM >= RAG_MIN_FREE_VRAM_MIB (default 2800 MiB), loads FP16 models onto CUDA and
  auto-unloads GPU models after IDLE_UNLOAD_SECONDS (default 300s).
- When GPU VRAM is busy (e.g., an LLM occupies VRAM), routes reranking immediately to a
  resident ONNX INT8 CPU engine (zero cold-start, zero VRAM usage) instead of throwing OOM 500.
"""
from __future__ import annotations

import gc
import hmac
import json
import logging
import math
import os
import secrets
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import CrossEncoder, SentenceTransformer

log = logging.getLogger("rag_gpu_server")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

EMBED_MODEL = os.environ.get("RAG_EMBED_MODEL", "BAAI/bge-m3")
RERANK_MODEL = os.environ.get("RAG_RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
IDLE_UNLOAD_SECONDS = int(os.environ.get("RAG_IDLE_UNLOAD_SECONDS", "300"))
MIN_FREE_VRAM_MIB = int(os.environ.get("RAG_MIN_FREE_VRAM_MIB", "2800"))
MAX_GPU_UTIL_PCT = int(os.environ.get("RAG_MAX_GPU_UTIL_PCT", "85"))
BUSY_PROCESS_PATTERNS = tuple(
    p.strip().lower()
    for p in os.environ.get("RAG_BUSY_PROCESSES", "blender,ffmpeg,comfyui,flashvsr,seedvr").split(",")
    if p.strip()
)
ONNX_RERANK_PATH = os.environ.get(
    "RAG_ONNX_RERANK_PATH",
    str(Path(__file__).resolve().parent / "onnx-reranker-int8" / "model_int8.onnx"),
)
CPU_RERANK_WORKERS = int(os.environ.get("RAG_CPU_RERANK_WORKERS", "10"))
CPU_RERANK_INTRA_THREADS = int(os.environ.get("RAG_CPU_RERANK_INTRA_THREADS", "2"))
RERANK_MAX_LENGTH = int(os.environ.get("RAG_RERANK_MAX_LENGTH", "512"))
VRAM_CACHE_SECONDS = 2.0
AUTH_TOKEN = os.environ.get("RAG_AUTH_TOKEN", "").strip()
AUTO_TOKEN = os.environ.get("RAG_AUTO_TOKEN", "0").strip() == "1"
DISCOVERY_FILE = os.environ.get("RAG_DISCOVERY_FILE", "").strip()
DISCOVERY_HOST = os.environ.get("RAG_HOST", "127.0.0.1").strip()
DISCOVERY_PORT = int(os.environ.get("RAG_PORT", "11436"))


def resolve_auth_token(
    configured: str | None = None,
    auto_token: bool | None = None,
) -> str:
    """Return the configured Bearer token, or mint one when auto_token is enabled."""
    token = (AUTH_TOKEN if configured is None else configured).strip()
    if token:
        return token
    use_auto = AUTO_TOKEN if auto_token is None else auto_token
    return secrets.token_urlsafe(24) if use_auto else ""


def is_bearer_authorized(auth_header: str | None, active_token: str) -> bool:
    """Verify an Authorization: Bearer header against active_token in constant time."""
    if not active_token:
        return True
    if not auth_header or not auth_header.startswith("Bearer "):
        return False
    supplied = auth_header[7:].strip()
    return bool(supplied) and hmac.compare_digest(supplied, active_token)


def write_discovery_file(
    path: Path,
    *,
    host: str,
    port: int,
    token: str,
    pid: int | None = None,
) -> Path:
    """Atomically write a 0600 local service discovery JSON file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "pid": os.getpid() if pid is None else pid,
        "host": host,
        "port": port,
        "token": token,
        "started_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
            handle.write("\n")
        os.replace(tmp_name, target)
        os.chmod(target, 0o600)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return target


def read_discovery_file(path: Path) -> dict[str, Any]:
    """Read discovery JSON and confirm the recorded PID is alive before returning it."""
    target = Path(path)
    if not target.is_file():
        raise RuntimeError(f"Discovery file not found: {target}")
    info = json.loads(target.read_text(encoding="utf-8"))
    pid = int(info.get("pid", 0))
    if pid <= 0:
        raise RuntimeError(f"Invalid discovery PID in {target}")
    try:
        os.kill(pid, 0)
    except OSError as exc:
        raise RuntimeError(f"Service PID {pid} is not running; remove stale discovery file.") from exc
    return info


def remove_discovery_file(path: Path, *, expected_pid: int | None = None) -> bool:
    """Remove discovery file only when it still belongs to expected_pid."""
    target = Path(path)
    if not target.is_file():
        return False
    if expected_pid is not None:
        try:
            info = json.loads(target.read_text(encoding="utf-8"))
            if int(info.get("pid", 0)) != expected_pid:
                return False
        except Exception:
            return False
    try:
        target.unlink()
        return True
    except OSError:
        return False

_lock = threading.Lock()
_vram_cache: tuple[float, int | None, str | None] = (0.0, None, None)
_activity_cache: tuple[float, int | None, tuple[str, ...]] = (0.0, None, ())

_embedder_gpu: SentenceTransformer | None = None
_embedder_cpu: SentenceTransformer | None = None
_reranker_gpu: CrossEncoder | None = None
_reranker_cpu_torch: CrossEncoder | None = None
_last_gpu_used = 0.0
_last_cpu_embed_used = 0.0


def _query_gpu_vram() -> tuple[int | None, str | None]:
    """Query free VRAM (MiB) and GPU name via nvidia-smi without initializing a CUDA context."""
    global _vram_cache
    now = time.monotonic()
    if now - _vram_cache[0] < VRAM_CACHE_SECONDS:
        return _vram_cache[1], _vram_cache[2]
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.free,name",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=2.0,
            text=True,
        ).strip()
        first_line = out.splitlines()[0]
        free_str, name = first_line.split(",", 1)
        free_mib = int(float(free_str.strip()))
        gpu_name = name.strip()
        _vram_cache = (now, free_mib, gpu_name)
        return free_mib, gpu_name
    except Exception:
        _vram_cache = (now, None, None)
        return None, None


def _invalidate_vram_cache() -> None:
    global _vram_cache, _activity_cache
    _vram_cache = (0.0, None, None)
    _activity_cache = (0.0, None, ())


def _query_gpu_activity() -> tuple[int | None, tuple[str, ...]]:
    """Query GPU utilization %% and compute app names without allocating CUDA memory."""
    global _activity_cache
    now = time.monotonic()
    if now - _activity_cache[0] < VRAM_CACHE_SECONDS:
        return _activity_cache[1], _activity_cache[2]

    util_pct: int | None = None
    procs: list[str] = []
    try:
        util_out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=2.0,
            text=True,
        ).strip()
        if util_out:
            util_pct = int(float(util_out.splitlines()[0].strip()))
    except Exception:
        util_pct = None

    try:
        proc_out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=process_name",
                "--format=csv,noheader",
            ],
            stderr=subprocess.DEVNULL,
            timeout=2.0,
            text=True,
        ).strip()
        for line in proc_out.splitlines():
            clean = line.strip()
            if clean and clean.lower() not in {"[not supported]", "no running processes found"}:
                procs.append(clean)
    except Exception:
        procs = []

    _activity_cache = (now, util_pct, tuple(procs))
    return _activity_cache[1], _activity_cache[2]


def _has_enough_vram(min_mib: int = MIN_FREE_VRAM_MIB) -> bool:
    free_mib, _ = _query_gpu_vram()
    return free_mib is not None and free_mib >= min_mib


def _gpu_is_clear(min_mib: int = MIN_FREE_VRAM_MIB) -> tuple[bool, str]:
    """Return whether CUDA execution is clear given VRAM headroom, GPU util, and active render jobs."""
    if not _has_enough_vram(min_mib):
        return False, "insufficient_vram"
    util_pct, procs = _query_gpu_activity()
    if util_pct is not None and util_pct > MAX_GPU_UTIL_PCT:
        return False, f"gpu_util_{util_pct}_pct"
    for proc in procs:
        lowered = proc.lower()
        if any(pat in lowered for pat in BUSY_PROCESS_PATTERNS):
            return False, f"busy_process:{proc}"
    return True, "ok"


def _unload_gpu_models_locked() -> None:
    global _embedder_gpu, _reranker_gpu
    had_gpu = (_embedder_gpu is not None) or (_reranker_gpu is not None)
    _embedder_gpu = None
    _reranker_gpu = None
    if had_gpu:
        gc.collect()
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        _invalidate_vram_cache()


class OnnxCpuReranker:
    """Thread-safe single-session ONNX INT8 CPU reranker with parallel mini-batch execution."""

    def __init__(self, onnx_path: str, model_name: str, workers: int, intra_threads: int) -> None:
        import onnxruntime as ort
        from transformers import AutoTokenizer

        t0 = time.perf_counter()
        self.onnx_path = onnx_path
        self.workers = max(1, workers)
        self.intra_threads = max(1, intra_threads)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        so = ort.SessionOptions()
        so.intra_op_num_threads = self.intra_threads
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.enable_cpu_mem_arena = True
        so.enable_mem_pattern = True
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")

        self.session = ort.InferenceSession(
            onnx_path,
            sess_options=so,
            providers=["CPUExecutionProvider"],
        )
        self.executor = ThreadPoolExecutor(max_workers=self.workers)

        # Warm up once on a tiny dummy pair so first real request has zero JIT/arena delay
        dummy = self.tokenizer(
            [("warmup", "warmup")],
            padding=True,
            truncation=True,
            max_length=32,
            return_tensors="np",
        )
        self.session.run(
            None,
            {
                "input_ids": dummy["input_ids"],
                "attention_mask": dummy["attention_mask"],
            },
        )
        log.info(
            "Loaded ONNX INT8 CPU reranker (%s) workers=%d intra=%d in %.0f ms",
            onnx_path,
            self.workers,
            self.intra_threads,
            (time.perf_counter() - t0) * 1000,
        )

    def predict(self, query: str, documents: list[str]) -> list[float]:
        n = len(documents)
        if n == 0:
            return []
        order = sorted(range(n), key=lambda i: len(documents[i]))
        num_chunks = min(self.workers, n)
        chunks = [
            order[(i * n) // num_chunks : ((i + 1) * n) // num_chunks]
            for i in range(num_chunks)
        ]
        chunks = [c for c in chunks if c]

        # Tokenize on main thread to avoid Rust tokenizer thread-pool contention with ORT
        encoded_chunks = [
            (
                c,
                self.tokenizer(
                    [(query, documents[i]) for i in c],
                    padding=True,
                    truncation=True,
                    max_length=RERANK_MAX_LENGTH,
                    return_tensors="np",
                ),
            )
            for c in chunks
        ]

        def _infer(item: tuple[list[int], dict[str, Any]]) -> list[tuple[int, float]]:
            idxs, enc = item
            logits = self.session.run(
                None,
                {
                    "input_ids": enc["input_ids"],
                    "attention_mask": enc["attention_mask"],
                },
            )[0].reshape(-1)
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits.astype(np.float64), -60.0, 60.0)))
            return [(idx, float(p)) for idx, p in zip(idxs, probs)]

        scores = [0.0] * n
        if len(encoded_chunks) == 1:
            for idx, score in _infer(encoded_chunks[0]):
                scores[idx] = score
        else:
            for part in self.executor.map(_infer, encoded_chunks):
                for idx, score in part:
                    scores[idx] = score
        return scores


_reranker_cpu_onnx: OnnxCpuReranker | None = None
_reranker_cpu_lock = threading.Lock()


def _init_cpu_onnx_reranker() -> OnnxCpuReranker | None:
    global _reranker_cpu_onnx
    if _reranker_cpu_onnx is not None:
        return _reranker_cpu_onnx
    with _reranker_cpu_lock:
        if _reranker_cpu_onnx is not None:
            return _reranker_cpu_onnx
        if os.path.isfile(ONNX_RERANK_PATH):
            try:
                _reranker_cpu_onnx = OnnxCpuReranker(
                    ONNX_RERANK_PATH,
                    RERANK_MODEL,
                    CPU_RERANK_WORKERS,
                    CPU_RERANK_INTRA_THREADS,
                )
            except Exception as exc:
                log.warning("Failed to initialize ONNX INT8 CPU reranker: %s", exc)
                _reranker_cpu_onnx = None
        return _reranker_cpu_onnx


def _get_reranker_cpu_torch_locked() -> CrossEncoder:
    global _reranker_cpu_torch
    if _reranker_cpu_torch is None:
        log.info("Loading PyTorch CPU CrossEncoder fallback: %s", RERANK_MODEL)
        _reranker_cpu_torch = CrossEncoder(RERANK_MODEL, device="cpu")
    return _reranker_cpu_torch


def _get_reranker_gpu_locked() -> CrossEncoder:
    global _reranker_gpu, _last_gpu_used
    if _reranker_gpu is None:
        log.info("Loading CUDA FP16 CrossEncoder: %s", RERANK_MODEL)
        _reranker_gpu = CrossEncoder(
            RERANK_MODEL,
            device="cuda",
            automodel_args={"torch_dtype": torch.float16},
            max_length=RERANK_MAX_LENGTH,
        )
        _invalidate_vram_cache()
    _last_gpu_used = time.monotonic()
    return _reranker_gpu


def _get_embedder_gpu_locked() -> SentenceTransformer:
    global _embedder_gpu, _last_gpu_used
    if _embedder_gpu is None:
        log.info("Loading CUDA FP16 SentenceTransformer: %s", EMBED_MODEL)
        _embedder_gpu = SentenceTransformer(
            EMBED_MODEL,
            device="cuda",
            model_kwargs={"torch_dtype": torch.float16},
        )
        _invalidate_vram_cache()
    _last_gpu_used = time.monotonic()
    return _embedder_gpu


def _get_embedder_cpu_locked() -> SentenceTransformer:
    global _embedder_cpu, _last_cpu_embed_used
    if _embedder_cpu is None:
        log.info("Loading CPU SentenceTransformer fallback: %s", EMBED_MODEL)
        _embedder_cpu = SentenceTransformer(EMBED_MODEL, device="cpu")
    _last_cpu_embed_used = time.monotonic()
    return _embedder_cpu


def _unload_if_idle() -> None:
    global _embedder_cpu
    while True:
        time.sleep(30)
        now = time.monotonic()
        with _lock:
            if (_embedder_gpu is not None or _reranker_gpu is not None) and (
                now - _last_gpu_used
            ) >= IDLE_UNLOAD_SECONDS:
                log.info("Auto-unloading idle GPU models after %ds", IDLE_UNLOAD_SECONDS)
                _unload_gpu_models_locked()
            if _embedder_cpu is not None and (now - _last_cpu_embed_used) >= IDLE_UNLOAD_SECONDS:
                log.info("Auto-unloading idle CPU embedder after %ds", IDLE_UNLOAD_SECONDS)
                _embedder_cpu = None
                gc.collect()


_ACTIVE_TOKEN = resolve_auth_token()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _ACTIVE_TOKEN
    _ACTIVE_TOKEN = resolve_auth_token()
    discovery_path = Path(DISCOVERY_FILE) if DISCOVERY_FILE else None
    if discovery_path is not None:
        write_discovery_file(
            discovery_path,
            host=DISCOVERY_HOST,
            port=DISCOVERY_PORT,
            token=_ACTIVE_TOKEN,
        )
    # Preload resident ONNX INT8 CPU reranker so CPU fallback has zero cold-start penalty
    _init_cpu_onnx_reranker()
    threading.Thread(target=_unload_if_idle, daemon=True).start()
    try:
        yield
    finally:
        if discovery_path is not None:
            remove_discovery_file(discovery_path, expected_pid=os.getpid())


app = FastAPI(title="Personal GPU RAG Embedding & Reranker", lifespan=lifespan)

if hasattr(app, "middleware"):
    from fastapi.responses import JSONResponse

    @app.middleware("http")
    async def _bearer_auth_middleware(request, call_next):
        if request.url.path != "/health" and _ACTIVE_TOKEN:
            if not is_bearer_authorized(request.headers.get("authorization"), _ACTIVE_TOKEN):
                return JSONResponse(status_code=401, content={"error": "unauthorized"})
        return await call_next(request)


class EmbedRequest(BaseModel):
    input: str | list[str]
    model: str = EMBED_MODEL
    force_device: str | None = None


class RerankRequest(BaseModel):
    query: str
    documents: list[str]
    top_n: int | None = None
    model: str = RERANK_MODEL
    force_device: str | None = None


@app.get("/health")
def health() -> dict[str, Any]:
    free_mib, gpu_name = _query_gpu_vram()
    util_pct, procs = _query_gpu_activity()
    gpu_clear, gate_reason = _gpu_is_clear(MIN_FREE_VRAM_MIB)
    gpu_ready = gpu_clear
    return {
        "status": "ok",
        "device": "cuda" if gpu_ready else "cpu",
        "gpu": gpu_name,
        "free_vram_mib": free_mib,
        "min_free_vram_mib": MIN_FREE_VRAM_MIB,
        "gpu_util_pct": util_pct,
        "max_gpu_util_pct": MAX_GPU_UTIL_PCT,
        "busy_processes": list(procs),
        "gpu_gate_reason": gate_reason,
        "embed_model": EMBED_MODEL,
        "rerank_model": RERANK_MODEL,
        "embed_loaded": _embedder_gpu is not None,
        "embed_cpu_loaded": _embedder_cpu is not None,
        "rerank_loaded": _reranker_gpu is not None,
        "rerank_cpu_ready": _reranker_cpu_onnx is not None,
        "rerank_cpu_backend": "onnx-int8" if _reranker_cpu_onnx is not None else "torch-cpu",
        "idle_unload_seconds": IDLE_UNLOAD_SECONDS,
        "auth_enabled": bool(_ACTIVE_TOKEN),
    }


@app.post("/v1/embeddings")
def embeddings(req: EmbedRequest) -> dict[str, Any]:
    texts = [req.input] if isinstance(req.input, str) else req.input
    device_used = "cpu"
    with _lock:
        gpu_clear = False
        gate_reason = "forced_cpu"
        if req.force_device != "cpu":
            gpu_clear, gate_reason = _gpu_is_clear(MIN_FREE_VRAM_MIB)
            if not gpu_clear and (_embedder_gpu is not None or _reranker_gpu is not None):
                log.info("GPU contended (%s); offloading warm GPU models and falling back to CPU", gate_reason)
                _unload_gpu_models_locked()
        if gpu_clear:
            try:
                model = _get_embedder_gpu_locked()
                vecs = model.encode(
                    texts,
                    normalize_embeddings=True,
                    batch_size=32,
                    show_progress_bar=False,
                )
                device_used = "cuda"
            except (torch.OutOfMemoryError, RuntimeError) as exc:
                log.warning("CUDA embedding failed (%s); falling back to CPU", exc)
                _unload_gpu_models_locked()
                model = _get_embedder_cpu_locked()
                vecs = model.encode(
                    texts,
                    normalize_embeddings=True,
                    batch_size=16,
                    show_progress_bar=False,
                )
        else:
            model = _get_embedder_cpu_locked()
            vecs = model.encode(
                texts,
                normalize_embeddings=True,
                batch_size=16,
                show_progress_bar=False,
            )
    data = [
        {"object": "embedding", "index": i, "embedding": v.tolist()}
        for i, v in enumerate(vecs)
    ]
    return {"object": "list", "model": EMBED_MODEL, "device": device_used, "data": data}


def _rerank_cpu(query: str, documents: list[str]) -> tuple[list[float], str]:
    onnx_engine = _init_cpu_onnx_reranker()
    if onnx_engine is not None:
        return onnx_engine.predict(query, documents), "onnx-int8"
    with _lock:
        model = _get_reranker_cpu_torch_locked()
        raw = model.predict(
            [(query, d) for d in documents],
            batch_size=16,
            show_progress_bar=False,
            activation_fn=torch.nn.Sigmoid(),
        )
    return [float(s) for s in raw], "torch-cpu"


@app.post("/v1/rerank")
def rerank(req: RerankRequest) -> dict[str, Any]:
    if not req.documents:
        return {"model": RERANK_MODEL, "device": "none", "results": []}

    scores: list[float] | None = None
    device_used = "cpu"
    backend = "onnx-int8"

    if req.force_device != "cpu":
        with _lock:
            gpu_clear, gate_reason = _gpu_is_clear(MIN_FREE_VRAM_MIB)
            if gpu_clear:
                try:
                    model = _get_reranker_gpu_locked()
                    raw = model.predict(
                        [(req.query, doc) for doc in req.documents],
                        batch_size=32,
                        show_progress_bar=False,
                        activation_fn=torch.nn.Sigmoid(),
                    )
                    scores = [float(s) for s in raw]
                    device_used = "cuda"
                    backend = "torch-fp16"
                except (torch.OutOfMemoryError, RuntimeError) as exc:
                    log.warning("CUDA rerank failed (%s); falling back to CPU", exc)
                    _unload_gpu_models_locked()
            elif _embedder_gpu is not None or _reranker_gpu is not None:
                log.info("GPU contended (%s); offloading warm GPU models and falling back to CPU", gate_reason)
                _unload_gpu_models_locked()

    if scores is None:
        scores, backend = _rerank_cpu(req.query, req.documents)
        device_used = "cpu"

    items = [
        {"index": i, "relevance_score": (0.0 if math.isnan(s) else float(s))}
        for i, s in enumerate(scores)
    ]
    items.sort(key=lambda x: x["relevance_score"], reverse=True)
    if req.top_n is not None and req.top_n > 0:
        items = items[: req.top_n]
    return {
        "model": RERANK_MODEL,
        "device": device_used,
        "backend": backend,
        "results": items,
    }


@app.post("/unload")
def unload() -> dict[str, str]:
    global _embedder_cpu, _reranker_cpu_torch
    with _lock:
        _unload_gpu_models_locked()
        _embedder_cpu = None
        _reranker_cpu_torch = None
        gc.collect()
    return {"status": "unloaded"}
