"""On-demand GPU Embedding (BAAI/bge-m3) + Reranker (BAAI/bge-reranker-v2-m3) microservice.

Binds strictly to 127.0.0.1:11436. Loads models lazily onto CUDA (fp16) and automatically
unloads them after IDLE_UNLOAD_SECONDS (default 300s) so shared workstation VRAM returns to 0 GB.
"""
from __future__ import annotations

import gc
import os
import threading
import time
from typing import Any

import torch
from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import CrossEncoder, SentenceTransformer

EMBED_MODEL = os.environ.get("RAG_EMBED_MODEL", "BAAI/bge-m3")
RERANK_MODEL = os.environ.get("RAG_RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
IDLE_UNLOAD_SECONDS = int(os.environ.get("RAG_IDLE_UNLOAD_SECONDS", "300"))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

app = FastAPI(title="Personal GPU RAG Embedding & Reranker")
_lock = threading.Lock()
_embedder: SentenceTransformer | None = None
_reranker: CrossEncoder | None = None
_last_used = 0.0


def _touch() -> None:
    global _last_used
    _last_used = time.monotonic()


def _get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        kwargs: dict[str, Any] = {"device": DEVICE}
        if DEVICE == "cuda":
            kwargs["model_kwargs"] = {"torch_dtype": torch.float16}
        _embedder = SentenceTransformer(EMBED_MODEL, **kwargs)
    _touch()
    return _embedder


def _get_reranker() -> CrossEncoder:
    global _reranker
    if _reranker is None:
        kwargs: dict[str, Any] = {"device": DEVICE}
        if DEVICE == "cuda":
            kwargs["automodel_args"] = {"torch_dtype": torch.float16}
        _reranker = CrossEncoder(RERANK_MODEL, **kwargs)
    _touch()
    return _reranker


def _unload_if_idle() -> None:
    global _embedder, _reranker
    while True:
        time.sleep(30)
        with _lock:
            if (_embedder is not None or _reranker is not None) and (time.monotonic() - _last_used) >= IDLE_UNLOAD_SECONDS:
                _embedder = None
                _reranker = None
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()


threading.Thread(target=_unload_if_idle, daemon=True).start()


class EmbedRequest(BaseModel):
    input: str | list[str]
    model: str = EMBED_MODEL


class RerankRequest(BaseModel):
    query: str
    documents: list[str]
    top_n: int | None = None
    model: str = RERANK_MODEL


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "device": DEVICE,
        "gpu": torch.cuda.get_device_name(0) if DEVICE == "cuda" else None,
        "embed_model": EMBED_MODEL,
        "rerank_model": RERANK_MODEL,
        "embed_loaded": _embedder is not None,
        "rerank_loaded": _reranker is not None,
        "idle_unload_seconds": IDLE_UNLOAD_SECONDS,
    }


@app.post("/v1/embeddings")
def embeddings(req: EmbedRequest) -> dict[str, Any]:
    texts = [req.input] if isinstance(req.input, str) else req.input
    with _lock:
        model = _get_embedder()
        vecs = model.encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False)
    data = [{"object": "embedding", "index": i, "embedding": v.tolist()} for i, v in enumerate(vecs)]
    return {"object": "list", "model": EMBED_MODEL, "data": data}


@app.post("/v1/rerank")
def rerank(req: RerankRequest) -> dict[str, Any]:
    if not req.documents:
        return {"model": RERANK_MODEL, "results": []}
    pairs = [(req.query, doc) for doc in req.documents]
    with _lock:
        model = _get_reranker()
        scores = model.predict(pairs, batch_size=32, show_progress_bar=False)
    items = [
        {"index": i, "relevance_score": float(s)}
        for i, s in enumerate(scores)
    ]
    items.sort(key=lambda x: x["relevance_score"], reverse=True)
    if req.top_n is not None:
        items = items[: req.top_n]
    return {"model": RERANK_MODEL, "results": items}


@app.post("/unload")
def unload() -> dict[str, str]:
    global _embedder, _reranker
    with _lock:
        _embedder = None
        _reranker = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return {"status": "unloaded"}
