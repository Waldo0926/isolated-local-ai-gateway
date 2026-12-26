import importlib.util
import json
import math
import os
import stat
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock


class _FakeArray:
    def __init__(self, values: list[float]) -> None:
        self._values = [float(v) for v in values]

    def reshape(self, _shape: int) -> "_FakeArray":
        return self

    def astype(self, _dtype: object) -> "_FakeArray":
        return self

    def tolist(self) -> list[float]:
        return list(self._values)

    def __iter__(self):
        return iter(self._values)

    def __neg__(self) -> "_FakeArray":
        return _FakeArray([-v for v in self._values])

    def __radd__(self, other: float) -> "_FakeArray":
        return _FakeArray([other + v for v in self._values])

    def __rtruediv__(self, other: float) -> "_FakeArray":
        return _FakeArray([other / v for v in self._values])


def _make_stub_modules() -> dict[str, types.ModuleType]:
    np_mod = types.ModuleType("numpy")
    np_mod.float64 = float
    np_mod.clip = lambda arr, lo, hi: _FakeArray([max(lo, min(hi, v)) for v in arr])
    np_mod.exp = lambda arr: _FakeArray([math.exp(v) for v in arr])

    torch_mod = types.ModuleType("torch")

    class FakeOOM(RuntimeError):
        pass

    torch_mod.OutOfMemoryError = FakeOOM
    torch_mod.float16 = "float16"
    torch_mod.cuda = types.SimpleNamespace(
        is_available=mock.MagicMock(return_value=True),
        empty_cache=mock.MagicMock(),
    )
    torch_mod.nn = types.SimpleNamespace(Sigmoid=mock.MagicMock(return_value="sigmoid"))

    fastapi_mod = types.ModuleType("fastapi")

    class FakeFastAPI:
        def __init__(self, *args, **kwargs) -> None:
            self.routes: dict[str, object] = {}

        def get(self, path: str):
            def decorator(fn):
                self.routes[f"GET {path}"] = fn
                return fn

            return decorator

        def post(self, path: str):
            def decorator(fn):
                self.routes[f"POST {path}"] = fn
                return fn

            return decorator

    fastapi_mod.FastAPI = FakeFastAPI

    pydantic_mod = types.ModuleType("pydantic")

    class FakeBaseModel:
        def __init__(self, **kwargs) -> None:
            for name, default in self.__class__.__dict__.items():
                if name.startswith("_") or callable(default):
                    continue
                setattr(self, name, default)
            for key, value in kwargs.items():
                setattr(self, key, value)

    pydantic_mod.BaseModel = FakeBaseModel

    st_mod = types.ModuleType("sentence_transformers")
    st_mod.CrossEncoder = mock.MagicMock()
    st_mod.SentenceTransformer = mock.MagicMock()

    return {
        "numpy": np_mod,
        "torch": torch_mod,
        "fastapi": fastapi_mod,
        "pydantic": pydantic_mod,
        "sentence_transformers": st_mod,
    }


def _load_rag_module():
    module_path = Path(__file__).resolve().parents[1] / "services" / "rag_gpu_server.py"
    stubs = _make_stub_modules()
    with mock.patch.dict(sys.modules, stubs):
        spec = importlib.util.spec_from_file_location("_rag_gpu_server_under_test", module_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod, stubs


class TestRagGpuServer(unittest.TestCase):
    def setUp(self) -> None:
        self.mod, self.stubs = _load_rag_module()
        self.mod._invalidate_vram_cache()
        self.mod._embedder_gpu = None
        self.mod._embedder_cpu = None
        self.mod._reranker_gpu = None
        self.mod._reranker_cpu_torch = None
        self.mod._reranker_cpu_onnx = None

    def test_query_gpu_vram_parses_and_caches_nvidia_smi(self) -> None:
        with mock.patch.object(
            self.mod.subprocess,
            "check_output",
            return_value="14320, NVIDIA RTX 4000 Ada Generation\n",
        ) as run_smi:
            free1, name1 = self.mod._query_gpu_vram()
            free2, name2 = self.mod._query_gpu_vram()

        self.assertEqual(free1, 14320)
        self.assertEqual(name1, "NVIDIA RTX 4000 Ada Generation")
        self.assertEqual((free2, name2), (14320, "NVIDIA RTX 4000 Ada Generation"))
        self.assertEqual(run_smi.call_count, 1)

        self.mod._invalidate_vram_cache()
        with mock.patch.object(
            self.mod.subprocess,
            "check_output",
            side_effect=FileNotFoundError("nvidia-smi not found"),
        ):
            self.assertEqual(self.mod._query_gpu_vram(), (None, None))
            self.assertFalse(self.mod._has_enough_vram())

    def test_health_switches_between_cuda_and_cpu_by_vram_threshold(self) -> None:
        with mock.patch.object(self.mod, "_query_gpu_vram", return_value=(6000, "RTX 4000 Ada")):
            res_cuda = self.mod.health()
        self.assertEqual(res_cuda["device"], "cuda")
        self.assertEqual(res_cuda["free_vram_mib"], 6000)
        self.assertEqual(res_cuda["rerank_cpu_backend"], "torch-cpu")

        self.mod._reranker_cpu_onnx = object()
        with mock.patch.object(self.mod, "_query_gpu_vram", return_value=(1200, "RTX 4000 Ada")):
            res_cpu = self.mod.health()
        self.assertEqual(res_cpu["device"], "cpu")
        self.assertEqual(res_cpu["rerank_cpu_backend"], "onnx-int8")
        self.assertTrue(res_cpu["rerank_cpu_ready"])

    def test_embeddings_uses_cuda_when_vram_sufficient(self) -> None:
        fake_gpu = mock.MagicMock()
        fake_gpu.encode.return_value = [_FakeArray([0.1, 0.9])]
        with (
            mock.patch.object(self.mod, "_has_enough_vram", return_value=True),
            mock.patch.object(self.mod, "_get_embedder_gpu_locked", return_value=fake_gpu),
        ):
            res = self.mod.embeddings(self.mod.EmbedRequest(input="census date"))

        self.assertEqual(res["device"], "cuda")
        self.assertEqual(len(res["data"]), 1)
        self.assertEqual(res["data"][0]["embedding"], [0.1, 0.9])
        fake_gpu.encode.assert_called_once()

    def test_embeddings_falls_back_to_cpu_on_cuda_oom(self) -> None:
        oom_cls = self.stubs["torch"].OutOfMemoryError
        fake_gpu = mock.MagicMock()
        fake_gpu.encode.side_effect = oom_cls("CUDA out of memory")
        fake_cpu = mock.MagicMock()
        fake_cpu.encode.return_value = [_FakeArray([0.5, 0.5]), _FakeArray([0.2, 0.8])]

        with (
            mock.patch.object(self.mod, "_has_enough_vram", return_value=True),
            mock.patch.object(self.mod, "_get_embedder_gpu_locked", return_value=fake_gpu),
            mock.patch.object(self.mod, "_get_embedder_cpu_locked", return_value=fake_cpu),
            mock.patch.object(self.mod, "_unload_gpu_models_locked") as unload_gpu,
        ):
            res = self.mod.embeddings(self.mod.EmbedRequest(input=["doc a", "doc b"]))

        self.assertEqual(res["device"], "cpu")
        self.assertEqual(len(res["data"]), 2)
        unload_gpu.assert_called_once()
        fake_cpu.encode.assert_called_once()

    def test_rerank_empty_documents_short_circuits(self) -> None:
        res = self.mod.rerank(self.mod.RerankRequest(query="q", documents=[]))
        self.assertEqual(res["device"], "none")
        self.assertEqual(res["results"], [])

    def test_rerank_routes_to_onnx_cpu_when_vram_busy_and_sorts_top_n(self) -> None:
        fake_onnx = mock.MagicMock()
        fake_onnx.predict.return_value = [0.15, float("nan"), 0.92, 0.64]
        self.mod._reranker_cpu_onnx = fake_onnx

        with mock.patch.object(self.mod, "_has_enough_vram", return_value=False):
            res = self.mod.rerank(
                self.mod.RerankRequest(
                    query="visa renewal",
                    documents=["d0", "d1", "d2", "d3"],
                    top_n=2,
                )
            )

        self.assertEqual(res["device"], "cpu")
        self.assertEqual(res["backend"], "onnx-int8")
        self.assertEqual(
            res["results"],
            [
                {"index": 2, "relevance_score": 0.92},
                {"index": 3, "relevance_score": 0.64},
            ],
        )

    def test_rerank_cuda_oom_falls_back_to_torch_cpu(self) -> None:
        oom_cls = self.stubs["torch"].OutOfMemoryError
        fake_gpu = mock.MagicMock()
        fake_gpu.predict.side_effect = oom_cls("CUDA OOM")
        fake_cpu_torch = mock.MagicMock()
        fake_cpu_torch.predict.return_value = [0.2, 0.85]

        with (
            mock.patch.object(self.mod, "_has_enough_vram", return_value=True),
            mock.patch.object(self.mod, "_get_reranker_gpu_locked", return_value=fake_gpu),
            mock.patch.object(self.mod, "_init_cpu_onnx_reranker", return_value=None),
            mock.patch.object(self.mod, "_get_reranker_cpu_torch_locked", return_value=fake_cpu_torch),
            mock.patch.object(self.mod, "_unload_gpu_models_locked") as unload_gpu,
        ):
            res = self.mod.rerank(
                self.mod.RerankRequest(query="exam", documents=["a", "b"])
            )

        self.assertEqual(res["device"], "cpu")
        self.assertEqual(res["backend"], "torch-cpu")
        self.assertEqual(res["results"][0]["index"], 1)
        unload_gpu.assert_called_once()

    def test_unload_clears_cached_models_and_empties_cuda_cache(self) -> None:
        self.mod._embedder_gpu = object()
        self.mod._reranker_gpu = object()
        self.mod._embedder_cpu = object()
        self.mod._reranker_cpu_torch = object()

        res = self.mod.unload()
        self.assertEqual(res, {"status": "unloaded"})
        self.assertIsNone(self.mod._embedder_gpu)
        self.assertIsNone(self.mod._reranker_gpu)
        self.assertIsNone(self.mod._embedder_cpu)
        self.assertIsNone(self.mod._reranker_cpu_torch)
        self.stubs["torch"].cuda.empty_cache.assert_called_once()

    def test_onnx_cpu_reranker_predict_preserves_original_index_order(self) -> None:
        reranker = object.__new__(self.mod.OnnxCpuReranker)
        reranker.workers = 2

        class _SyncExecutor:
            def map(self, fn, items):
                return [fn(item) for item in items]

        reranker.executor = _SyncExecutor()

        def fake_tokenizer(pairs, **_kwargs):
            lengths = [len(doc) for _q, doc in pairs]
            return {"input_ids": lengths, "attention_mask": lengths}

        def fake_session_run(_out, feed):
            # Return distinct logits tied to document length, including extreme values
            logits = [-100.0 if n == 1 else (100.0 if n == 5 else 0.0) for n in feed["input_ids"]]
            return [_FakeArray(logits)]

        reranker.tokenizer = fake_tokenizer
        reranker.session = types.SimpleNamespace(run=fake_session_run)

        scores = reranker.predict("q", ["xxxxx", "x", "xxx"])
        self.assertEqual(len(scores), 3)
        self.assertGreater(scores[0], 0.99)
        self.assertLess(scores[1], 0.01)
        self.assertAlmostEqual(scores[2], 0.5, places=6)

    def test_auth_token_resolution_and_bearer_verification(self) -> None:
        self.assertEqual(self.mod.resolve_auth_token("", False), "")
        auto = self.mod.resolve_auth_token("", True)
        self.assertTrue(len(auto) >= 20)
        self.assertEqual(self.mod.resolve_auth_token("fixed-secret", True), "fixed-secret")

        self.assertTrue(self.mod.is_bearer_authorized(None, ""))
        self.assertFalse(self.mod.is_bearer_authorized(None, "secret-123"))
        self.assertFalse(self.mod.is_bearer_authorized("Basic abc", "secret-123"))
        self.assertFalse(self.mod.is_bearer_authorized("Bearer wrong", "secret-123"))
        self.assertTrue(self.mod.is_bearer_authorized("Bearer secret-123", "secret-123"))

        self.mod._ACTIVE_TOKEN = "secret-123"
        with mock.patch.object(self.mod, "_query_gpu_vram", return_value=(6000, "RTX 4000 Ada")):
            health_payload = self.mod.health()
        self.assertTrue(health_payload["auth_enabled"])
        self.assertNotIn("secret-123", json.dumps(health_payload))

    def test_discovery_file_permissions_pid_liveness_and_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            disc = Path(td) / "rag_server.json"
            self.mod.write_discovery_file(
                disc,
                host="127.0.0.1",
                port=11436,
                token="tok-abc",
                pid=os.getpid(),
            )
            mode = stat.S_IMODE(disc.stat().st_mode)
            self.assertEqual(mode, 0o600)

            loaded = self.mod.read_discovery_file(disc)
            self.assertEqual(loaded["host"], "127.0.0.1")
            self.assertEqual(loaded["port"], 11436)
            self.assertEqual(loaded["token"], "tok-abc")

            # Cleanup ignores another PID's file, removes own PID's file.
            self.assertFalse(self.mod.remove_discovery_file(disc, expected_pid=os.getpid() + 99999))
            self.assertTrue(disc.exists())
            self.assertTrue(self.mod.remove_discovery_file(disc, expected_pid=os.getpid()))
            self.assertFalse(disc.exists())

            # Dead PID is rejected rather than trusted blindly.
            self.mod.write_discovery_file(disc, host="127.0.0.1", port=11436, token="tok", pid=999999)
            with mock.patch.object(self.mod.os, "kill", side_effect=ProcessLookupError("no such process")):
                with self.assertRaises(RuntimeError):
                    self.mod.read_discovery_file(disc)

    def test_gpu_gate_blocks_cuda_during_heavy_render_even_with_vram(self) -> None:
        with (
            mock.patch.object(self.mod, "_query_gpu_vram", return_value=(12000, "RTX 4000 Ada")),
            mock.patch.object(self.mod, "_query_gpu_activity", return_value=(92, ("blender",))),
        ):
            clear, reason = self.mod._gpu_is_clear(2800)
            payload = self.mod.health()

        self.assertFalse(clear)
        self.assertIn("gpu_util_92_pct", reason)
        self.assertEqual(payload["device"], "cpu")
        self.assertEqual(payload["busy_processes"], ["blender"])

    def test_warm_embedder_offloads_and_falls_back_to_cpu_when_gpu_busy(self) -> None:
        fake_gpu = mock.MagicMock()
        fake_cpu = mock.MagicMock()
        fake_cpu.encode.return_value = [_FakeArray([0.3, 0.7])]
        self.mod._embedder_gpu = fake_gpu

        with (
            mock.patch.object(self.mod, "_query_gpu_vram", return_value=(12000, "RTX 4000 Ada")),
            mock.patch.object(self.mod, "_query_gpu_activity", return_value=(95, ("blender",))),
            mock.patch.object(self.mod, "_get_embedder_cpu_locked", return_value=fake_cpu),
        ):
            res = self.mod.embeddings(self.mod.EmbedRequest(input="hello"))

        self.assertEqual(res["device"], "cpu")
        self.assertIsNone(self.mod._embedder_gpu)
        fake_gpu.encode.assert_not_called()
        fake_cpu.encode.assert_called_once()

    def test_warm_reranker_offloads_and_falls_back_to_cpu_when_gpu_busy(self) -> None:
        fake_gpu = mock.MagicMock()
        fake_onnx = mock.MagicMock()
        fake_onnx.predict.return_value = [0.25, 0.9]
        self.mod._reranker_gpu = fake_gpu
        self.mod._reranker_cpu_onnx = fake_onnx

        with (
            mock.patch.object(self.mod, "_query_gpu_vram", return_value=(12000, "RTX 4000 Ada")),
            mock.patch.object(self.mod, "_query_gpu_activity", return_value=(40, ("/usr/bin/ffmpeg",))),
        ):
            health_payload = self.mod.health()
            res = self.mod.rerank(
                self.mod.RerankRequest(query="q", documents=["d0", "d1"])
            )

        self.assertEqual(health_payload["device"], "cpu")
        self.assertEqual(res["device"], "cpu")
        self.assertEqual(res["backend"], "onnx-int8")
        self.assertIsNone(self.mod._reranker_gpu)
        fake_gpu.predict.assert_not_called()
        fake_onnx.predict.assert_called_once()


if __name__ == "__main__":
    unittest.main()
