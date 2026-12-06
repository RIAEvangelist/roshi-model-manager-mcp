"""Unit tests for Model Manager reliability fixes, py_worker inference endpoints, and runner selection."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path
from unittest.mock import patch

from model_manager_mcp.catalog import CURATED_CATALOG, find_models_for_task
from model_manager_mcp.config import ManagerConfig
from model_manager_mcp.db import ModelManagerDB
from model_manager_mcp.installer import _select_cudart_companion_asset, _select_github_release_asset
from model_manager_mcp.runners.adapters import WhisperCppAdapter
from model_manager_mcp.runners.py_worker import InferenceEngine


class ModelManagerFixesTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.cfg = ManagerConfig(
            vault_dir=self.tmp / "vault",
            state_dir=self.tmp / "state",
            cache_dir=self.tmp / "cache",
        )
        self.db = ModelManagerDB(self.cfg.db_path)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_empty_ollama_not_reported_as_running_external_service(self) -> None:
        # Insert an idle ollama external process with zero Ollama models pulled
        self.db.replace_external_processes(
            [
                {
                    "pid": 99999,
                    "process_name": "ollama.exe",
                    "cmdline": "",
                    "vram_mb": 0,
                    "ram_mb": 45,
                    "gpu_index": None,
                    "detected_kind": "ollama",
                    "endpoint_url": "http://127.0.0.1:11434",
                    "owner_hint": "ollama",
                    "metadata": {},
                }
            ]
        )

        class _FakeResp:
            status_code = 200

            def json(self):
                return {"models": []}

        with patch("model_manager_mcp.catalog.httpx.Client.get", return_value=_FakeResp()):
            res = find_models_for_task(self.db, task="decision", vram_total_mb=24000, vram_free_mb=24000)
        self.assertEqual(res["availability"], "not_installed")
        self.assertEqual(res["running_external_matches"], [])

    def test_curated_catalog_includes_2026_models(self) -> None:
        ids = {c["curated_id"] for c in CURATED_CATALOG}
        self.assertIn("qwen35-9b-instruct-gguf", ids)
        self.assertIn("gemma-4-12b-it-gguf", ids)
        self.assertIn("gemma-4-26b-a4b-it-gguf", ids)
        self.assertIn("qwen35-4b-decision-gguf", ids)
        self.assertIn("qwen3-reranker-4b-gguf", ids)
        self.assertIn("deberta-v3-small-nli-onnx", ids)

    def test_llama_cpp_asset_and_cudart_selection(self) -> None:
        assets = [
            {"name": "cudart-llama-bin-win-cuda-12.4-x64.zip", "browser_download_url": "https://example/c124"},
            {"name": "cudart-llama-bin-win-cuda-13.5-arm64.zip", "browser_download_url": "https://example/c135arm"},
            {"name": "cudart-llama-bin-win-cuda-13.5-x64.zip", "browser_download_url": "https://example/c135x64"},
            {"name": "llama-b13024-bin-win-cuda-12.4-x64.zip", "browser_download_url": "https://example/l124"},
            {"name": "llama-b13024-bin-win-cuda-13.5-arm64.zip", "browser_download_url": "https://example/l135arm"},
            {"name": "llama-b13024-bin-win-cuda-13.5-x64.zip", "browser_download_url": "https://example/l135x64"},
        ]
        chosen = _select_github_release_asset(assets, has_nvidia=True, os_name="Windows", arch="AMD64")
        self.assertIsNotNone(chosen)
        self.assertEqual(chosen["name"], "llama-b13024-bin-win-cuda-13.5-x64.zip")

        cudart = _select_cudart_companion_asset(assets, chosen["name"])
        self.assertIsNotNone(cudart)
        self.assertEqual(cudart["name"], "cudart-llama-bin-win-cuda-13.5-x64.zip")

    def test_whisper_windows_does_not_match_main_cpl(self) -> None:
        adapter = WhisperCppAdapter(self.cfg)
        if sys.platform == "win32":
            det = adapter.detect()
            bp = str(det.get("binary_path") or "").lower()
            self.assertFalse(bp.endswith("main.cpl"))

    def test_py_worker_classify_and_rerank_math(self) -> None:
        eng = InferenceEngine("onnxruntime", str(self.tmp), "decision", device="cpu")
        eng.id2label = {0: "entailment", 1: "neutral", 2: "contradiction"}

        with patch.object(eng, "_score_pairs_logits", return_value=[[3.0, 0.1, -2.0], [-2.5, 0.2, 2.5]]):
            res = eng.classify_pairs([("a", "b"), ("c", "d")])
        self.assertEqual(len(res), 2)
        self.assertGreater(res[0]["score"], 0.95)
        self.assertEqual(res[0]["label"], "entailment")
        self.assertLess(res[1]["score"], 0.05)
        self.assertEqual(res[1]["label"], "contradiction")

        with patch.object(eng, "_score_pairs_logits", return_value=[[-1.0], [2.5]]):
            ranked = eng.rerank("query", ["doc low", "doc high"], top_n=2)
        self.assertEqual(ranked[0]["index"], 1)
        self.assertGreater(ranked[0]["relevance_score"], 0.9)
        self.assertLess(ranked[1]["relevance_score"], 0.4)


if __name__ == "__main__":
    unittest.main()
