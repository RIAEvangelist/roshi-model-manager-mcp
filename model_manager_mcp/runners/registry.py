"""Registry for discovering built-in and custom runner adapters."""

from __future__ import annotations

import json
from typing import Any

from ..config import ManagerConfig
from ..db import ModelManagerDB
from .adapters import BUILTIN_ADAPTER_CLASSES, CustomJsonRunnerAdapter
from .base import RunnerAdapter


class RunnerRegistry:
    def __init__(self, cfg: ManagerConfig, db: ModelManagerDB | None = None) -> None:
        self.cfg = cfg
        self.db = db
        self._adapters: dict[str, RunnerAdapter] = {}
        self.reload()

    def reload(self) -> None:
        self._adapters.clear()
        for cls in BUILTIN_ADAPTER_CLASSES:
            adapter = cls(self.cfg)
            self._adapters[adapter.runner_id] = adapter
        if self.cfg.custom_runners_dir.exists():
            for jf in sorted(self.cfg.custom_runners_dir.glob("*.json")):
                try:
                    spec = json.loads(jf.read_text(encoding="utf-8"))
                    if isinstance(spec, dict) and spec.get("runner_id"):
                        adapter = CustomJsonRunnerAdapter(self.cfg, spec)
                        self._adapters[adapter.runner_id] = adapter
                except Exception:
                    continue

    def get(self, runner_id: str) -> RunnerAdapter | None:
        return self._adapters.get(runner_id)

    def ids(self) -> list[str]:
        return list(self._adapters.keys())

    def detect_all(self, persist: bool = True) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for adapter in self._adapters.values():
            try:
                info = adapter.detect()
            except Exception as exc:
                info = adapter.status_dict(installed=False, extra_caps={"detect_error": str(exc)})
            if persist and self.db is not None:
                self.db.upsert_runner(info)
            results.append(info)
        return results
