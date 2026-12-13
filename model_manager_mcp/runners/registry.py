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
            info["is_custom"] = isinstance(adapter, CustomJsonRunnerAdapter)
            info["has_managed_files"] = bool(
                adapter.managed_bin_dir.exists() or adapter.managed_venv_dir.exists()
            )
            if persist and self.db is not None:
                self.db.upsert_runner(info)
            results.append(info)
        return results

    def add_custom_runner(self, spec: dict[str, Any]) -> dict[str, Any]:
        import re

        raw_id = str(spec.get("runner_id") or "").strip().lower()
        clean_id = re.sub(r"[^a-z0-9._-]+", "-", raw_id).strip("-")
        if not clean_id:
            raise ValueError("runner_id is required (letters, numbers, '-', '_', '.').")
        if clean_id in {cls(self.cfg).runner_id for cls in BUILTIN_ADAPTER_CLASSES}:
            raise ValueError(f"'{clean_id}' is a built-in runner ID. Choose a custom ID.")
        exe = str(spec.get("executable") or "").strip()
        if not exe:
            raise ValueError("executable path or command name is required.")

        modalities = spec.get("modalities") or ["llm"]
        if isinstance(modalities, str):
            modalities = [m.strip() for m in modalities.split(",") if m.strip()] or ["llm"]
        formats = spec.get("formats") or ["custom"]
        if isinstance(formats, str):
            formats = [f.strip() for f in formats.split(",") if f.strip()] or ["custom"]
        cmd_tpl = spec.get("command_template")
        if isinstance(cmd_tpl, str) and cmd_tpl.strip():
            cmd_tpl = [p for p in cmd_tpl.strip().split() if p]
        elif not isinstance(cmd_tpl, list) or not cmd_tpl:
            cmd_tpl = [exe, "{model_path}"]

        clean_spec = {
            "runner_id": clean_id,
            "display_name": str(spec.get("display_name") or clean_id).strip(),
            "executable": exe,
            "modalities": modalities,
            "formats": formats,
            "default_port": int(spec.get("default_port") or 8090),
            "command_template": cmd_tpl,
        }
        self.cfg.custom_runners_dir.mkdir(parents=True, exist_ok=True)
        target = self.cfg.custom_runners_dir / f"{clean_id}.json"
        target.write_text(json.dumps(clean_spec, indent=2), encoding="utf-8")
        self.reload()
        adapter = self.get(clean_id)
        info = adapter.detect() if adapter else clean_spec
        if isinstance(info, dict):
            info["is_custom"] = True
            info["has_managed_files"] = False
            if self.db is not None:
                self.db.upsert_runner(info)
        return {"status": "added", "runner_id": clean_id, "spec_path": str(target), "runner": info}

    def remove_custom_runner(self, runner_id: str) -> dict[str, Any]:
        clean_id = (runner_id or "").strip().lower()
        target = self.cfg.custom_runners_dir / f"{clean_id}.json"
        if not target.exists():
            return {"status": "not_found", "runner_id": clean_id, "error": f"Custom runner '{clean_id}' not found."}
        target.unlink(missing_ok=True)
        self.reload()
        return {"status": "removed", "runner_id": clean_id}
