"""Auto-starting daemon client and sibling-MCP collaboration integration helpers."""

from __future__ import annotations

from typing import Any

import httpx

from .config import ManagerConfig, load_config
from .daemon import is_daemon_running, start_daemon_background


class ModelManagerClient:
    """Thin HTTP client talking to the always-on Supervisor Daemon (auto-starts if needed)."""

    def __init__(self, cfg: ManagerConfig | None = None, auto_start: bool = True) -> None:
        self.cfg = cfg or load_config()
        self.auto_start = auto_start

    def _headers(self) -> dict[str, str]:
        if self.cfg.daemon_token:
            return {"Authorization": f"Bearer {self.cfg.daemon_token}"}
        return {}

    def ensure_daemon(self) -> None:
        if not self.auto_start:
            return
        up, _ = is_daemon_running(self.cfg)
        if not up:
            start_daemon_background(self.cfg)

    def get(self, path: str, params: dict[str, Any] | None = None, timeout: float = 30.0) -> dict[str, Any]:
        self.ensure_daemon()
        clean_params = {k: v for k, v in (params or {}).items() if v is not None}
        with httpx.Client(trust_env=False, timeout=timeout) as hc:
            r = hc.get(
                f"{self.cfg.daemon_base_url}{path}",
                params=clean_params,
                headers=self._headers(),
            )
            return r.json()

    def post(self, path: str, payload: dict[str, Any] | None = None, timeout: float = 120.0) -> dict[str, Any]:
        self.ensure_daemon()
        with httpx.Client(trust_env=False, timeout=timeout) as hc:
            r = hc.post(
                f"{self.cfg.daemon_base_url}{path}",
                json=payload or {},
                headers=self._headers(),
            )
            return r.json()


def integration_snippets(base_url: str = "http://127.0.0.1:8780") -> dict[str, str]:
    """Drop-in collaboration snippets for sibling Roshi MCPs and local scripts."""
    return {
        "register_sibling_model_python": (
            "import os, httpx\n"
            f"httpx.post('{base_url}/api/v1/external/register', json={{\n"
            "    'owner': 'roshi-speech-mcp',\n"
            "    'model_name': 'Qwen3-TTS-1.7B',\n"
            "    'modality': 'tts',\n"
            "    'pid': os.getpid(),\n"
            "    'endpoint_url': 'http://127.0.0.1:8765',\n"
            "    'vram_mb': 5200,\n"
            "}, timeout=1.5)\n"
        ),
        "check_task_curl": f"curl '{base_url}/api/v1/tasks/resolve?task=decision'",
        "ensure_task_curl": (
            f"curl -X POST '{base_url}/api/v1/tasks/ensure' "
            "-H 'Content-Type: application/json' "
            "-d '{\"task\": \"decision\", \"owner\": \"my-script\", \"purpose\": \"rag-eval\"}'"
        ),
        "propose_memory_plan_curl": (
            f"curl -X POST '{base_url}/api/v1/memory/plan' "
            "-H 'Content-Type: application/json' "
            "-d '{\"model_id\": \"qwen25-14b\"}'"
        ),
    }
