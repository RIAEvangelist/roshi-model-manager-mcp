"""Auto-starting daemon client and sibling-MCP collaboration integration helpers."""

from __future__ import annotations

from typing import Any

import httpx

from .config import CANONICAL_DAEMON_URL, ManagerConfig, load_config
from .daemon import is_daemon_running, start_daemon_background
from .roshi_ecosystem import SPEECH_DAEMON_URL, build_local_ssl_context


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
        ssl_ctx = build_local_ssl_context()
        last_exc: Exception | None = None
        for base in self.cfg.candidate_daemon_urls():
            try:
                verify = ssl_ctx if base.startswith("https://") else True
                with httpx.Client(trust_env=False, verify=verify, timeout=timeout) as hc:
                    r = hc.get(
                        f"{base}{path}",
                        params=clean_params,
                        headers=self._headers(),
                    )
                    if r.status_code >= 500:
                        r.raise_for_status()
                    return r.json()
            except (httpx.HTTPError, OSError) as exc:
                last_exc = exc
        if last_exc:
            raise last_exc
        return {}

    def post(self, path: str, payload: dict[str, Any] | None = None, timeout: float = 120.0) -> dict[str, Any]:
        self.ensure_daemon()
        ssl_ctx = build_local_ssl_context()
        last_exc: Exception | None = None
        for base in self.cfg.candidate_daemon_urls():
            try:
                verify = ssl_ctx if base.startswith("https://") else True
                with httpx.Client(trust_env=False, verify=verify, timeout=timeout) as hc:
                    r = hc.post(
                        f"{base}{path}",
                        json=payload or {},
                        headers=self._headers(),
                    )
                    if r.status_code >= 500:
                        r.raise_for_status()
                    return r.json()
            except (httpx.HTTPError, OSError) as exc:
                last_exc = exc
        if last_exc:
            raise last_exc
        return {}


def integration_snippets(base_url: str = CANONICAL_DAEMON_URL) -> dict[str, str]:
    """Drop-in collaboration snippets for sibling Roshi MCPs and local scripts."""
    return {
        "register_sibling_model_python": (
            "import os, httpx\n"
            f"httpx.post('{base_url}/api/v1/external/register', json={{\n"
            "    'owner': 'roshi-speech-mcp',\n"
            "    'model_name': 'Qwen3-TTS-1.7B',\n"
            "    'modality': 'tts',\n"
            "    'pid': os.getpid(),\n"
            f"    'endpoint_url': '{SPEECH_DAEMON_URL}',\n"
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
