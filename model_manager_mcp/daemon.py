"""Always-on local Supervisor Daemon: Collaboration HTTP + SSE API, live dashboard, watchdog, and OS autostart."""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import platform
import subprocess
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import psutil

from .accounts import AccountStore
from .catalog import deduplicate_models, find_models_for_task, scan_system_models
from .config import CANONICAL_DAEMON_HOSTNAME, ManagerConfig, load_config
from .dashboard import DASHBOARD_HTML
from .db import ModelManagerDB
from .desktop_app import (
    SERVICE_WORKER_JS,
    build_manifest_json,
    dismiss_app_install_prompt,
    get_app_install_status,
    install_local_desktop_app,
    open_dashboard_window,
)
from .discovery import search_compatible_models
from .hardware import get_system_telemetry
from .hosting import (
    get_hosting_info,
    is_request_loopback,
    load_hosting_config,
    set_hosting_mode,
    verify_bearer_header,
)
from .installer import install_runner, pull_model, quantize_local_model, uninstall_runner
from .roshi_ecosystem import build_local_ssl_context
from .runners.registry import RunnerRegistry
from .supervisor import ModelSupervisor


class DaemonCore:
    """Shared state and service methods exposed by the Supervisor Daemon."""

    def __init__(self, cfg: ManagerConfig) -> None:
        self.cfg = cfg
        self.db = ModelManagerDB(cfg.db_path)
        self.registry = RunnerRegistry(cfg, self.db)
        self.supervisor = ModelSupervisor(cfg, self.db, self.registry)
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._watchdog_thread: threading.Thread | None = None
        self._activity_lock = threading.Lock()
        self._active_sse_clients: int = 0
        self._last_activity_ts: float = 0.0
        self._runners_cache: tuple[float, list[dict[str, Any]]] | None = None

    def touch_activity(self) -> None:
        with self._activity_lock:
            was_idle = self._is_idle_unlocked()
            self._last_activity_ts = time.monotonic()
        if was_idle:
            self._wake_event.set()

    def sse_client_enter(self) -> None:
        with self._activity_lock:
            self._active_sse_clients += 1
            self._last_activity_ts = time.monotonic()
        self._wake_event.set()

    def sse_client_exit(self) -> None:
        with self._activity_lock:
            self._active_sse_clients = max(0, self._active_sse_clients - 1)

    def _is_idle_unlocked(self, idle_after_sec: float = 30.0) -> bool:
        if self._active_sse_clients > 0:
            return False
        if self._last_activity_ts and (time.monotonic() - self._last_activity_ts) < idle_after_sec:
            return False
        return True

    def polling_mode(self) -> dict[str, Any]:
        with self._activity_lock:
            sse_count = self._active_sse_clients
            recent_api = bool(self._last_activity_ts and (time.monotonic() - self._last_activity_ts) < 30.0)
        has_work = self.supervisor.has_active_workload()
        active = bool(sse_count > 0 or recent_api or has_work)
        return {
            "mode": "active" if active else "idle",
            "active_sse_clients": sse_count,
            "recent_api_activity": recent_api,
            "active_workload": has_work,
        }

    def get_runners_cached(self, *, force: bool = False, ttl_sec: float = 120.0) -> list[dict[str, Any]]:
        now = time.monotonic()
        with self._activity_lock:
            if not force and self._runners_cache is not None and (now - self._runners_cache[0]) < ttl_sec:
                return list(self._runners_cache[1])
        runners = self.registry.detect_all(persist=True)
        with self._activity_lock:
            self._runners_cache = (time.monotonic(), list(runners))
        return runners

    def invalidate_runners_cache(self) -> None:
        with self._activity_lock:
            self._runners_cache = None

    def start_watchdog(
        self,
        active_interval_sec: float = 5.0,
        idle_interval_sec: float = 60.0,
        interval_sec: float | None = None,
    ) -> None:
        if interval_sec is not None:
            active_interval_sec = float(interval_sec)
        if self._watchdog_thread and self._watchdog_thread.is_alive():
            return
        _register_model_manager_autostart(self.cfg)

        def _loop() -> None:
            while not self._stop_event.is_set():
                try:
                    pm = self.polling_mode()
                    if pm["mode"] == "active":
                        self.supervisor.refresh_telemetry(force=False, max_age_sec=3.0)
                        wait_for = active_interval_sec
                    else:
                        wait_for = idle_interval_sec
                except Exception:
                    wait_for = active_interval_sec

                self._wake_event.clear()
                deadline = time.monotonic() + wait_for
                while not self._stop_event.is_set() and not self._wake_event.is_set():
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        break
                    self._wake_event.wait(min(rem, 1.0))

        self._watchdog_thread = threading.Thread(target=_loop, daemon=True, name="mm-watchdog")
        self._watchdog_thread.start()

    def stop_watchdog(self) -> None:
        self._stop_event.set()
        self._wake_event.set()

    def doctor(self) -> dict[str, Any]:
        telemetry = self.supervisor.refresh_telemetry()
        runners = self.registry.detect_all(persist=True)
        models = self.db.list_models(limit=1000)
        installed_runners = [r["runner_id"] for r in runners if r["installed"]]
        eco: dict[str, Any] = {}
        try:
            from .roshi_ecosystem import ecosystem_status

            eco = ecosystem_status(
                server_id="roshi-model-manager-mcp",
                name="Roshi's Model Manager MCP",
                blurb="100% local universal AI model manager, task resolver, deduplicator, and collaborative VRAM governor.",
                local_hostname="roshi.models.local",
                port=self.cfg.daemon_port,
                category="ai",
                avatar_preset="ai-shrine",
                health_url=f"{self.cfg.daemon_base_url}/api/v1/health",
                uses_local_models=False,
                preferred_siblings=("roshi-server-manager-mcp", "roshi-speech-mcp", "roshi-agent-board-mcp"),
            )
        except Exception:
            pass
        return {
            "status": "ok",
            "config": self.cfg.to_safe_dict(),
            "hosting": get_hosting_info(state_dir=self.cfg.state_dir, port=self.cfg.daemon_port),
            "accounts": AccountStore(state_dir=self.cfg.state_dir).accounts_summary(),
            "ecosystem": eco,
            "hardware": telemetry,
            "runners_installed_count": len(installed_runners),
            "runners_installed": installed_runners,
            "runners": runners,
            "indexed_models_count": len(models),
            "active_managed_instances": len(self.db.list_instances(active_only=True)),
            "active_leases": len(self.db.list_leases(purge_expired=True)),
            "vram_queue_depth": len(self.db.list_queue(active_only=True)),
        }


def build_http_server(core: DaemonCore, host: str | None = None, port: int | None = None, require_auth: bool = False) -> ThreadingHTTPServer:
    initial_hosting = load_hosting_config(core.cfg.state_dir)
    if host is not None:
        bind_host = host
    elif initial_hosting["mode"] == "intranet":
        bind_host = "0.0.0.0"
    else:
        bind_host = core.cfg.daemon_host
    bind_port = int(core.cfg.daemon_port if port is None else port)
    initial_token = core.cfg.daemon_token or initial_hosting.get("bearer_token") or ""
    effective_require_auth = bool(require_auth or initial_hosting["mode"] == "intranet")

    if bind_host not in ("127.0.0.1", "localhost", "::1") and not (effective_require_auth and initial_token):
        raise ValueError("Refusing to bind Supervisor Daemon to non-loopback address without --require-auth and ROSHI_MODEL_DAEMON_TOKEN.")

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _is_local_client(self) -> bool:
            peer_ip = self.client_address[0] if self.client_address else ""
            return is_request_loopback(peer_ip, self.headers)

        def _live_auth_state(self) -> tuple[bool, str, bool]:
            hcfg = load_hosting_config(core.cfg.state_dir)
            env_token = os.environ.get("ROSHI_MODEL_DAEMON_TOKEN", "").strip()
            live_token = env_token or str(hcfg.get("bearer_token") or "").strip() or str(core.cfg.daemon_token or "").strip()
            live_intranet = hcfg.get("mode") == "intranet"
            return (live_intranet, live_token, bool(env_token))

        def _check_auth(self, path: str = "") -> bool:
            clean_path = path or urllib.parse.urlparse(self.path).path
            if (
                clean_path in ("/", "/api/v1/health", "/manifest.webmanifest", "/sw.js")
                or clean_path.startswith("/assets/")
            ):
                return True
            is_local = self._is_local_client()
            live_intranet, live_token, has_env_token = self._live_auth_state()
            auth = self.headers.get("Authorization", "")

            if not is_local:
                if verify_bearer_header(auth, live_token):
                    return True
                self._send_json(401, {"status": "unauthorized", "error": "Missing or invalid Bearer token."})
                return False

            # Loopback client: allow local hosting & desktop-app control plane without token.
            if clean_path == "/api/v1/hosting" or clean_path.startswith("/api/v1/app/"):
                return True

            if has_env_token or (require_auth and not live_intranet):
                if verify_bearer_header(auth, live_token):
                    return True
                self._send_json(401, {"status": "unauthorized", "error": "Missing or invalid Bearer token."})
                return False

            if auth and live_token and not verify_bearer_header(auth, live_token):
                self._send_json(401, {"status": "unauthorized", "error": "Invalid Bearer token."})
                return False
            return True

        def _send_json(self, code: int, payload: dict[str, Any], *, close: bool = False) -> None:
            raw = json.dumps(payload, default=str).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            if close or code in (401, 403):
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length <= 0:
                return {}
            body = self.rfile.read(length)
            try:
                parsed = json.loads(body.decode("utf-8"))
                return parsed if isinstance(parsed, dict) else {}
            except Exception:
                return {}

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)
            if not self._check_auth(path):
                return

            if path == "/":
                html = DASHBOARD_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return

            if path == "/manifest.webmanifest":
                manifest = build_manifest_json(
                    app_name="Roshi's Model Manager",
                    short_name="Roshi Models",
                    description="100% local universal AI model manager, task resolver, deduplicator, and collaborative VRAM governor.",
                    canonical_url=f"https://{CANONICAL_DAEMON_HOSTNAME}/",
                )
                raw = json.dumps(manifest, indent=2).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/manifest+json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                self.wfile.write(raw)
                return

            if path == "/sw.js":
                raw = SERVICE_WORKER_JS.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/javascript; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Service-Worker-Allowed", "/")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                self.wfile.write(raw)
                return

            if path == "/api/v1/app/status":
                self._send_json(
                    200,
                    get_app_install_status(
                        app_name="Roshi's Model Manager",
                        short_name="Roshi Models",
                        canonical_hostname=CANONICAL_DAEMON_HOSTNAME,
                        state_dir=core.cfg.state_dir,
                    ),
                )
                return

            if path.startswith("/assets/"):
                assets_dir = (Path(__file__).resolve().parent.parent / "assets").resolve()
                target = (assets_dir / path[len("/assets/") :].lstrip("/")).resolve()
                if assets_dir in target.parents and target.exists() and target.is_file():
                    raw = target.read_bytes()
                    ctype, _ = mimetypes.guess_type(str(target))
                    self.send_response(200)
                    self.send_header("Content-Type", ctype or "application/octet-stream")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return

            if path == "/api/v1/health":
                pm = core.polling_mode()
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "pid": os.getpid(),
                        "dashboard_url": core.cfg.daemon_base_url,
                        "polling_mode": pm["mode"],
                        "active_sse_clients": pm["active_sse_clients"],
                    },
                )
                return

            if path == "/api/v1/hosting":
                want_reveal = qs.get("reveal_token", ["0"])[0].lower() in ("1", "true", "yes")
                include_token = bool(want_reveal and self._is_local_client())
                actual_port = self.server.server_address[1] if hasattr(self.server, "server_address") else bind_port
                self._send_json(
                    200,
                    get_hosting_info(
                        state_dir=core.cfg.state_dir,
                        port=int(actual_port or core.cfg.daemon_port),
                        include_token=include_token,
                        active_bind_host=bind_host,
                    ),
                )
                return

            if path == "/api/v1/events":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                core.sse_client_enter()
                try:
                    for _ in range(360):  # up to ~30 min per SSE connection before clean reconnect
                        snap = core.supervisor.get_running_status(max_age_sec=2.5)
                        msg = f"event: status\ndata: {json.dumps(snap, default=str)}\n\n".encode("utf-8")
                        self.wfile.write(msg)
                        self.wfile.flush()
                        if core._stop_event.wait(5.0):
                            break
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    core.sse_client_exit()
                return

            core.touch_activity()

            if path == "/api/v1/status":
                force = qs.get("force", ["0"])[0].lower() in ("1", "true", "yes")
                self._send_json(200, core.supervisor.get_running_status(max_age_sec=2.0, force=force))
                return

            if path == "/api/v1/doctor":
                self._send_json(200, core.doctor())
                return

            if path == "/api/v1/runners":
                force = qs.get("refresh", ["0"])[0].lower() in ("1", "true", "yes")
                self._send_json(200, {"status": "ok", "runners": core.get_runners_cached(force=force)})
                return

            if path == "/api/v1/models":
                models = core.db.list_models(
                    modality=qs.get("modality", [None])[0],
                    runner=qs.get("runner", [None])[0],
                    source=qs.get("source", [None])[0],
                    query=qs.get("query", [None])[0],
                )
                self._send_json(200, {"status": "ok", "count": len(models), "models": models})
                return

            if path == "/api/v1/profiles":
                self._send_json(200, {"status": "ok", "profiles": core.db.list_profiles()})
                return

            if path == "/api/v1/leases":
                self._send_json(200, {"status": "ok", "leases": core.db.list_leases(purge_expired=True)})
                return

            if path == "/api/v1/queue":
                self._send_json(200, {"status": "ok", "queue": core.db.list_queue(active_only=True)})
                return

            if path == "/api/v1/accounts":
                provider = qs.get("provider", [None])[0]
                summary = AccountStore(state_dir=core.cfg.state_dir).accounts_summary(provider=provider)
                self._send_json(200, {"status": "ok", **summary})
                return

            if path == "/api/v1/tasks/resolve":
                task = qs.get("task", ["llm"])[0]
                runner = qs.get("runner", [None])[0]
                max_vram = qs.get("max_vram_mb", [None])[0]
                tel = core.supervisor.refresh_telemetry()
                res = find_models_for_task(
                    core.db,
                    task=task,
                    vram_total_mb=tel.get("vram_total_mb", 0),
                    vram_free_mb=tel.get("vram_free_mb", 0),
                    preferred_runner=runner,
                    max_vram_mb=int(max_vram) if max_vram else None,
                )
                self._send_json(200, res)
                return

            if path == "/api/v1/models/search-compatible":
                need = qs.get("need", [""])[0]
                modality = qs.get("modality", [None])[0]
                include_online = qs.get("include_online", ["true"])[0].lower() not in ("0", "false", "no")
                only_compatible = qs.get("only_compatible", ["true"])[0].lower() not in ("0", "false", "no")
                prefer_installed = qs.get("prefer_installed_runners", ["false"])[0].lower() in ("1", "true", "yes")
                max_vram = qs.get("max_vram_mb", [None])[0]
                limit = int(qs.get("limit", ["15"])[0])
                account = qs.get("account", [None])[0]
                tel = core.supervisor.refresh_telemetry()
                res = search_compatible_models(
                    core.cfg,
                    core.db,
                    core.registry,
                    tel,
                    need=need,
                    modality=modality,
                    include_online=include_online,
                    only_compatible=only_compatible,
                    prefer_installed_runners=prefer_installed,
                    max_vram_mb=int(max_vram) if max_vram else None,
                    limit=limit,
                    account=account,
                )
                self._send_json(200, res)
                return

            if path == "/api/v1/models/logs":
                iid = qs.get("instance_id", [""])[0]
                lines = int(qs.get("lines", ["80"])[0])
                self._send_json(200, core.supervisor.get_logs(iid, lines=lines))
                return

            self._send_json(404, {"status": "not_found", "path": path})

        def do_POST(self) -> None:
            path = urllib.parse.urlparse(self.path).path
            if path in ("/api/v1/app/install", "/api/v1/app/dismiss-install", "/api/v1/app/open"):
                if not self._is_local_client():
                    self._send_json(
                        403,
                        {
                            "status": "forbidden",
                            "error": "Desktop app endpoints are strictly loopback-only (local host machine only).",
                        },
                    )
                    return
            if not self._check_auth(path):
                return
            body = self._read_json()

            try:
                if path == "/api/v1/app/install":
                    actual_port = self.server.server_address[1] if hasattr(self.server, "server_address") else bind_port
                    logo_path = Path(__file__).resolve().parent.parent / "assets" / "logo.png"
                    res = install_local_desktop_app(
                        app_name="Roshi's Model Manager",
                        short_name="Roshi Models",
                        canonical_hostname=CANONICAL_DAEMON_HOSTNAME,
                        port=int(actual_port or core.cfg.daemon_port),
                        logo_path=logo_path if logo_path.exists() else None,
                        state_dir=core.cfg.state_dir,
                        create_desktop_shortcut=bool(body.get("create_desktop_shortcut", True)),
                    )
                    self._send_json(200 if res.get("installed") else 500, res)
                    return

                if path == "/api/v1/app/dismiss-install":
                    self._send_json(200, dismiss_app_install_prompt(core.cfg.state_dir))
                    return

                if path == "/api/v1/app/open":
                    actual_port = self.server.server_address[1] if hasattr(self.server, "server_address") else bind_port
                    res = open_dashboard_window(
                        app_name="Roshi's Model Manager",
                        short_name="Roshi Models",
                        canonical_hostname=CANONICAL_DAEMON_HOSTNAME,
                        port=int(actual_port or core.cfg.daemon_port),
                        state_dir=core.cfg.state_dir,
                        start_path=str(body.get("start_path") or "/"),
                        prefer_installed=bool(body.get("prefer_installed", True)),
                        allow_daemon_delegation=False,
                    )
                    self._send_json(200, res)
                    return

                if path == "/api/v1/hosting":
                    try:
                        info = set_hosting_mode(
                            mode=body.get("mode"),
                            require_auth=bool(body.get("require_auth", True)),
                            rotate_token=bool(body.get("rotate_token", False)),
                            state_dir=core.cfg.state_dir,
                            cfg=core.cfg,
                        )
                    except ValueError as exc:
                        self._send_json(400, {"status": "error", "error": str(exc)})
                        return
                    info["active_bind_host"] = bind_host
                    info["restart_required"] = bind_host != info["bind_host"]
                    self._send_json(200, info)
                    return

                if path == "/api/v1/scan":
                    res = scan_system_models(
                        core.cfg,
                        core.db,
                        extra_dirs=body.get("extra_dirs"),
                        compute_full_sha256=bool(body.get("compute_full_sha256", False)),
                        prune_missing=bool(body.get("prune_missing", True)),
                    )
                    self._send_json(200, res)
                    return

                if path == "/api/v1/tasks/ensure":
                    res = core.supervisor.ensure_task_model(**body)
                    self._send_json(200, res)
                    return

                if path == "/api/v1/models/start":
                    res = core.supervisor.start_model(**body)
                    self._send_json(200, res)
                    return

                if path == "/api/v1/models/stop":
                    res = core.supervisor.stop_model(
                        instance_id=str(body.get("instance_id", "")),
                        reason=str(body.get("reason", "api_requested")),
                        force=bool(body.get("force", False)),
                    )
                    self._send_json(200, res)
                    return

                if path == "/api/v1/models/restart":
                    iid = str(body.get("instance_id", ""))
                    inst = core.db.get_instance(iid)
                    if not inst:
                        self._send_json(404, {"status": "error", "error": f"Instance '{iid}' not found."})
                        return
                    core.supervisor.stop_model(iid, reason="restarting")
                    res = core.supervisor.start_model(
                        model_id_or_name=inst["model_id"],
                        runner_id=inst["runner_id"],
                        profile_name=inst.get("profile_name"),
                        port=inst.get("port"),
                        pinned=bool(inst.get("pinned")),
                        idle_ttl_sec=inst.get("idle_ttl_sec"),
                        strategy=str(body.get("strategy", "check")),
                    )
                    self._send_json(200, res)
                    return

                if path == "/api/v1/models/pull":
                    res = pull_model(
                        core.cfg,
                        core.db,
                        source_uri=str(body.get("source_uri", "")),
                        modality=body.get("modality"),
                        filename=body.get("filename"),
                        dry_run=bool(body.get("dry_run", True)),
                        account=body.get("account"),
                    )
                    self._send_json(200, res)
                    return

                if path == "/api/v1/models/quantize":
                    res = quantize_local_model(
                        core.cfg,
                        core.db,
                        core.registry,
                        model_id=str(body.get("model_id", "")),
                        target_quant=str(body.get("target_quant", "Q4_K_M")),
                        dry_run=bool(body.get("dry_run", True)),
                    )
                    self._send_json(200, res)
                    return

                if path == "/api/v1/models/dedup":
                    res = deduplicate_models(
                        core.db,
                        action=str(body.get("action", "hardlink")),
                        dry_run=bool(body.get("dry_run", True)),
                        target_sha256=body.get("target_sha256"),
                    )
                    self._send_json(200, res)
                    return

                if path == "/api/v1/models/tag":
                    updated = core.db.update_model_tags(
                        model_id=str(body.get("model_id", "")),
                        modality=body.get("modality"),
                        add_tags=body.get("add_tags"),
                        remove_tags=body.get("remove_tags"),
                        quality_tier=body.get("quality_tier"),
                        notes=body.get("notes"),
                    )
                    self._send_json(200, {"status": "ok" if updated else "not_found", "model": updated})
                    return

                if path == "/api/v1/models/remove":
                    mid = str(body.get("model_id", ""))
                    dry_run = bool(body.get("dry_run", True))
                    delete_file = bool(body.get("delete_file", False))
                    m = core.db.get_model(mid)
                    if not m:
                        self._send_json(404, {"status": "not_found", "model_id": mid})
                        return
                    if dry_run:
                        self._send_json(
                            200,
                            {
                                "status": "dry_run",
                                "model": m,
                                "delete_file": delete_file,
                                "warning": "Set dry_run=False after confirmation to remove from catalog (and disk if delete_file=True).",
                            },
                        )
                        return
                    file_deleted = False
                    if delete_file and Path(m["file_path"]).exists() and Path(m["file_path"]).is_file():
                        Path(m["file_path"]).unlink()
                        file_deleted = True
                    core.db.delete_model(m["model_id"])
                    core.db.add_event("model_removed", f"Removed {m['display_name']} (file_deleted={file_deleted}).", {"model_id": m["model_id"]})
                    self._send_json(200, {"status": "removed", "model_id": m["model_id"], "file_deleted": file_deleted})
                    return

                if path == "/api/v1/runners/install":
                    res = install_runner(
                        core.cfg,
                        core.db,
                        core.registry,
                        runner_id=str(body.get("runner_id", "")),
                        dry_run=bool(body.get("dry_run", True)),
                        build_from_source=bool(body.get("build_from_source", False)),
                        cuda_arch=body.get("cuda_arch"),
                    )
                    core.invalidate_runners_cache()
                    self._send_json(200, res)
                    return

                if path == "/api/v1/runners/uninstall":
                    res = uninstall_runner(
                        core.cfg,
                        core.db,
                        core.registry,
                        runner_id=str(body.get("runner_id", "")),
                        dry_run=bool(body.get("dry_run", True)),
                    )
                    core.invalidate_runners_cache()
                    self._send_json(200, res)
                    return

                if path == "/api/v1/runners/custom/add":
                    res = core.registry.add_custom_runner(body)
                    core.invalidate_runners_cache()
                    core.db.add_event("runner_added", f"Added custom runner adapter '{res['runner_id']}'.", res)
                    self._send_json(200, res)
                    return

                if path == "/api/v1/runners/custom/remove":
                    rid = str(body.get("runner_id", ""))
                    res = core.registry.remove_custom_runner(rid)
                    core.invalidate_runners_cache()
                    if res.get("status") == "removed":
                        core.db.add_event("runner_removed", f"Removed custom runner adapter '{rid}'.", res)
                    self._send_json(200, res)
                    return

                if path == "/api/v1/profiles":
                    action = str(body.get("action", "save"))
                    if action == "delete":
                        ok = core.db.delete_profile(str(body.get("profile_name", "")))
                        self._send_json(200, {"status": "deleted" if ok else "not_found"})
                    else:
                        prof = core.db.upsert_profile(body)
                        self._send_json(200, {"status": "saved", "profile": prof})
                    return

                if path == "/api/v1/memory/plan":
                    res = core.supervisor.propose_memory_plan(
                        model_id_or_name=str(body.get("model_id", "")),
                        requested_vram_mb=body.get("requested_vram_mb"),
                    )
                    self._send_json(200, res)
                    return

                if path == "/api/v1/leases":
                    action = str(body.get("action", "acquire"))
                    if action == "renew":
                        r = core.db.renew_lease(str(body.get("lease_id", "")), int(body.get("ttl_sec", 1800)))
                        self._send_json(200, {"status": "ok" if r else "not_found", "lease": r})
                    elif action == "release":
                        ok = core.db.release_lease(str(body.get("lease_id", "")))
                        self._send_json(200, {"status": "released" if ok else "not_found"})
                    elif action in ("pin", "unpin"):
                        ok = core.db.set_instance_pinned(str(body.get("instance_id", "")), action == "pin")
                        self._send_json(200, {"status": "ok" if ok else "not_found"})
                    else:
                        lease = core.db.create_lease(
                            owner=str(body.get("owner", "agent")),
                            instance_id=body.get("instance_id"),
                            model_id=body.get("model_id"),
                            purpose=str(body.get("purpose", "")),
                            priority=int(body.get("priority", 50)),
                            pinned=bool(body.get("pinned", False)),
                            ttl_sec=body.get("ttl_sec", core.cfg.default_idle_ttl_sec),
                        )
                        self._send_json(200, {"status": "acquired", "lease": lease})
                    return

                if path == "/api/v1/queue":
                    action = str(body.get("action", "enqueue"))
                    if action == "cancel":
                        ok = core.db.update_queue_status(str(body.get("queue_id", "")), "cancelled")
                        self._send_json(200, {"status": "cancelled" if ok else "not_found"})
                    else:
                        q = core.db.enqueue_vram_request(
                            requester=str(body.get("requester", "agent")),
                            required_vram_mb=int(body.get("required_vram_mb", 2048)),
                            task=body.get("task"),
                            model_id=body.get("model_id"),
                            runner_id=body.get("runner_id"),
                            priority=int(body.get("priority", 50)),
                            strategy_prefs=body.get("strategy_prefs"),
                            notes=str(body.get("notes", "")),
                        )
                        self._send_json(200, {"status": "queued", "queue_item": q})
                    return

                if path == "/api/v1/external/register":
                    reg = core.supervisor.register_external_model(
                        owner=str(body.get("owner", "sibling_mcp")),
                        model_name=str(body.get("model_name", "unknown")),
                        modality=str(body.get("modality", "llm")),
                        pid=body.get("pid"),
                        endpoint_url=body.get("endpoint_url"),
                        vram_mb=int(body.get("vram_mb", 0)),
                        ram_mb=int(body.get("ram_mb", 0)),
                    )
                    self._send_json(200, {"status": "registered", "registration": reg})
                    return

                if path == "/api/v1/external/stop":
                    res = core.supervisor.approve_external_stop(
                        pid=int(body.get("pid", 0)),
                        dry_run=bool(body.get("dry_run", True)),
                        actor=str(body.get("actor", "user")),
                        include_children=bool(body.get("include_children", True)),
                    )
                    if res.get("status") == "stopped":
                        time.sleep(0.25)
                        core.supervisor.refresh_telemetry(force=True)
                    self._send_json(200, res)
                    return

                if path == "/api/v1/vram/reclaim":
                    res = core.supervisor.reclaim_vram(
                        unload_managed=bool(body.get("unload_managed", True)),
                        unload_ollama=bool(body.get("unload_ollama", True)),
                        stop_pids=[int(x) for x in (body.get("stop_pids") or [])],
                        reset_gpu_pids=[int(x) for x in (body.get("reset_gpu_pids") or [])],
                        dry_run=bool(body.get("dry_run", True)),
                        actor=str(body.get("actor", "user")),
                    )
                    self._send_json(200, res)
                    return

                if path == "/api/v1/accounts":
                    store = AccountStore(state_dir=core.cfg.state_dir)
                    action = str(body.get("action", "list")).strip().lower()
                    provider = body.get("provider")
                    target_alias = body.get("alias") or body.get("account")
                    if action == "list":
                        self._send_json(200, {"status": "ok", **store.accounts_summary(provider=provider)})
                        return
                    if action in ("upsert", "add"):
                        labels = body.get("labels")
                        if labels is None and body.get("label"):
                            labels = [str(body["label"])]
                        acc = store.upsert_account(
                            alias=str(target_alias or ""),
                            provider=str(provider or "huggingface"),
                            token=body.get("token"),
                            token_env=body.get("token_env"),
                            username=str(body.get("username") or ""),
                            labels=labels,
                            base_url=str(body.get("base_url") or ""),
                            make_default=bool(body.get("make_default", False)),
                        )
                        self._send_json(200, {"status": "saved", "account": acc})
                        return
                    if action in ("set_default", "default"):
                        acc = store.set_default_account(str(target_alias or ""), provider=provider)
                        self._send_json(200, {"status": "ok", "account": acc})
                        return
                    if action in ("add_label", "label"):
                        acc = store.add_label(str(target_alias or ""), str(body.get("label") or ""), provider=provider)
                        self._send_json(200, {"status": "ok", "account": acc})
                        return
                    if action in ("remove_label", "unlabel"):
                        acc = store.remove_label(str(target_alias or ""), str(body.get("label") or ""), provider=provider)
                        self._send_json(200, {"status": "ok", "account": acc})
                        return
                    if action in ("remove", "delete"):
                        acc = store.remove_account(str(target_alias or ""), provider=provider)
                        self._send_json(200, {"status": "removed", "account": acc})
                        return
                    self._send_json(400, {"status": "error", "error": f"Unknown accounts action '{action}'."})
                    return

                self._send_json(404, {"status": "not_found", "path": path})
            except Exception as exc:
                self._send_json(500, {"status": "error", "error": str(exc)})

    from .hosting import CANONICAL_HOSTNAME as _LAN_CANON_HOST
    from .lan_share import wrap_handler_with_lan_share

    def _lan_state(_h: Any) -> dict[str, Any]:
        hc = load_hosting_config(core.cfg.state_dir)
        tok = str(core.cfg.daemon_token or hc.get("bearer_token") or "").strip()
        return {
            "intranet_enabled": str(hc.get("mode") or "local_only") == "intranet" or bind_host in ("0.0.0.0", "::"),
            "require_auth": bool(hc.get("require_auth", True)),
            "bearer_token": tok,
            "port": int(bind_port),
        }

    wrapped_handler = wrap_handler_with_lan_share(
        Handler,
        service_name="Roshi's Model Manager",
        local_hostname=_LAN_CANON_HOST,
        get_state_fn=_lan_state,
    )
    from .lan_share import bind_http_server_with_fallback

    server, actual_port, fell_back = bind_http_server_with_fallback(
        ThreadingHTTPServer, bind_host, bind_port, wrapped_handler
    )
    if fell_back and actual_port > 0:
        core.cfg.daemon_port = actual_port
    server.daemon_threads = True
    return server


def is_daemon_running(cfg: ManagerConfig) -> tuple[bool, dict[str, Any]]:
    ssl_ctx = build_local_ssl_context()
    for base in cfg.candidate_daemon_urls():
        try:
            verify = ssl_ctx if base.startswith("https://") else True
            with httpx.Client(trust_env=False, verify=verify, timeout=1.0) as hc:
                r = hc.get(f"{base}/api/v1/health")
                if r.status_code == 200:
                    data = r.json()
                    if isinstance(data, dict):
                        data["dashboard_url"] = cfg.daemon_base_url
                    return (True, data)
        except Exception:
            continue
    return (False, {})


def _branded_daemon_launch() -> tuple[Path, dict[str, str], dict[str, str]]:
    from .process_identity import compact_launcher_env, ensure_branded_launcher

    repo_root = Path(__file__).resolve().parent.parent
    venv_dir = Path(sys.executable).resolve().parent.parent
    if not (venv_dir / "pyvenv.cfg").exists():
        cand = Path.home() / ".cache" / "roshi-model-manager-mcp" / "venv"
        if (cand / "pyvenv.cfg").exists():
            venv_dir = cand
    logo_png = repo_root / "assets" / "logo.png"
    exe, extra_env = ensure_branded_launcher(
        plugin_id="roshi-model-manager-mcp",
        display_name="Roshi's Model Manager MCP",
        venv_dir=venv_dir,
        logo_png_path=logo_png if logo_png.exists() else None,
    )
    sm_env = compact_launcher_env(repo_root, venv_dir)
    return (exe, extra_env, sm_env)


def _register_model_manager_autostart(cfg: ManagerConfig) -> None:
    try:
        from .roshi_ecosystem import register_async

        hcfg = load_hosting_config(cfg.state_dir)
        effective_host = "0.0.0.0" if hcfg["mode"] == "intranet" else cfg.daemon_host
        repo_root = Path(__file__).resolve().parent.parent
        exe, _extra_env, sm_env = _branded_daemon_launch()
        register_async(
            server_id="roshi-model-manager-mcp",
            name="Roshi's Model Manager MCP",
            blurb="100% local universal AI model manager, task resolver, deduplicator, and collaborative VRAM governor.",
            local_hostname="roshi.models.local",
            port=cfg.daemon_port,
            bind_host=effective_host,
            expected_exposure=hcfg["mode"],
            category="ai",
            avatar_preset="ai-shrine",
            health_url=f"{cfg.daemon_base_url}/api/v1/health",
            tags=["roshi-mcp", "twin", "core-boot"],
            managed=True,
            auto_start=True,
            auto_restart=True,
            command=str(exe),
            args=["-m", "model_manager_mcp.daemon", "--host", effective_host, "--port", str(cfg.daemon_port)],
            cwd=str(repo_root),
            env=sm_env,
        )
    except Exception:
        pass


def start_daemon_background(cfg: ManagerConfig, wait_sec: float = 6.0) -> dict[str, Any]:
    up, info = is_daemon_running(cfg)
    if up:
        _register_model_manager_autostart(cfg)
        return {**info, "status": "already_running", "dashboard_url": cfg.daemon_base_url}

    cfg.ensure_dirs()
    hcfg = load_hosting_config(cfg.state_dir)
    effective_host = "0.0.0.0" if hcfg["mode"] == "intranet" else cfg.daemon_host
    log_path = cfg.logs_dir / "daemon.log"
    launch_py = Path(sys.executable)
    env = dict(os.environ)
    try:
        branded_exe, extra_env, _sm_env = _branded_daemon_launch()
        if branded_exe.exists():
            launch_py = branded_exe
            env.update(extra_env)
    except Exception:
        pass
    cmd = [
        str(launch_py),
        "-m",
        "model_manager_mcp.daemon",
        "--host",
        effective_host,
        "--port",
        str(cfg.daemon_port),
    ]
    if effective_host not in ("127.0.0.1", "localhost", "::1") or hcfg["mode"] == "intranet":
        cmd.append("--require-auth")
    repo_root = str(Path(__file__).resolve().parent.parent)
    existing_pp = env.get("PYTHONPATH", "")
    if repo_root not in existing_pp:
        env["PYTHONPATH"] = repo_root + (os.pathsep + existing_pp if existing_pp else "")

    lf = log_path.open("ab")
    creationflags = 0
    if os.name == "nt":
        creationflags = (
            getattr(subprocess, "CREATE_NO_WINDOW", 0)
            | getattr(subprocess, "DETACHED_PROCESS", 0)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        )
    proc = subprocess.Popen(
        cmd,
        stdout=lf,
        stderr=subprocess.STDOUT,
        env=env,
        creationflags=creationflags,
        start_new_session=(os.name != "nt"),
    )
    lf.close()
    cfg.daemon_pid_path.write_text(str(proc.pid), encoding="utf-8")

    deadline = time.time() + wait_sec
    while time.time() < deadline:
        up, info = is_daemon_running(cfg)
        if up:
            return {**info, "status": "started", "dashboard_url": cfg.daemon_base_url}
        time.sleep(0.25)

    return {"status": "starting_or_failed", "pid": proc.pid, "log_path": str(log_path)}


def stop_daemon_background(cfg: ManagerConfig) -> dict[str, Any]:
    up, info = is_daemon_running(cfg)
    pid = info.get("pid")
    if not pid and cfg.daemon_pid_path.exists():
        try:
            pid = int(cfg.daemon_pid_path.read_text(encoding="utf-8").strip())
        except Exception:
            pid = None
    if pid and psutil.pid_exists(int(pid)):
        try:
            p = psutil.Process(int(pid))
            p.terminate()
            p.wait(timeout=4.0)
        except Exception:
            pass
    cfg.daemon_pid_path.unlink(missing_ok=True)
    return {"status": "stopped", "pid": pid}


def install_os_autostart(cfg: ManagerConfig, dry_run: bool = False) -> dict[str, Any]:
    """Install optional OS login auto-start (Windows Scheduled Task / Linux systemd / macOS launchd)."""
    repo_root = str(Path(__file__).resolve().parent.parent)
    os_name = platform.system().lower()
    if os_name == "windows":
        task_name = "RoshiModelManagerDaemon"
        tr = f'"{sys.executable}" -m model_manager_mcp.daemon --host {cfg.daemon_host} --port {cfg.daemon_port}'
        cmd = ["schtasks", "/Create", "/TN", task_name, "/SC", "ONLOGON", "/TR", tr, "/F"]
        if dry_run:
            return {"status": "dry_run", "os": "windows", "command": cmd}
        proc = subprocess.run(cmd, capture_output=True, text=True)
        return {"status": "installed" if proc.returncode == 0 else "error", "task_name": task_name, "stdout": proc.stdout, "stderr": proc.stderr}
    if os_name == "linux":
        unit_dir = Path.home() / ".config" / "systemd" / "user"
        unit_file = unit_dir / "roshi-model-manager.service"
        unit = (
            "[Unit]\nDescription=Roshi Model Manager Supervisor Daemon\nAfter=network.target\n\n"
            "[Service]\n"
            f"Environment=PYTHONPATH={repo_root}\n"
            f"ExecStart={sys.executable} -m model_manager_mcp.daemon --host {cfg.daemon_host} --port {cfg.daemon_port}\n"
            "Restart=on-failure\n\n[Install]\nWantedBy=default.target\n"
        )
        if dry_run:
            return {"status": "dry_run", "os": "linux", "unit_file": str(unit_file), "content": unit}
        unit_dir.mkdir(parents=True, exist_ok=True)
        unit_file.write_text(unit, encoding="utf-8")
        subprocess.run(["systemctl", "--user", "daemon-reload"], check=False)
        subprocess.run(["systemctl", "--user", "enable", "--now", "roshi-model-manager.service"], check=False)
        return {"status": "installed", "unit_file": str(unit_file)}
    if os_name == "darwin":
        plist_path = Path.home() / "Library" / "LaunchAgents" / "com.roshi.model-manager.plist"
        plist = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">\n'
            '<plist version="1.0"><dict>'
            "<key>Label</key><string>com.roshi.model-manager</string>"
            "<key>ProgramArguments</key><array>"
            f"<string>{sys.executable}</string><string>-m</string><string>model_manager_mcp.daemon</string>"
            f"<string>--host</string><string>{cfg.daemon_host}</string><string>--port</string><string>{cfg.daemon_port}</string>"
            "</array>"
            "<key>RunAtLoad</key><true/><key>KeepAlive</key><true/>"
            "</dict></plist>\n"
        )
        if dry_run:
            return {"status": "dry_run", "os": "darwin", "plist_path": str(plist_path)}
        plist_path.parent.mkdir(parents=True, exist_ok=True)
        plist_path.write_text(plist, encoding="utf-8")
        subprocess.run(["launchctl", "load", "-w", str(plist_path)], check=False)
        return {"status": "installed", "plist_path": str(plist_path)}
    return {"status": "unsupported_os", "os": os_name}


def remove_os_autostart() -> dict[str, Any]:
    os_name = platform.system().lower()
    if os_name == "windows":
        proc = subprocess.run(["schtasks", "/Delete", "/TN", "RoshiModelManagerDaemon", "/F"], capture_output=True, text=True)
        return {"status": "removed" if proc.returncode == 0 else "not_found", "stdout": proc.stdout, "stderr": proc.stderr}
    if os_name == "linux":
        subprocess.run(["systemctl", "--user", "disable", "--now", "roshi-model-manager.service"], check=False)
        unit_file = Path.home() / ".config" / "systemd" / "user" / "roshi-model-manager.service"
        unit_file.unlink(missing_ok=True)
        return {"status": "removed"}
    if os_name == "darwin":
        plist_path = Path.home() / "Library" / "LaunchAgents" / "com.roshi.model-manager.plist"
        subprocess.run(["launchctl", "unload", str(plist_path)], check=False)
        plist_path.unlink(missing_ok=True)
        return {"status": "removed"}
    return {"status": "unsupported_os", "os": os_name}


def run_daemon_foreground(host: str | None = None, port: int | None = None, require_auth: bool = False) -> int:
    try:
        from .process_identity import apply_current_process_identity

        apply_current_process_identity("roshi-model-manager-mcp", "Roshi's Model Manager MCP")
    except Exception:
        pass
    cfg = load_config()
    hcfg = load_hosting_config(cfg.state_dir)
    if host:
        cfg.daemon_host = host
    elif hcfg["mode"] == "intranet":
        cfg.daemon_host = "0.0.0.0"
    if port:
        cfg.daemon_port = port
    effective_require_auth = bool(require_auth or hcfg["mode"] == "intranet")
    core = DaemonCore(cfg)
    core.start_watchdog(interval_sec=5.0)
    srv = build_http_server(core, host=cfg.daemon_host, port=cfg.daemon_port, require_auth=effective_require_auth)
    cfg.daemon_pid_path.write_text(str(os.getpid()), encoding="utf-8")
    core.db.add_event("daemon_started", f"Supervisor Daemon listening on {cfg.daemon_base_url}", {"pid": os.getpid()})
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        core.stop_watchdog()
        srv.server_close()
        cfg.daemon_pid_path.unlink(missing_ok=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Roshi's Model Manager Supervisor Daemon")
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--require-auth", action="store_true")
    args = parser.parse_args()
    return run_daemon_foreground(host=args.host, port=args.port, require_auth=args.require_auth)


if __name__ == "__main__":
    raise SystemExit(main())
