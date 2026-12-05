"""Command-line interface for Roshi's Model Manager MCP (`roshi-models`)."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from .client import ModelManagerClient, integration_snippets
from .config import load_config
from .daemon import (
    install_os_autostart,
    is_daemon_running,
    remove_os_autostart,
    run_daemon_foreground,
    start_daemon_background,
    stop_daemon_background,
)


def _out(data: Any) -> None:
    print(json.dumps(data, indent=2, default=str))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="roshi-models", description="Roshi's Model Manager CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("doctor", help="Inspect GPUs, VRAM, runners, and catalog health")
    p_scan = sub.add_parser("scan", help="Scan existing local caches and ~/RoshiModels/")
    p_scan.add_argument("--sha256", action="store_true", help="Compute full SHA-256 for all discovered models")
    p_scan.add_argument("--extra-dir", action="append", default=None)

    p_find = sub.add_parser("find-task", help="Find running, installed, or recommended local models for a task")
    p_find.add_argument("task")
    p_find.add_argument("--runner", default=None)
    p_find.add_argument("--max-vram", type=int, default=None)

    p_srch = sub.add_parser("search", help="Search local + curated + HuggingFace Hub models that fit this machine's hardware")
    p_srch.add_argument("need", help="Describe the specific need (e.g. 'fast python coding', 'hallucination eval', 'ambient music')")
    p_srch.add_argument("--modality", default=None)
    p_srch.add_argument("--offline", action="store_true", help="Search local + curated catalog only")
    p_srch.add_argument("--include-incompatible", action="store_true", help="Include models that exceed current hardware")
    p_srch.add_argument("--max-vram", type=int, default=None)
    p_srch.add_argument("--limit", type=int, default=12)

    p_ens = sub.add_parser("ensure-task", help="Reuse or start the best local model for a task")
    p_ens.add_argument("task")
    p_ens.add_argument("--owner", default="cli")
    p_ens.add_argument("--strategy", default="check", choices=["check", "evict", "offload", "queue", "force"])
    p_ens.add_argument("--no-start", action="store_true")

    sub.add_parser("status", help="Live GPU VRAM, managed instances, external processes, leases, and queue")
    sub.add_parser("runners", help="List all runner adapters and install status")

    p_ir = sub.add_parser("install-runner", help="Install a runner adapter (dry-run by default; pass --execute)")
    p_ir.add_argument("runner_id")
    p_ir.add_argument("--execute", action="store_true")
    p_ir.add_argument("--source", action="store_true", help="Build from source via CMake")

    p_models = sub.add_parser("models", help="List indexed models")
    p_models.add_argument("--modality", default=None)
    p_models.add_argument("--runner", default=None)
    p_models.add_argument("--query", default=None)

    p_pull = sub.add_parser("pull", help="Pull a model into ~/RoshiModels/ (dry-run unless --execute)")
    p_pull.add_argument("source_uri", help="hf://org/repo:file, ollama://name:tag, or https://...")
    p_pull.add_argument("--modality", default=None)
    p_pull.add_argument("--filename", default=None)
    p_pull.add_argument("--execute", action="store_true")

    p_quant = sub.add_parser("quantize", help="Quantize a local GGUF/ONNX model (dry-run unless --execute)")
    p_quant.add_argument("model_id")
    p_quant.add_argument("--quant", default="Q4_K_M")
    p_quant.add_argument("--execute", action="store_true")

    p_dedup = sub.add_parser("dedup", help="Find & deduplicate identical model files (dry-run unless --execute)")
    p_dedup.add_argument("--action", default="hardlink", choices=["hardlink", "symlink", "delete_duplicate"])
    p_dedup.add_argument("--execute", action="store_true")

    p_start = sub.add_parser("start", help="Start a local model")
    p_start.add_argument("model_id")
    p_start.add_argument("--runner", default=None)
    p_start.add_argument("--profile", default=None)
    p_start.add_argument("--port", type=int, default=None)
    p_start.add_argument("--owner", default="cli")
    p_start.add_argument("--strategy", default="check", choices=["check", "evict", "offload", "queue", "force"])

    p_stop = sub.add_parser("stop", help="Stop a managed model instance")
    p_stop.add_argument("instance_id")
    p_stop.add_argument("--force", action="store_true")

    p_logs = sub.add_parser("logs", help="Tail logs for a managed instance")
    p_logs.add_argument("instance_id")
    p_logs.add_argument("--lines", type=int, default=80)

    p_plan = sub.add_parser("memory-plan", help="Propose collaborative VRAM plan for a model")
    p_plan.add_argument("model_id")

    p_d = sub.add_parser("daemon", help="Control Supervisor Daemon")
    p_d.add_argument(
        "action",
        choices=["status", "start", "stop", "restart", "foreground", "install-autostart", "remove-autostart", "snippets"],
    )
    p_d.add_argument("--host", default=None)
    p_d.add_argument("--port", type=int, default=None)
    p_d.add_argument("--require-auth", action="store_true")

    args = parser.parse_args(argv)
    cfg = load_config()

    if args.cmd == "daemon":
        if args.action == "foreground":
            return run_daemon_foreground(host=args.host, port=args.port, require_auth=args.require_auth)
        if args.action == "start":
            _out(start_daemon_background(cfg))
            return 0
        if args.action == "stop":
            _out(stop_daemon_background(cfg))
            return 0
        if args.action == "restart":
            stop_daemon_background(cfg)
            _out(start_daemon_background(cfg))
            return 0
        if args.action == "status":
            up, info = is_daemon_running(cfg)
            _out({"running": up, "dashboard_url": cfg.daemon_base_url, **info})
            return 0
        if args.action == "install-autostart":
            _out(install_os_autostart(cfg))
            return 0
        if args.action == "remove-autostart":
            _out(remove_os_autostart())
            return 0
        if args.action == "snippets":
            _out(integration_snippets(cfg.daemon_base_url))
            return 0

    client = ModelManagerClient(cfg, auto_start=True)
    if args.cmd == "doctor":
        _out(client.get("/api/v1/doctor"))
    elif args.cmd == "scan":
        _out(client.post("/api/v1/scan", {"extra_dirs": args.extra_dir, "compute_full_sha256": args.sha256}, timeout=180.0))
    elif args.cmd == "find-task":
        _out(client.get("/api/v1/tasks/resolve", {"task": args.task, "runner": args.runner, "max_vram_mb": args.max_vram}))
    elif args.cmd == "search":
        _out(
            client.get(
                "/api/v1/models/search-compatible",
                {
                    "need": args.need,
                    "modality": args.modality,
                    "include_online": str(not args.offline).lower(),
                    "only_compatible": str(not args.include_incompatible).lower(),
                    "max_vram_mb": args.max_vram,
                    "limit": args.limit,
                },
            )
        )
    elif args.cmd == "ensure-task":
        _out(
            client.post(
                "/api/v1/tasks/ensure",
                {"task": args.task, "owner": args.owner, "strategy": args.strategy, "auto_start": not args.no_start},
            )
        )
    elif args.cmd == "status":
        _out(client.get("/api/v1/status"))
    elif args.cmd == "runners":
        _out(client.get("/api/v1/runners"))
    elif args.cmd == "install-runner":
        _out(
            client.post(
                "/api/v1/runners/install",
                {"runner_id": args.runner_id, "dry_run": not args.execute, "build_from_source": args.source},
                timeout=600.0,
            )
        )
    elif args.cmd == "models":
        _out(client.get("/api/v1/models", {"modality": args.modality, "runner": args.runner, "query": args.query}))
    elif args.cmd == "pull":
        _out(
            client.post(
                "/api/v1/models/pull",
                {"source_uri": args.source_uri, "modality": args.modality, "filename": args.filename, "dry_run": not args.execute},
                timeout=900.0,
            )
        )
    elif args.cmd == "quantize":
        _out(
            client.post(
                "/api/v1/models/quantize",
                {"model_id": args.model_id, "target_quant": args.quant, "dry_run": not args.execute},
                timeout=900.0,
            )
        )
    elif args.cmd == "dedup":
        _out(client.post("/api/v1/models/dedup", {"action": args.action, "dry_run": not args.execute}, timeout=180.0))
    elif args.cmd == "start":
        _out(
            client.post(
                "/api/v1/models/start",
                {
                    "model_id_or_name": args.model_id,
                    "runner_id": args.runner,
                    "profile_name": args.profile,
                    "port": args.port,
                    "owner": args.owner,
                    "strategy": args.strategy,
                },
            )
        )
    elif args.cmd == "stop":
        _out(client.post("/api/v1/models/stop", {"instance_id": args.instance_id, "force": args.force}))
    elif args.cmd == "logs":
        _out(client.get("/api/v1/models/logs", {"instance_id": args.instance_id, "lines": args.lines}))
    elif args.cmd == "memory-plan":
        _out(client.post("/api/v1/memory/plan", {"model_id": args.model_id}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
