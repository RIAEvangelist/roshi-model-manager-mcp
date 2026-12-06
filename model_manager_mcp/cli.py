"""Command-line interface for Roshi's Model Manager MCP (`roshi-models`)."""

from __future__ import annotations

import argparse
import getpass
import json
import sys
from pathlib import Path
from typing import Any

from .accounts import AccountStore
from .client import ModelManagerClient, integration_snippets
from .config import CANONICAL_DAEMON_HOSTNAME, load_config
from .daemon import (
    install_os_autostart,
    is_daemon_running,
    remove_os_autostart,
    run_daemon_foreground,
    start_daemon_background,
    stop_daemon_background,
)
from .desktop_app import install_local_desktop_app, open_dashboard_window
from .hosting import get_hosting_info, set_hosting_mode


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
    p_srch.add_argument("--account", default=None, help="Stored account alias, username, or label for HF Hub auth")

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

    p_idr = sub.add_parser(
        "install-default-runners",
        help="Ensure core local runners (llama.cpp and onnxruntime) are installed (dry-run unless --execute)",
    )
    p_idr.add_argument("--execute", action="store_true")

    p_models = sub.add_parser("models", help="List indexed models")
    p_models.add_argument("--modality", default=None)
    p_models.add_argument("--runner", default=None)
    p_models.add_argument("--query", default=None)

    p_pull = sub.add_parser("pull", help="Pull a model into ~/RoshiModels/ (dry-run unless --execute)")
    p_pull.add_argument("source_uri", help="hf://org/repo:file, ollama://name:tag, or https://...")
    p_pull.add_argument("--modality", default=None)
    p_pull.add_argument("--filename", default=None)
    p_pull.add_argument("--account", default=None, help="Stored account alias, username, or label for Hugging Face auth")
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

    p_host = sub.add_parser("hosting", help="Manage Local-Only vs Intranet (LAN) hosting mode & Bearer auth")
    host_sub = p_host.add_subparsers(dest="hosting_cmd", required=True)
    host_sub.add_parser("status", help="Show current hosting mode, canonical URL, LAN URLs, and masked auth status")
    p_h_en = host_sub.add_parser("enable-intranet", help="Enable Intranet (LAN) access with mandatory Bearer auth")
    p_h_en.add_argument("--no-restart", action="store_true", help="Do not restart a running daemon automatically")
    p_h_dis = host_sub.add_parser("disable-intranet", help="Switch back to strict Local-Only (127.0.0.1) hosting")
    p_h_dis.add_argument("--no-restart", action="store_true", help="Do not restart a running daemon automatically")
    host_sub.add_parser("rotate-token", help="Rotate the Intranet Bearer token cleanly (never prints raw token)")
    host_sub.add_parser("start", help="Start the daemon under current hosting mode")
    host_sub.add_parser("stop", help="Stop the running daemon")
    p_h_open = host_sub.add_parser(
        "open-dashboard",
        help="Start daemon if needed and open Roshi's Model Manager as a native desktop app window",
    )
    p_h_open.add_argument("--no-prefer-installed", action="store_true", help="Always launch chromeless browser --app mode directly")
    p_h_open.add_argument("--path", default="/", help="Optional initial dashboard path (default /)")
    p_h_inst = host_sub.add_parser(
        "install-app",
        help="Install Roshi's Model Manager as an OS-native local desktop app shortcut (Start Menu + Desktop)",
    )
    p_h_inst.add_argument("--no-desktop-shortcut", action="store_true", help="Skip creating a Desktop shortcut")

    p_acc = sub.add_parser("accounts", help="Manage multi-account Hugging Face and custom endpoint credentials")
    acc_sub = p_acc.add_subparsers(dest="acc_cmd", required=True)

    p_acc_list = acc_sub.add_parser("list", help="List stored accounts with masked previews (never prints raw tokens)")
    p_acc_list.add_argument("--provider", default=None)

    p_acc_add = acc_sub.add_parser("add", help="Add or update an account (uses hidden prompt unless --token-env or --token-stdin)")
    p_acc_add.add_argument("alias", help="Short account alias (e.g. personal, work)")
    p_acc_add.add_argument("--provider", default="huggingface")
    p_acc_add.add_argument("--token-env", default=None, help="Reference an environment variable (e.g. HF_TOKEN) instead of storing a token")
    p_acc_add.add_argument("--token-stdin", action="store_true", help="Read token securely from stdin")
    p_acc_add.add_argument("--username", default="")
    p_acc_add.add_argument("--label", action="append", default=None, help="Attach a label (repeatable, e.g. --label work --label gated)")
    p_acc_add.add_argument("--base-url", default="")
    p_acc_add.add_argument("--default", dest="make_default", action="store_true", help="Make this the default account for its provider")

    p_acc_def = acc_sub.add_parser("default", help="Switch the default account for a provider")
    p_acc_def.add_argument("account", help="Account alias, username, or label")
    p_acc_def.add_argument("--provider", default=None)

    p_acc_lbl = acc_sub.add_parser("label", help="Add a label to an account")
    p_acc_lbl.add_argument("account", help="Account alias, username, or label")
    p_acc_lbl.add_argument("label")
    p_acc_lbl.add_argument("--provider", default=None)

    p_acc_unlbl = acc_sub.add_parser("unlabel", help="Remove a label from an account")
    p_acc_unlbl.add_argument("account", help="Account alias, username, or label")
    p_acc_unlbl.add_argument("label")
    p_acc_unlbl.add_argument("--provider", default=None)

    p_acc_rm = acc_sub.add_parser("remove", help="Remove a stored account")
    p_acc_rm.add_argument("account", help="Account alias, username, or label")
    p_acc_rm.add_argument("--provider", default=None)

    args = parser.parse_args(argv)
    cfg = load_config()

    if args.cmd == "accounts":
        store = AccountStore(state_dir=cfg.state_dir)
        try:
            if args.acc_cmd == "list":
                _out({"status": "ok", **store.accounts_summary(provider=args.provider)})
                return 0
            if args.acc_cmd == "add":
                token_val: str | None = None
                if args.token_stdin:
                    token_val = sys.stdin.read().strip() or None
                elif not args.token_env:
                    entered = getpass.getpass(f"Enter {args.provider} token for '{args.alias}' (leave blank to skip): ")
                    token_val = entered.strip() or None
                acc = store.upsert_account(
                    alias=args.alias,
                    provider=args.provider,
                    token=token_val,
                    token_env=args.token_env,
                    username=args.username,
                    labels=args.label,
                    base_url=args.base_url,
                    make_default=args.make_default,
                )
                _out({"status": "saved", "account": acc})
                return 0
            if args.acc_cmd == "default":
                _out({"status": "ok", "account": store.set_default_account(args.account, provider=args.provider)})
                return 0
            if args.acc_cmd == "label":
                _out({"status": "ok", "account": store.add_label(args.account, args.label, provider=args.provider)})
                return 0
            if args.acc_cmd == "unlabel":
                _out({"status": "ok", "account": store.remove_label(args.account, args.label, provider=args.provider)})
                return 0
            if args.acc_cmd == "remove":
                _out({"status": "removed", "account": store.remove_account(args.account, provider=args.provider)})
                return 0
        except (KeyError, ValueError) as exc:
            _out({"status": "error", "error": str(exc)})
            return 1

    if args.cmd == "install-default-runners":
        from .db import ModelManagerDB
        from .installer import ensure_default_runners
        from .runners.registry import RunnerRegistry

        db = ModelManagerDB(cfg.db_path)
        reg = RunnerRegistry(cfg, db)
        _out(ensure_default_runners(cfg, db, reg, dry_run=not args.execute))
        return 0

    if args.cmd == "hosting":
        if args.hosting_cmd == "status":
            up, _ = is_daemon_running(cfg)
            info = get_hosting_info(state_dir=cfg.state_dir, port=cfg.daemon_port)
            info["daemon_running"] = up
            _out(info)
            return 0
        if args.hosting_cmd in ("enable-intranet", "disable-intranet"):
            target_mode = "intranet" if args.hosting_cmd == "enable-intranet" else "local_only"
            was_running = False if args.no_restart else is_daemon_running(cfg)[0]
            info = set_hosting_mode(
                mode=target_mode,
                require_auth=True,
                rotate_token=False,
                state_dir=cfg.state_dir,
                cfg=cfg,
            )
            restarted = False
            if was_running:
                stop_daemon_background(cfg)
                start_daemon_background(load_config())
                restarted = True
            info["daemon_restarted"] = restarted
            _out(info)
            return 0
        if args.hosting_cmd == "rotate-token":
            info = set_hosting_mode(
                mode=None,
                require_auth=True,
                rotate_token=True,
                state_dir=cfg.state_dir,
                cfg=cfg,
            )
            info["token_rotated"] = True
            _out(info)
            return 0
        if args.hosting_cmd == "start":
            res = start_daemon_background(cfg)
            info = get_hosting_info(state_dir=cfg.state_dir, port=cfg.daemon_port)
            info["daemon"] = res
            _out(info)
            return 0
        if args.hosting_cmd == "stop":
            res = stop_daemon_background(cfg)
            info = get_hosting_info(state_dir=cfg.state_dir, port=cfg.daemon_port)
            info["daemon"] = res
            _out(info)
            return 0
        if args.hosting_cmd == "open-dashboard":
            res = open_dashboard_window(
                app_name="Roshi's Model Manager",
                short_name="Roshi Models",
                canonical_hostname=CANONICAL_DAEMON_HOSTNAME,
                port=cfg.daemon_port,
                state_dir=cfg.state_dir,
                ensure_daemon=lambda: start_daemon_background(cfg),
                start_path=args.path,
                prefer_installed=not args.no_prefer_installed,
            )
            _out(res)
            return 0 if res.get("opened") else 1
        if args.hosting_cmd == "install-app":
            logo_path = Path(__file__).resolve().parent.parent / "assets" / "logo.png"
            res = install_local_desktop_app(
                app_name="Roshi's Model Manager",
                short_name="Roshi Models",
                canonical_hostname=CANONICAL_DAEMON_HOSTNAME,
                port=cfg.daemon_port,
                logo_path=logo_path if logo_path.exists() else None,
                state_dir=cfg.state_dir,
                create_desktop_shortcut=not args.no_desktop_shortcut,
            )
            _out(res)
            return 0 if res.get("installed") else 1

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
            _out({**info, "running": up, "dashboard_url": cfg.daemon_base_url})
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
                    "account": args.account,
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
                {
                    "source_uri": args.source_uri,
                    "modality": args.modality,
                    "filename": args.filename,
                    "dry_run": not args.execute,
                    "account": args.account,
                },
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
