"""FastMCP server for Roshi's Model Manager MCP."""

from __future__ import annotations

import json
from typing import Any

try:
    from mcp.server.mcpserver import MCPServer
except ImportError:  # pragma: no cover - fallback for mcp 1.x
    from mcp.server.fastmcp import FastMCP as MCPServer  # type: ignore[assignment]

from .accounts import AccountStore
from .client import ModelManagerClient, integration_snippets
from .config import CANONICAL_DAEMON_HOSTNAME, load_config
from .daemon import (
    install_os_autostart,
    is_daemon_running,
    remove_os_autostart,
    start_daemon_background,
    stop_daemon_background,
)
from .desktop_app import open_dashboard_window
from .hosting import get_hosting_info, load_hosting_config, set_hosting_mode

mcp = MCPServer(
    "roshi-model-manager-mcp",
    instructions=(
        "100% local universal AI model manager and collaborative orchestrator across LLM, VLM, "
        "decision/eval, embedding, reranker, ASR, diarization, TTS, image, video, music, and sound runners. "
        "Always collaborate on tight VRAM plans and use dry_run=True previews before heavy downloads, "
        "deduplication, model deletion, or stopping unmanaged external GPU processes."
    ),
)


def _client() -> ModelManagerClient:
    return ModelManagerClient(load_config(), auto_start=True)


def _fmt(data: Any) -> str:
    return json.dumps(data, indent=2, default=str)


@mcp.tool()
def model_manager_doctor() -> str:
    """Inspect GPUs, VRAM, CUDA compute arch, RAM, disk, Supervisor Daemon health, installed runners, and indexed models."""
    return _fmt(_client().get("/api/v1/doctor"))


@mcp.tool()
def manage_daemon(action: str = "status", dry_run: bool = False) -> str:
    """Control the always-on local Supervisor Daemon & localhost dashboard.

    Actions: status, start, stop, restart, dashboard_url, install_autostart, remove_autostart, snippets.
    """
    cfg = load_config()
    act = (action or "status").strip().lower()
    if act == "status":
        up, info = is_daemon_running(cfg)
        return _fmt({**info, "running": up, "dashboard_url": cfg.daemon_base_url})
    if act == "start":
        return _fmt(start_daemon_background(cfg))
    if act == "stop":
        return _fmt(stop_daemon_background(cfg))
    if act == "restart":
        stop_daemon_background(cfg)
        return _fmt(start_daemon_background(cfg))
    if act == "dashboard_url":
        up, _ = is_daemon_running(cfg)
        if not up:
            start_daemon_background(cfg)
        return _fmt({"dashboard_url": cfg.daemon_base_url, "events_sse_url": f"{cfg.daemon_base_url}/api/v1/events"})
    if act == "install_autostart":
        return _fmt(install_os_autostart(cfg, dry_run=dry_run))
    if act == "remove_autostart":
        return _fmt(remove_os_autostart())
    if act == "snippets":
        return _fmt({"base_url": cfg.daemon_base_url, "snippets": integration_snippets(cfg.daemon_base_url)})
    return _fmt({"status": "error", "error": f"Unknown action '{action}'."})


@mcp.tool()
def open_dashboard(prefer_installed: bool = True, start_path: str = "/") -> str:
    """Open Roshi's Model Manager dashboard as a native chromeless desktop app window.

    Starts the local Supervisor Daemon if not already running, prefers launching an installed
    local PWA / Desktop App shortcut first, else launches Edge/Chrome/Brave in chromeless
    `--app=` mode (1120x840 centered). Always returns the canonical https://roshi.models.local/ URL.
    """
    cfg = load_config()
    res = open_dashboard_window(
        app_name="Roshi's Model Manager",
        short_name="Roshi Models",
        canonical_hostname=CANONICAL_DAEMON_HOSTNAME,
        port=cfg.daemon_port,
        state_dir=cfg.state_dir,
        ensure_daemon=lambda: start_daemon_background(cfg),
        start_path=start_path,
        prefer_installed=prefer_installed,
    )
    return _fmt(res)


@mcp.tool()
def manage_hosting(action: str = "status", require_auth: bool = True) -> str:
    """Manage Local-Only vs Intranet (LAN) hosting for Roshi's Model Manager daemon.

    Actions: status, enable_intranet, disable_intranet, rotate_token, start, stop.
    Defaults strictly to `local_only` (127.0.0.1). Enabling `intranet` binds 0.0.0.0 with mandatory
    Bearer authentication (auto-generating an `rsh_...` token if none exists), notifies
    `roshi-server-manager-mcp` when running, and restarts the daemon cleanly if already running.
    Never returns the raw Bearer token — only masked previews and `token_configured` flags.
    """
    cfg = load_config()
    act = (action or "status").strip().lower().replace("-", "_")
    if act == "status":
        up, _ = is_daemon_running(cfg)
        info = get_hosting_info(state_dir=cfg.state_dir, port=cfg.daemon_port)
        info["daemon_running"] = up
        return _fmt(info)
    if act in ("enable_intranet", "disable_intranet"):
        target_mode = "intranet" if act == "enable_intranet" else "local_only"
        was_running, _ = is_daemon_running(cfg)
        info = set_hosting_mode(
            mode=target_mode,
            require_auth=require_auth,
            rotate_token=False,
            state_dir=cfg.state_dir,
            cfg=cfg,
        )
        restarted = False
        if was_running:
            stop_daemon_background(cfg)
            start_daemon_background(load_config())
            restarted = True
        info["daemon_running"] = was_running
        info["daemon_restarted"] = restarted
        return _fmt(info)
    if act == "rotate_token":
        info = set_hosting_mode(
            mode=None,
            require_auth=require_auth,
            rotate_token=True,
            state_dir=cfg.state_dir,
            cfg=cfg,
        )
        info["token_rotated"] = True
        return _fmt(info)
    if act == "start":
        res = start_daemon_background(cfg)
        info = get_hosting_info(state_dir=cfg.state_dir, port=cfg.daemon_port)
        info["daemon"] = res
        return _fmt(info)
    if act == "stop":
        res = stop_daemon_background(cfg)
        info = get_hosting_info(state_dir=cfg.state_dir, port=cfg.daemon_port)
        info["daemon"] = res
        return _fmt(info)
    return _fmt({"status": "error", "error": f"Unknown hosting action '{action}'."})


@mcp.tool()
def scan_system_models(
    extra_dirs: list[str] | None = None,
    compute_full_sha256: bool = False,
    prune_missing: bool = True,
) -> str:
    """Non-destructively discover & index local models across Ollama, HuggingFace, ComfyUI, LM Studio, ~/RoshiModels, ~/models, and Roshi MCP caches."""
    return _fmt(
        _client().post(
            "/api/v1/scan",
            {
                "extra_dirs": extra_dirs,
                "compute_full_sha256": compute_full_sha256,
                "prune_missing": prune_missing,
            },
            timeout=180.0,
        )
    )


@mcp.tool()
def find_models_for_task(
    task: str,
    preferred_runner: str | None = None,
    max_vram_mb: int | None = None,
) -> str:
    """Answer 'do we have a local model for task X?' across running models, installed caches, and curated hardware-matched recommendations.

    Examples of task: 'decision', 'eval', 'llm', 'coding', 'vlm', 'embedding', 'rerank', 'asr', 'diarization', 'tts', 'image', 'video', 'music', 'sound'.
    """
    return _fmt(
        _client().get(
            "/api/v1/tasks/resolve",
            {"task": task, "runner": preferred_runner, "max_vram_mb": max_vram_mb},
        )
    )


@mcp.tool()
def search_compatible_models(
    need: str,
    modality: str | None = None,
    include_online: bool = True,
    only_compatible: bool = True,
    prefer_installed_runners: bool = False,
    max_vram_mb: int | None = None,
    limit: int = 12,
    account: str | None = None,
) -> str:
    """Search local, curated, and live Hugging Face Hub models that match a specific need AND work on this machine's exact GPUs, RAM, disk, and runner setup.

    Examples: 'fast python coding', 'calibrated hallucination eval', 'photorealistic flux image', 'german speech transcription', 'ambient music generator'.
    Returns hardware fit verdicts (fits_gpu_now, fits_gpu_with_vram_plan, fits_secondary_gpu, fits_hybrid_ram_offload) and exact pull/start next actions.
    """
    return _fmt(
        _client().get(
            "/api/v1/models/search-compatible",
            {
                "need": need,
                "modality": modality,
                "include_online": str(include_online).lower(),
                "only_compatible": str(only_compatible).lower(),
                "prefer_installed_runners": str(prefer_installed_runners).lower(),
                "max_vram_mb": max_vram_mb,
                "limit": limit,
                "account": account,
            },
            timeout=30.0,
        )
    )


@mcp.tool()
def ensure_task_model(
    task: str,
    owner: str = "agent",
    purpose: str = "",
    preferred_runner: str | None = None,
    max_vram_mb: int | None = None,
    auto_start: bool = True,
    strategy: str = "check",
    priority: int = 50,
    pinned: bool = False,
) -> str:
    """Collaboratively ensure a local model for `<task>` is running.

    Reuses already-running instances (attaching a lease) to avoid duplication, starts the best installed
    model if VRAM permits, returns a collaborative `memory_plan` when VRAM is tight (or executes
    strategy='evict'|'offload'|'queue'), or recommends curated models to install if none exist locally.
    """
    return _fmt(
        _client().post(
            "/api/v1/tasks/ensure",
            {
                "task": task,
                "owner": owner,
                "purpose": purpose,
                "preferred_runner": preferred_runner,
                "max_vram_mb": max_vram_mb,
                "auto_start": auto_start,
                "strategy": strategy,
                "priority": priority,
                "pinned": pinned,
            },
        )
    )


@mcp.tool()
def manage_runners(
    action: str = "list",
    runner_id: str | None = None,
    dry_run: bool = True,
    build_from_source: bool = False,
    cuda_arch: str | None = None,
) -> str:
    """List, inspect, install, or uninstall local model runners (llama.cpp, ollama, onnxruntime, transformers, nemo-speech.cpp, whisper.cpp, stable-diffusion.cpp, comfyui, diffusers, vllm, lmstudio, custom)."""
    act = (action or "list").strip().lower()
    if act == "list":
        return _fmt(_client().get("/api/v1/runners"))
    if act == "inspect":
        data = _client().get("/api/v1/runners")
        match = next((r for r in data.get("runners", []) if r["runner_id"] == runner_id), None)
        return _fmt({"status": "ok" if match else "not_found", "runner": match})
    if act in ("install", "update"):
        return _fmt(
            _client().post(
                "/api/v1/runners/install",
                {
                    "runner_id": runner_id,
                    "dry_run": dry_run,
                    "build_from_source": build_from_source,
                    "cuda_arch": cuda_arch,
                },
                timeout=600.0,
            )
        )
    if act == "uninstall":
        return _fmt(_client().post("/api/v1/runners/uninstall", {"runner_id": runner_id, "dry_run": dry_run}))
    return _fmt({"status": "error", "error": f"Unknown action '{action}'."})


@mcp.tool()
def manage_models(
    action: str = "list",
    model_id: str | None = None,
    modality: str | None = None,
    runner: str | None = None,
    source: str | None = None,
    query: str | None = None,
    source_uri: str | None = None,
    filename: str | None = None,
    target_quant: str = "Q4_K_M",
    add_tags: list[str] | None = None,
    remove_tags: list[str] | None = None,
    quality_tier: str | None = None,
    notes: str | None = None,
    delete_file: bool = False,
    dry_run: bool = True,
    account: str | None = None,
) -> str:
    """List, pull (hf://, ollama://, https://), tag, locally quantize (GGUF/ONNX), or remove local models."""
    act = (action or "list").strip().lower()
    if act == "list":
        return _fmt(
            _client().get(
                "/api/v1/models",
                {"modality": modality, "runner": runner, "source": source, "query": query},
            )
        )
    if act == "pull":
        return _fmt(
            _client().post(
                "/api/v1/models/pull",
                {
                    "source_uri": source_uri,
                    "modality": modality,
                    "filename": filename,
                    "dry_run": dry_run,
                    "account": account,
                },
                timeout=900.0,
            )
        )
    if act == "quantize":
        return _fmt(
            _client().post(
                "/api/v1/models/quantize",
                {"model_id": model_id, "target_quant": target_quant, "dry_run": dry_run},
                timeout=900.0,
            )
        )
    if act == "tag":
        return _fmt(
            _client().post(
                "/api/v1/models/tag",
                {
                    "model_id": model_id,
                    "modality": modality,
                    "add_tags": add_tags,
                    "remove_tags": remove_tags,
                    "quality_tier": quality_tier,
                    "notes": notes,
                },
            )
        )
    if act == "remove":
        return _fmt(
            _client().post(
                "/api/v1/models/remove",
                {"model_id": model_id, "delete_file": delete_file, "dry_run": dry_run},
            )
        )
    return _fmt({"status": "error", "error": f"Unknown action '{action}'."})


@mcp.tool()
def deduplicate_models(
    action: str = "hardlink",
    dry_run: bool = True,
    target_sha256: str | None = None,
) -> str:
    """Find and safely deduplicate identical SHA-256 model files across local caches (hardlink, symlink, or delete_duplicate; dry_run=True by default)."""
    return _fmt(
        _client().post(
            "/api/v1/models/dedup",
            {"action": action, "dry_run": dry_run, "target_sha256": target_sha256},
            timeout=180.0,
        )
    )


@mcp.tool()
def manage_profiles(
    action: str = "list",
    profile_name: str | None = None,
    model_id: str | None = None,
    runner_id: str | None = None,
    port: int | None = None,
    args: list[str] | None = None,
    env: dict[str, str] | None = None,
    gpu_layers: int | None = None,
    context_size: int | None = None,
    idle_ttl_sec: int | None = None,
    pinned: bool = False,
    notes: str = "",
) -> str:
    """List, save, or delete reusable named model launch profiles."""
    act = (action or "list").strip().lower()
    if act == "list":
        return _fmt(_client().get("/api/v1/profiles"))
    if act == "delete":
        return _fmt(_client().post("/api/v1/profiles", {"action": "delete", "profile_name": profile_name}))
    return _fmt(
        _client().post(
            "/api/v1/profiles",
            {
                "action": "save",
                "profile_name": profile_name,
                "model_id": model_id,
                "runner_id": runner_id,
                "port": port,
                "args": args or [],
                "env": env or {},
                "gpu_layers": gpu_layers,
                "context_size": context_size,
                "idle_ttl_sec": idle_ttl_sec,
                "pinned": pinned,
                "notes": notes,
            },
        )
    )


@mcp.tool()
def start_model(
    model_id: str,
    runner_id: str | None = None,
    profile_name: str | None = None,
    port: int | None = None,
    gpu_layers: int | None = None,
    context_size: int | None = None,
    extra_args: list[str] | None = None,
    owner: str = "agent",
    purpose: str = "",
    priority: int = 50,
    pinned: bool = False,
    idle_ttl_sec: int | None = None,
    strategy: str = "check",
) -> str:
    """Start a local model with collaborative VRAM preflight, lease attachment, and health checks.

    strategy: 'check' (return collaborative memory_plan if VRAM is tight), 'evict', 'offload', 'queue', or 'force'.
    """
    return _fmt(
        _client().post(
            "/api/v1/models/start",
            {
                "model_id_or_name": model_id,
                "runner_id": runner_id,
                "profile_name": profile_name,
                "port": port,
                "gpu_layers": gpu_layers,
                "context_size": context_size,
                "extra_args": extra_args,
                "owner": owner,
                "purpose": purpose,
                "priority": priority,
                "pinned": pinned,
                "idle_ttl_sec": idle_ttl_sec,
                "strategy": strategy,
            },
        )
    )


@mcp.tool()
def stop_model(instance_id: str, reason: str = "user_requested", force: bool = False) -> str:
    """Stop or unload a managed running model instance and release its VRAM."""
    return _fmt(_client().post("/api/v1/models/stop", {"instance_id": instance_id, "reason": reason, "force": force}))


@mcp.tool()
def restart_model(instance_id: str, strategy: str = "check") -> str:
    """Restart a managed running model instance cleanly."""
    return _fmt(_client().post("/api/v1/models/restart", {"instance_id": instance_id, "strategy": strategy}))


@mcp.tool()
def get_running_status() -> str:
    """Get centralized live GPU VRAM, system RAM, all managed running models, active leases, unmanaged external GPU processes, and VRAM wait queue."""
    return _fmt(_client().get("/api/v1/status"))


@mcp.tool()
def manage_leases_and_queue(
    action: str = "list",
    lease_id: str | None = None,
    instance_id: str | None = None,
    model_id: str | None = None,
    owner: str = "agent",
    purpose: str = "",
    priority: int = 50,
    pinned: bool = False,
    ttl_sec: int = 1800,
    queue_id: str | None = None,
    task: str | None = None,
    required_vram_mb: int | None = None,
    pid: int | None = None,
    dry_run: bool = True,
) -> str:
    """Collaborate on VRAM & model ownership across agents and sibling MCPs.

    Actions: list, acquire_lease, renew_lease, release_lease, pin, unpin, enqueue, cancel_queue,
    propose_memory_plan, approve_external_stop (dry_run=True default).
    """
    act = (action or "list").strip().lower()
    if act == "list":
        return _fmt({"leases": _client().get("/api/v1/leases").get("leases", []), "queue": _client().get("/api/v1/queue").get("queue", [])})
    if act == "acquire_lease":
        return _fmt(
            _client().post(
                "/api/v1/leases",
                {
                    "action": "acquire",
                    "owner": owner,
                    "instance_id": instance_id,
                    "model_id": model_id,
                    "purpose": purpose,
                    "priority": priority,
                    "pinned": pinned,
                    "ttl_sec": ttl_sec,
                },
            )
        )
    if act == "renew_lease":
        return _fmt(_client().post("/api/v1/leases", {"action": "renew", "lease_id": lease_id, "ttl_sec": ttl_sec}))
    if act == "release_lease":
        return _fmt(_client().post("/api/v1/leases", {"action": "release", "lease_id": lease_id}))
    if act in ("pin", "unpin"):
        return _fmt(_client().post("/api/v1/leases", {"action": act, "instance_id": instance_id}))
    if act == "enqueue":
        return _fmt(
            _client().post(
                "/api/v1/queue",
                {
                    "action": "enqueue",
                    "requester": owner,
                    "task": task,
                    "model_id": model_id,
                    "required_vram_mb": required_vram_mb or 2048,
                    "priority": priority,
                    "notes": purpose,
                },
            )
        )
    if act == "cancel_queue":
        return _fmt(_client().post("/api/v1/queue", {"action": "cancel", "queue_id": queue_id}))
    if act == "propose_memory_plan":
        return _fmt(_client().post("/api/v1/memory/plan", {"model_id": model_id, "requested_vram_mb": required_vram_mb}))
    if act == "approve_external_stop":
        return _fmt(_client().post("/api/v1/external/stop", {"pid": pid, "dry_run": dry_run, "actor": owner}))
    return _fmt({"status": "error", "error": f"Unknown action '{action}'."})


@mcp.tool()
def get_model_logs(instance_id: str, lines: int = 80) -> str:
    """Tail recent stdout/stderr logs for a managed model instance."""
    return _fmt(_client().get("/api/v1/models/logs", {"instance_id": instance_id, "lines": lines}))


@mcp.tool()
def list_accounts(provider: str | None = None) -> str:
    """List configured Hugging Face (and custom endpoint) accounts with masked token previews and active auth status.

    Never returns raw tokens or API keys — only masked previews (e.g. `hf_...abcd`) and boolean flags.
    """
    store = AccountStore(state_dir=load_config().state_dir)
    return _fmt({"status": "ok", **store.accounts_summary(provider=provider)})


@mcp.tool()
def manage_accounts(
    action: str = "list",
    alias: str | None = None,
    provider: str = "huggingface",
    token: str | None = None,
    token_env: str | None = None,
    username: str = "",
    label: str | None = None,
    base_url: str = "",
    make_default: bool = False,
) -> str:
    """Manage multi-account credentials (Hugging Face primary, plus custom OpenAI-compatible endpoints).

    Actions: list, add (or upsert), set_default (or default), add_label (or label),
    remove_label (or unlabel), remove (or delete).

    SECURITY: Never returns raw tokens. Prefer referencing an environment variable (`token_env`),
    running `roshi-models accounts add <alias>` (hidden `getpass` prompt), connecting Hugging Face
    in Antigravity's `Accounts` tab (`auth.json`), or storing `HF_TOKEN` in `~/.env` rather than
    pasting raw tokens into chat.
    """
    store = AccountStore(state_dir=load_config().state_dir)
    act = (action or "list").strip().lower()
    prov_filter = None if (provider or "").strip().lower() in ("", "all") else provider
    try:
        if act == "list":
            return _fmt({"status": "ok", **store.accounts_summary(provider=prov_filter)})
        if act in ("add", "upsert"):
            if not alias:
                return _fmt({"status": "error", "error": "alias is required for add/upsert."})
            acc = store.upsert_account(
                alias=alias,
                provider=provider or "huggingface",
                token=token,
                token_env=token_env,
                username=username,
                labels=[label] if label else None,
                base_url=base_url,
                make_default=make_default,
            )
            return _fmt(
                {
                    "status": "saved",
                    "account": acc,
                    "security_note": (
                        "Prefer token_env, `roshi-models accounts add <alias>` (hidden input), "
                        "Antigravity's Accounts tab, or ~/.env over pasting raw tokens in chat."
                    ),
                }
            )
        if act in ("default", "set_default"):
            if not alias:
                return _fmt({"status": "error", "error": "alias (or username/label) is required for set_default."})
            return _fmt({"status": "ok", "account": store.set_default_account(alias, provider=prov_filter)})
        if act in ("label", "add_label"):
            if not alias or not label:
                return _fmt({"status": "error", "error": "alias and label are required for add_label."})
            return _fmt({"status": "ok", "account": store.add_label(alias, label, provider=prov_filter)})
        if act in ("unlabel", "remove_label"):
            if not alias or not label:
                return _fmt({"status": "error", "error": "alias and label are required for remove_label."})
            return _fmt({"status": "ok", "account": store.remove_label(alias, label, provider=prov_filter)})
        if act in ("remove", "delete"):
            if not alias:
                return _fmt({"status": "error", "error": "alias is required for remove."})
            return _fmt({"status": "removed", "account": store.remove_account(alias, provider=prov_filter)})
        return _fmt({"status": "error", "error": f"Unknown action '{action}'."})
    except (KeyError, ValueError) as exc:
        return _fmt({"status": "error", "error": str(exc)})



# Roshi / TWiN ecosystem auto-registration (non-blocking; no-op if roshi-server-manager-mcp not installed)
def _register_roshi_ecosystem() -> None:
    try:
        from .roshi_ecosystem import register_async
        cfg = load_config()
        hcfg = load_hosting_config(cfg.state_dir)
        register_async(
            server_id='roshi-model-manager-mcp',
            name="Roshi's Model Manager MCP",
            blurb='100% local universal AI model manager, task resolver, deduplicator, and collaborative VRAM governor.',
            local_hostname='roshi.models.local',
            port=cfg.daemon_port,
            bind_host=cfg.daemon_host,
            expected_exposure=hcfg['mode'],
            category='ai',
            avatar_preset='ai-shrine',
            health_url='https://roshi.models.local/api/v1/health',
        )
    except Exception:
        pass

def main() -> None:
    _register_roshi_ecosystem()
    mcp.run()


if __name__ == "__main__":
    main()
