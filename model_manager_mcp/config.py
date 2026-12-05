"""Configuration, paths, modality taxonomy, and secret-safe settings."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_DAEMON_HOST = "127.0.0.1"
DEFAULT_DAEMON_PORT = 8780
CANONICAL_DAEMON_HOSTNAME = "roshi.models.local"
CANONICAL_DAEMON_URL = f"https://{CANONICAL_DAEMON_HOSTNAME}"

CANONICAL_MODALITIES: tuple[str, ...] = (
    "llm",
    "vlm",
    "decision",
    "embedding",
    "reranker",
    "asr",
    "diarization",
    "tts",
    "image",
    "video",
    "music",
    "sound",
    "multimodal",
)

TASK_SYNONYMS: dict[str, tuple[str, ...]] = {
    "llm": ("llm", "chat", "text", "coding", "code", "reasoning", "instruct", "completion"),
    "vlm": ("vlm", "vision", "ocr", "image-to-text", "multimodal-chat", "visual"),
    "decision": (
        "decision",
        "decisions",
        "eval",
        "evals",
        "evaluation",
        "judge",
        "rubric",
        "classify",
        "classification",
        "triage",
        "routing",
        "router",
        "guardrail",
        "nli",
        "hallucination",
        "luna",
        "jev",
        "calibrated",
    ),
    "embedding": ("embedding", "embeddings", "embed", "vector", "retrieval"),
    "reranker": ("reranker", "rerank", "cross-encoder", "cross_encoder"),
    "asr": ("asr", "stt", "transcribe", "transcription", "speech-to-text", "whisper", "parakeet", "nemo"),
    "diarization": ("diarization", "diarize", "speaker-id", "sortformer"),
    "tts": ("tts", "speech", "voice", "text-to-speech", "narration", "voice-clone", "kokoro", "qwen3-tts"),
    "image": ("image", "image-gen", "image_generation", "txt2img", "img2img", "diffusion", "flux", "sdxl"),
    "video": ("video", "video-gen", "video_generation", "txt2vid", "img2vid", "wan", "ltx", "hunyuan"),
    "music": ("music", "music-gen", "music_generation", "song", "melody", "ace-step", "musicgen"),
    "sound": ("sound", "sfx", "sound-effects", "audio-gen", "audio_generation", "foley", "stable-audio"),
}


def normalize_task(task: str) -> tuple[str, list[str]]:
    """Map a free-text task query to a canonical modality plus search keywords."""
    raw = (task or "").strip().lower().replace("_", "-")
    if not raw:
        return ("llm", ["llm"])

    tokens = [t for t in raw.replace("/", " ").replace(",", " ").split() if t]
    for modality, aliases in TASK_SYNONYMS.items():
        if raw == modality or raw in aliases:
            return (modality, list(dict.fromkeys([modality, raw, *tokens])))
    for modality, aliases in TASK_SYNONYMS.items():
        if any(tok in aliases or tok == modality for tok in tokens):
            return (modality, list(dict.fromkeys([modality, *tokens])))
    return (raw, tokens or [raw])


@dataclass
class ManagerConfig:
    vault_dir: Path = field(default_factory=lambda: Path.home() / "RoshiModels")
    state_dir: Path = field(default_factory=lambda: Path.home() / ".roshi-model-manager-mcp")
    cache_dir: Path = field(default_factory=lambda: Path.home() / ".cache" / "roshi-model-manager-mcp")
    daemon_host: str = DEFAULT_DAEMON_HOST
    daemon_port: int = DEFAULT_DAEMON_PORT
    daemon_token: str | None = None
    extra_scan_dirs: list[str] = field(default_factory=list)
    vram_headroom_mb: int = 768
    default_idle_ttl_sec: int = 1800

    @property
    def db_path(self) -> Path:
        return self.state_dir / "state.db"

    @property
    def logs_dir(self) -> Path:
        return self.state_dir / "logs"

    @property
    def custom_runners_dir(self) -> Path:
        return self.state_dir / "custom_runners"

    @property
    def settings_path(self) -> Path:
        return self.state_dir / "settings.json"

    @property
    def accounts_path(self) -> Path:
        return self.state_dir / "accounts.json"

    @property
    def hosting_path(self) -> Path:
        return self.state_dir / "hosting.json"

    @property
    def daemon_pid_path(self) -> Path:
        return self.state_dir / "daemon.pid"

    @property
    def runners_bin_dir(self) -> Path:
        return self.cache_dir / "runners"

    @property
    def venvs_dir(self) -> Path:
        return self.cache_dir / "venvs"

    @property
    def daemon_base_url(self) -> str:
        env_url = os.environ.get("ROSHI_MODEL_MANAGER_URL", "").strip().rstrip("/")
        if env_url:
            return env_url
        if self.daemon_host in ("127.0.0.1", "localhost", "::1", "0.0.0.0", "::", ""):
            return CANONICAL_DAEMON_URL
        return f"http://{self.daemon_host}:{self.daemon_port}"

    @property
    def daemon_internal_url(self) -> str:
        """Internal loopback bind URL used only as a silent fallback if canonical HTTPS cannot connect."""
        host = "127.0.0.1" if self.daemon_host in ("0.0.0.0", "::", "") else self.daemon_host
        return f"http://{host}:{self.daemon_port}"

    def candidate_daemon_urls(self) -> list[str]:
        """Return ordered daemon URLs: canonical HTTPS first (default port), then silent internal fallback."""
        urls: list[str] = []
        if self.daemon_port in (DEFAULT_DAEMON_PORT, 0):
            urls.append(self.daemon_base_url)
        internal = self.daemon_internal_url
        if self.daemon_port > 0 and internal not in urls:
            urls.append(internal)
        return urls

    def ensure_dirs(self) -> None:
        for p in (
            self.vault_dir,
            self.state_dir,
            self.logs_dir,
            self.custom_runners_dir,
            self.cache_dir,
            self.runners_bin_dir,
            self.venvs_dir,
        ):
            p.mkdir(parents=True, exist_ok=True)

    def to_safe_dict(self) -> dict[str, Any]:
        from .accounts import AccountStore, mask_token

        store = AccountStore(state_dir=self.state_dir)
        hf_tok, hf_source = store.resolve_token_with_source("huggingface")
        return {
            "vault_dir": str(self.vault_dir),
            "state_dir": str(self.state_dir),
            "cache_dir": str(self.cache_dir),
            "db_path": str(self.db_path),
            "accounts_path": str(self.accounts_path),
            "daemon_host": self.daemon_host,
            "daemon_port": self.daemon_port,
            "daemon_base_url": self.daemon_base_url,
            "auth_enabled": bool(self.daemon_token),
            "extra_scan_dirs": list(self.extra_scan_dirs),
            "vram_headroom_mb": self.vram_headroom_mb,
            "default_idle_ttl_sec": self.default_idle_ttl_sec,
            "hf_token_configured": bool(hf_tok),
            "hf_token_source": hf_source,
            "hf_token_preview": mask_token(hf_tok),
            "hf_accounts_count": len(store.list_accounts(provider="huggingface")),
            "civitai_token_configured": bool(get_civitai_token()),
        }


def load_config() -> ManagerConfig:
    cfg = ManagerConfig()
    if env_vault := os.environ.get("ROSHI_MODEL_VAULT"):
        cfg.vault_dir = Path(env_vault).expanduser()
    if env_state := os.environ.get("ROSHI_MODEL_STATE_DIR"):
        cfg.state_dir = Path(env_state).expanduser()
    if env_cache := os.environ.get("ROSHI_MODEL_CACHE_DIR"):
        cfg.cache_dir = Path(env_cache).expanduser()

    if cfg.settings_path.exists():
        try:
            raw = json.loads(cfg.settings_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                if raw.get("vault_dir") and not os.environ.get("ROSHI_MODEL_VAULT"):
                    cfg.vault_dir = Path(raw["vault_dir"]).expanduser()
                if raw.get("daemon_host"):
                    cfg.daemon_host = str(raw["daemon_host"])
                if raw.get("daemon_port"):
                    cfg.daemon_port = int(raw["daemon_port"])
                if isinstance(raw.get("extra_scan_dirs"), list):
                    cfg.extra_scan_dirs = [str(x) for x in raw["extra_scan_dirs"]]
                if raw.get("vram_headroom_mb") is not None:
                    cfg.vram_headroom_mb = int(raw["vram_headroom_mb"])
                if raw.get("default_idle_ttl_sec") is not None:
                    cfg.default_idle_ttl_sec = int(raw["default_idle_ttl_sec"])
        except Exception:
            pass

    if cfg.hosting_path.exists():
        try:
            hraw = json.loads(cfg.hosting_path.read_text(encoding="utf-8"))
            if isinstance(hraw, dict):
                hmode = str(hraw.get("mode") or "local_only").strip().lower()
                if hmode == "intranet":
                    cfg.daemon_host = "0.0.0.0"
                    htok = str(hraw.get("bearer_token") or "").strip()
                    if htok:
                        cfg.daemon_token = htok
                elif hmode == "local_only":
                    cfg.daemon_host = DEFAULT_DAEMON_HOST
        except Exception:
            pass

    if env_host := os.environ.get("ROSHI_MODEL_DAEMON_HOST"):
        cfg.daemon_host = env_host
    if env_port := os.environ.get("ROSHI_MODEL_DAEMON_PORT"):
        try:
            cfg.daemon_port = int(env_port)
        except ValueError:
            pass
    if env_token := os.environ.get("ROSHI_MODEL_DAEMON_TOKEN"):
        cfg.daemon_token = env_token

    cfg.ensure_dirs()
    return cfg


def save_settings(cfg: ManagerConfig) -> None:
    cfg.ensure_dirs()
    data = {
        "vault_dir": str(cfg.vault_dir),
        "daemon_host": cfg.daemon_host,
        "daemon_port": cfg.daemon_port,
        "extra_scan_dirs": list(cfg.extra_scan_dirs),
        "vram_headroom_mb": cfg.vram_headroom_mb,
        "default_idle_ttl_sec": cfg.default_idle_ttl_sec,
    }
    cfg.settings_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def get_hf_token(
    account: str | None = None,
    *,
    state_dir: Path | None = None,
    env_file: Path | None = None,
) -> str | None:
    """Resolve the active Hugging Face token via multi-account store, env, or `~/.env` without ever logging it."""
    from .accounts import resolve_token

    return resolve_token("huggingface", account=account, state_dir=state_dir, env_file=env_file)


def get_civitai_token() -> str | None:
    """Return Civitai API key from environment without ever logging it."""
    return os.environ.get("CIVITAI_API_KEY") or None
