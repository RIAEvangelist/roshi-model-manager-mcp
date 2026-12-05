"""Base contract for all pluggable local runner adapters."""

from __future__ import annotations

import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from ..config import ManagerConfig


@dataclass
class LaunchSpec:
    runner_id: str
    command: list[str]
    endpoint_url: str | None = None
    health_url: str | None = None
    port: int | None = None
    env: dict[str, str] = field(default_factory=dict)
    cwd: str | None = None
    mode: str = "process"  # "process" | "ollama_api" | "cli_oneshot"
    notes: str = ""


class RunnerAdapter:
    """Base class for pluggable local model runners."""

    runner_id: str = "base"
    display_name: str = "Base Runner"
    modalities: tuple[str, ...] = ()
    formats: tuple[str, ...] = ()
    default_port: int = 8080
    install_strategy: str = "prebuilt_binary"  # prebuilt_binary | isolated_venv | external_app | custom
    github_repo: str | None = None
    pip_packages: tuple[str, ...] = ()
    supports_source_build: bool = False
    supports_quantize: bool = False

    def __init__(self, cfg: ManagerConfig) -> None:
        self.cfg = cfg

    @property
    def managed_bin_dir(self) -> Path:
        return self.cfg.runners_bin_dir / self.runner_id

    @property
    def managed_venv_dir(self) -> Path:
        return self.cfg.venvs_dir / self.runner_id

    def venv_python(self) -> Path:
        if sys.platform == "win32":
            return self.managed_venv_dir / "Scripts" / "python.exe"
        return self.managed_venv_dir / "bin" / "python"

    def _find_binary(self, names: tuple[str, ...]) -> Path | None:
        # 1. Check managed runner directory first
        if self.managed_bin_dir.exists():
            for name in names:
                candidates = [name, f"{name}.exe"] if sys.platform == "win32" else [name]
                for c in candidates:
                    for found in self.managed_bin_dir.rglob(c):
                        if found.is_file():
                            return found
        # 2. Check PATH
        for name in names:
            w = shutil.which(name)
            if w:
                return Path(w)
        return None

    def _probe_version(self, binary: Path, args: list[str] | None = None) -> str | None:
        try:
            proc = subprocess.run(
                [str(binary), *(args or ["--version"])],
                capture_output=True,
                text=True,
                timeout=4.0,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            text = (proc.stdout or proc.stderr or "").strip()
            if text:
                return text.splitlines()[0][:120]
        except Exception:
            pass
        return None

    def detect(self) -> dict[str, Any]:
        raise NotImplementedError

    def build_launch_spec(
        self,
        model: dict[str, Any],
        port: int | None = None,
        gpu_layers: int | None = None,
        context_size: int | None = None,
        extra_args: list[str] | None = None,
        extra_env: dict[str, str] | None = None,
    ) -> LaunchSpec:
        raise NotImplementedError

    def health_check(self, endpoint_url: str | None, timeout: float = 2.0) -> tuple[bool, str]:
        if not endpoint_url:
            return (True, "process_only")
        try:
            with httpx.Client(trust_env=False, timeout=timeout) as hc:
                r = hc.get(endpoint_url)
            if r.status_code < 500:
                return (True, f"http_{r.status_code}")
            return (False, f"http_{r.status_code}")
        except Exception as exc:
            return (False, str(exc)[:120])

    def capabilities(self) -> dict[str, Any]:
        return {
            "supports_source_build": self.supports_source_build,
            "supports_quantize": self.supports_quantize,
            "default_port": self.default_port,
            "github_repo": self.github_repo,
            "pip_packages": list(self.pip_packages),
        }

    def status_dict(
        self,
        installed: bool,
        binary_path: str | None = None,
        venv_path: str | None = None,
        version: str | None = None,
        extra_caps: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        caps = self.capabilities()
        if extra_caps:
            caps.update(extra_caps)
        return {
            "runner_id": self.runner_id,
            "display_name": self.display_name,
            "installed": installed,
            "binary_path": binary_path,
            "venv_path": venv_path,
            "version": version,
            "modalities": list(self.modalities),
            "formats": list(self.formats),
            "capabilities": caps,
            "install_strategy": self.install_strategy,
        }
