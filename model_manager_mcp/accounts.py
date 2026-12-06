"""Secure multi-account credential management for Hugging Face and custom model endpoints.

Security contract:
- Stored tokens live in `<state_dir>/accounts.json` (`~/.roshi-model-manager-mcp/accounts.json`),
  written atomically with 0600 permissions on POSIX.
- Raw tokens/API keys are NEVER returned by `list_accounts`, `safe_dict`, MCP tools, CLI output,
  or HTTP responses — only masked previews (e.g. `hf_...abcd`) and boolean flags.
"""

from __future__ import annotations

import json
import os
import time
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROVIDER_ENV_VARS: dict[str, tuple[str, ...]] = {
    "huggingface": ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN"),
    "openai": ("OPENAI_API_KEY",),
    "civitai": ("CIVITAI_API_KEY",),
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def normalize_provider(provider: str | None) -> str:
    raw = (provider or "huggingface").strip().lower()
    if raw in ("hf", "huggingface", "hugging-face", "hugging_face"):
        return "huggingface"
    return raw or "huggingface"


def mask_token(token: str | None) -> str | None:
    """Return a non-reversible masked preview (e.g. 'hf_...abcd'), never the raw secret."""
    if not token:
        return None
    tok = str(token).strip()
    if not tok:
        return None
    if len(tok) < 10:
        return "***"
    prefix = "hf_" if tok.startswith("hf_") else tok[:3]
    return f"{prefix}...{tok[-4:]}"


def parse_dotenv_file(env_file: Path | None = None) -> dict[str, str]:
    """Safely parse simple KEY=VALUE lines from `~/.env` without executing code."""
    path = (env_file or (Path.home() / ".env")).expanduser()
    result: dict[str, str] = {}
    if not path.exists() or not path.is_file():
        return result
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return result

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if not key:
            continue
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        else:
            # Strip trailing inline comments for unquoted values (e.g. `HF_TOKEN=hf_xxx # personal`)
            if " #" in val:
                val = val.split(" #", 1)[0].rstrip()
        if val:
            result[key] = val
    return result


def _default_state_dir() -> Path:
    env_state = os.environ.get("ROSHI_MODEL_STATE_DIR")
    if env_state:
        return Path(env_state).expanduser()
    return Path.home() / ".roshi-model-manager-mcp"


def _normalize_labels(labels: list[str] | tuple[str, ...] | None) -> list[str]:
    if not labels:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in labels:
        cleaned = str(item or "").strip()
        if not cleaned:
            continue
        low = cleaned.lower()
        if low not in seen:
            seen.add(low)
            out.append(cleaned)
    return out


def _extract_record_token(record: dict[str, Any], env_file: Path | None = None) -> str | None:
    direct = str(record.get("token") or "").strip()
    if direct:
        return direct
    token_env = str(record.get("token_env") or "").strip()
    if token_env:
        env_val = (os.environ.get(token_env) or "").strip()
        if env_val:
            return env_val
        dotenv_vals = parse_dotenv_file(env_file)
        dotenv_val = (dotenv_vals.get(token_env) or "").strip()
        if dotenv_val:
            return dotenv_val
    return None


def safe_dict(record: dict[str, Any], *, env_file: Path | None = None) -> dict[str, Any]:
    """Convert an internal account record into a secret-safe dict (NEVER includes raw tokens)."""
    direct = bool(str(record.get("token") or "").strip())
    token_env = str(record.get("token_env") or "").strip() or None
    resolved = _extract_record_token(record, env_file=env_file)
    if direct:
        storage_mode = "stored"
    elif token_env:
        storage_mode = "env_ref"
    else:
        storage_mode = "none"

    return {
        "alias": str(record.get("alias") or ""),
        "provider": normalize_provider(record.get("provider")),
        "username": str(record.get("username") or ""),
        "labels": list(record.get("labels") or []),
        "base_url": str(record.get("base_url") or ""),
        "added_at": str(record.get("added_at") or ""),
        "updated_at": str(record.get("updated_at") or record.get("added_at") or ""),
        "is_default": bool(record.get("is_default", False)),
        "token_configured": bool(resolved),
        "token_preview": mask_token(resolved),
        "token_env": token_env,
        "storage_mode": storage_mode,
    }


class AccountStore:
    """Atomic, permission-hardened JSON multi-account store at `<state_dir>/accounts.json`."""

    def __init__(self, state_dir: Path | None = None, env_file: Path | None = None) -> None:
        self.state_dir = (state_dir or _default_state_dir()).expanduser()
        self.accounts_path = self.state_dir / "accounts.json"
        self.env_file = (env_file or (Path.home() / ".env")).expanduser()

    def _load_raw(self) -> list[dict[str, Any]]:
        if not self.accounts_path.exists():
            return []
        try:
            data = json.loads(self.accounts_path.read_text(encoding="utf-8"))
        except Exception:
            return []
        if isinstance(data, dict) and isinstance(data.get("accounts"), list):
            return [a for a in data["accounts"] if isinstance(a, dict)]
        if isinstance(data, list):
            return [a for a in data if isinstance(a, dict)]
        return []

    def _save_raw(self, accounts: list[dict[str, Any]]) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        if os.name != "nt":
            try:
                os.chmod(self.state_dir, 0o700)
            except OSError:
                pass

        payload = json.dumps({"version": 1, "accounts": accounts}, indent=2) + "\n"
        fd, tmp_name = tempfile.mkstemp(prefix=".accounts.", suffix=".tmp", dir=str(self.state_dir))
        tmp_path = Path(tmp_name)
        try:
            if os.name != "nt":
                try:
                    os.fchmod(fd, 0o600)
                except OSError:
                    pass
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                try:
                    os.fsync(handle.fileno())
                except OSError:
                    pass
            os.replace(tmp_path, self.accounts_path)
            if os.name != "nt":
                try:
                    os.chmod(self.accounts_path, 0o600)
                except OSError:
                    pass
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    def _find_match(
        self,
        accounts: list[dict[str, Any]],
        query: str,
        provider: str | None = None,
    ) -> dict[str, Any] | None:
        q = (query or "").strip().lower()
        if not q:
            return None
        norm_prov = normalize_provider(provider) if provider else None
        pool = [
            a
            for a in accounts
            if norm_prov is None or normalize_provider(a.get("provider")) == norm_prov
        ]
        # 1. Exact alias match
        for a in pool:
            if str(a.get("alias") or "").strip().lower() == q:
                return a
        # 2. Exact username match
        for a in pool:
            uname = str(a.get("username") or "").strip().lower()
            if uname and uname == q:
                return a
        # 3. Label match
        for a in pool:
            labels = [str(lb).strip().lower() for lb in (a.get("labels") or [])]
            if q in labels:
                return a
        return None

    def list_accounts(self, provider: str | None = None) -> list[dict[str, Any]]:
        """List stored accounts as secret-safe dictionaries (never includes raw tokens)."""
        accounts = self._load_raw()
        norm_prov = normalize_provider(provider) if provider else None
        filtered = [
            a
            for a in accounts
            if norm_prov is None or normalize_provider(a.get("provider")) == norm_prov
        ]
        return [safe_dict(a, env_file=self.env_file) for a in filtered]

    def upsert_account(
        self,
        alias: str,
        provider: str = "huggingface",
        token: str | None = None,
        token_env: str | None = None,
        username: str = "",
        labels: list[str] | None = None,
        base_url: str = "",
        make_default: bool = False,
    ) -> dict[str, Any]:
        clean_alias = (alias or "").strip()
        if not clean_alias:
            raise ValueError("Account alias must be non-empty.")
        norm_prov = normalize_provider(provider)
        now = _utc_now_iso()
        accounts = self._load_raw()

        existing = next(
            (
                a
                for a in accounts
                if str(a.get("alias") or "").strip().lower() == clean_alias.lower()
                and normalize_provider(a.get("provider")) == norm_prov
            ),
            None,
        )

        same_provider = [a for a in accounts if normalize_provider(a.get("provider")) == norm_prov]
        has_default = any(bool(a.get("is_default")) for a in same_provider)

        if existing is not None:
            existing["alias"] = clean_alias
            existing["provider"] = norm_prov
            if username:
                existing["username"] = username.strip()
            if base_url:
                existing["base_url"] = base_url.strip()
            if labels is not None:
                merged = list(existing.get("labels") or []) + list(labels)
                existing["labels"] = _normalize_labels(merged)
            if token is not None and token.strip():
                existing["token"] = token.strip()
                if not token_env:
                    existing["token_env"] = None
            if token_env is not None and token_env.strip():
                existing["token_env"] = token_env.strip()
                if not (token and token.strip()):
                    existing["token"] = None
            existing["updated_at"] = now
            target = existing
        else:
            target = {
                "alias": clean_alias,
                "provider": norm_prov,
                "username": (username or "").strip(),
                "labels": _normalize_labels(labels),
                "base_url": (base_url or "").strip(),
                "token": token.strip() if (token and token.strip()) else None,
                "token_env": token_env.strip() if (token_env and token_env.strip()) else None,
                "added_at": now,
                "updated_at": now,
                "is_default": False,
            }
            accounts.append(target)

        if make_default or not has_default:
            for a in accounts:
                if normalize_provider(a.get("provider")) == norm_prov:
                    a["is_default"] = a is target

        self._save_raw(accounts)
        return safe_dict(target, env_file=self.env_file)

    def set_default_account(self, account: str, provider: str | None = None) -> dict[str, Any]:
        accounts = self._load_raw()
        target = self._find_match(accounts, account, provider=provider)
        if target is None:
            raise KeyError(f"Account '{account}' not found.")
        target_prov = normalize_provider(target.get("provider"))
        for a in accounts:
            if normalize_provider(a.get("provider")) == target_prov:
                a["is_default"] = a is target
        target["updated_at"] = _utc_now_iso()
        self._save_raw(accounts)
        return safe_dict(target, env_file=self.env_file)

    def add_label(self, account: str, label: str, provider: str | None = None) -> dict[str, Any]:
        clean_label = (label or "").strip()
        if not clean_label:
            raise ValueError("Label must be non-empty.")
        accounts = self._load_raw()
        target = self._find_match(accounts, account, provider=provider)
        if target is None:
            raise KeyError(f"Account '{account}' not found.")
        existing_labels = list(target.get("labels") or [])
        existing_labels.append(clean_label)
        target["labels"] = _normalize_labels(existing_labels)
        target["updated_at"] = _utc_now_iso()
        self._save_raw(accounts)
        return safe_dict(target, env_file=self.env_file)

    def remove_label(self, account: str, label: str, provider: str | None = None) -> dict[str, Any]:
        clean_label = (label or "").strip().lower()
        if not clean_label:
            raise ValueError("Label must be non-empty.")
        accounts = self._load_raw()
        target = self._find_match(accounts, account, provider=provider)
        if target is None:
            raise KeyError(f"Account '{account}' not found.")
        target["labels"] = [
            lb for lb in (target.get("labels") or []) if str(lb).strip().lower() != clean_label
        ]
        target["updated_at"] = _utc_now_iso()
        self._save_raw(accounts)
        return safe_dict(target, env_file=self.env_file)

    def remove_account(self, account: str, provider: str | None = None) -> dict[str, Any]:
        accounts = self._load_raw()
        target = self._find_match(accounts, account, provider=provider)
        if target is None:
            raise KeyError(f"Account '{account}' not found.")
        was_default = bool(target.get("is_default"))
        target_prov = normalize_provider(target.get("provider"))
        removed_safe = safe_dict(target, env_file=self.env_file)
        accounts = [a for a in accounts if a is not target]
        if was_default:
            for a in accounts:
                if normalize_provider(a.get("provider")) == target_prov:
                    a["is_default"] = True
                    break
        self._save_raw(accounts)
        return removed_safe

    def resolve_token_with_source(
        self,
        provider: str = "huggingface",
        account: str | None = None,
    ) -> tuple[str | None, str]:
        """Resolve a token and its safe source description following strict precedence.

        Resolution order for Hugging Face (and other providers):
        1. Explicit `account` argument, or `ROSHI_ACCOUNT` / `AGY_ACCOUNT` env var -> match stored
           account by alias, username, or label (case-insensitive).
        2. Active `os.environ` (`HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HUGGINGFACE_TOKEN`) — picks
           up Antigravity `auth.json` env delivery and shell exports.
        3. Default stored account in `accounts.json`.
        4. Safe key-value fallback from `~/.env`.
        """
        norm_prov = normalize_provider(provider)
        accounts = self._load_raw()

        # 1. Explicit account or ROSHI_ACCOUNT / AGY_ACCOUNT selector
        selected = (
            account
            or os.environ.get("ROSHI_ACCOUNT")
            or os.environ.get("AGY_ACCOUNT")
            or ""
        ).strip()
        if selected:
            match = self._find_match(accounts, selected, provider=norm_prov)
            if match is not None:
                tok = _extract_record_token(match, env_file=self.env_file)
                if tok:
                    return (tok, f"account:{match['alias']}")

        # 2. Active process environment (picks up Antigravity auth.json env delivery & exports)
        env_names = PROVIDER_ENV_VARS.get(norm_prov, ())
        for env_name in env_names:
            val = (os.environ.get(env_name) or "").strip()
            if val:
                return (val, f"env:{env_name}")

        # 3. Default stored account in accounts.json
        default_rec = next(
            (
                a
                for a in accounts
                if normalize_provider(a.get("provider")) == norm_prov and bool(a.get("is_default"))
            ),
            None,
        )
        if default_rec is not None:
            tok = _extract_record_token(default_rec, env_file=self.env_file)
            if tok:
                return (tok, f"default_account:{default_rec['alias']}")

        # 3b. Shared Roshi Environment PKCE OAuth vault (~/.roshi-environment-mcp/hf_auth.json)
        if norm_prov == "huggingface":
            env_hf_path = Path.home() / ".roshi-environment-mcp" / "hf_auth.json"
            if env_hf_path.exists():
                try:
                    rec = json.loads(env_hf_path.read_text(encoding="utf-8"))
                    if isinstance(rec, dict):
                        exp = rec.get("expires_at")
                        expired = bool(exp and time.time() >= float(exp))
                        tok = str(rec.get("access_token") or "").strip()
                        if tok and not expired:
                            uname = (rec.get("user") or {}).get("preferred_username") or "oauth"
                            return (tok, f"roshi_env_oauth:{uname}")
                except Exception:
                    pass

        # 4. Safe key-value fallback from ~/.env
        if env_names:
            dotenv_vals = parse_dotenv_file(self.env_file)
            for env_name in env_names:
                val = (dotenv_vals.get(env_name) or "").strip()
                if val:
                    return (val, f"dotenv:{self.env_file.name}:{env_name}")

        return (None, "none")

    def resolve_token(self, provider: str = "huggingface", account: str | None = None) -> str | None:
        """Resolve the active token for `provider` (internal use only; never log or return to users)."""
        tok, _ = self.resolve_token_with_source(provider=provider, account=account)
        return tok

    def accounts_summary(self, provider: str | None = None) -> dict[str, Any]:
        """Return a strictly secret-safe summary of accounts and active Hugging Face auth state."""
        items = self.list_accounts(provider=provider)
        hf_tok, hf_source = self.resolve_token_with_source("huggingface")
        return {
            "accounts": items,
            "count": len(items),
            "accounts_path": str(self.accounts_path),
            "active_account_selector": os.environ.get("ROSHI_ACCOUNT") or os.environ.get("AGY_ACCOUNT") or None,
            "hf_token_configured": bool(hf_tok),
            "hf_token_source": hf_source,
            "hf_token_preview": mask_token(hf_tok),
        }


# ---------------------------------------------------------------------------
# Module-level convenience functions using the default state directory
# ---------------------------------------------------------------------------


def _store(state_dir: Path | None = None, env_file: Path | None = None) -> AccountStore:
    return AccountStore(state_dir=state_dir, env_file=env_file)


def list_accounts(
    provider: str | None = None,
    *,
    state_dir: Path | None = None,
    env_file: Path | None = None,
) -> list[dict[str, Any]]:
    return _store(state_dir, env_file).list_accounts(provider=provider)


def upsert_account(
    alias: str,
    provider: str = "huggingface",
    token: str | None = None,
    token_env: str | None = None,
    username: str = "",
    labels: list[str] | None = None,
    base_url: str = "",
    make_default: bool = False,
    *,
    state_dir: Path | None = None,
    env_file: Path | None = None,
) -> dict[str, Any]:
    return _store(state_dir, env_file).upsert_account(
        alias=alias,
        provider=provider,
        token=token,
        token_env=token_env,
        username=username,
        labels=labels,
        base_url=base_url,
        make_default=make_default,
    )


def set_default_account(
    account: str,
    provider: str | None = None,
    *,
    state_dir: Path | None = None,
    env_file: Path | None = None,
) -> dict[str, Any]:
    return _store(state_dir, env_file).set_default_account(account=account, provider=provider)


def add_label(
    account: str,
    label: str,
    provider: str | None = None,
    *,
    state_dir: Path | None = None,
    env_file: Path | None = None,
) -> dict[str, Any]:
    return _store(state_dir, env_file).add_label(account=account, label=label, provider=provider)


def remove_label(
    account: str,
    label: str,
    provider: str | None = None,
    *,
    state_dir: Path | None = None,
    env_file: Path | None = None,
) -> dict[str, Any]:
    return _store(state_dir, env_file).remove_label(account=account, label=label, provider=provider)


def remove_account(
    account: str,
    provider: str | None = None,
    *,
    state_dir: Path | None = None,
    env_file: Path | None = None,
) -> dict[str, Any]:
    return _store(state_dir, env_file).remove_account(account=account, provider=provider)


def resolve_token(
    provider: str = "huggingface",
    account: str | None = None,
    *,
    state_dir: Path | None = None,
    env_file: Path | None = None,
) -> str | None:
    return _store(state_dir, env_file).resolve_token(provider=provider, account=account)
