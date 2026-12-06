"""Tests for unified multi-account credential management, secret masking, CLI/MCP tools, and auth.json."""

from __future__ import annotations

import io
import json
import os
import threading
from pathlib import Path

import httpx
import pytest

from model_manager_mcp import __version__
from model_manager_mcp.accounts import AccountStore, mask_token, parse_dotenv_file, safe_dict
from model_manager_mcp.cli import main as cli_main
from model_manager_mcp.config import ManagerConfig, get_hf_token
from model_manager_mcp.daemon import DaemonCore, build_http_server
from model_manager_mcp.dashboard import DASHBOARD_HTML
from model_manager_mcp.server import list_accounts as mcp_list_accounts
from model_manager_mcp.server import manage_accounts as mcp_manage_accounts

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _clean_auth_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Isolate every test from the host environment's tokens and real ~/.roshi-model-manager-mcp."""
    for var in (
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "HUGGINGFACE_TOKEN",
        "ROSHI_ACCOUNT",
        "AGY_ACCOUNT",
        "OPENAI_API_KEY",
        "CIVITAI_API_KEY",
        "HF_WORK_TEST_TOKEN",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("ROSHI_MODEL_STATE_DIR", str(tmp_path / "state"))
    # Isolate from any real host ~/.roshi-environment-mcp/hf_auth.json PKCE OAuth file.
    fake_home = tmp_path / "fake_home"
    fake_home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))


def test_account_crud_and_default_switching(tmp_path: Path) -> None:
    store = AccountStore(state_dir=tmp_path / "state", env_file=tmp_path / ".env")
    raw_personal = "hf_personalSecretToken1234"
    raw_work = "hf_workSecretToken9876"

    # First account automatically becomes default
    acc1 = store.upsert_account(
        alias="personal",
        provider="huggingface",
        token=raw_personal,
        username="roshi-home",
        labels=["home", "gated"],
    )
    assert acc1["alias"] == "personal"
    assert acc1["provider"] == "huggingface"
    assert acc1["username"] == "roshi-home"
    assert acc1["labels"] == ["home", "gated"]
    assert acc1["is_default"] is True
    assert acc1["token_configured"] is True
    assert acc1["token_preview"] == "hf_...1234"
    assert raw_personal not in json.dumps(acc1)

    # Second account without make_default keeps first as default
    acc2 = store.upsert_account(
        alias="work",
        provider="huggingface",
        token=raw_work,
        username="roshi-org",
        labels=["org"],
        make_default=False,
    )
    assert acc2["is_default"] is False
    assert acc2["token_preview"] == "hf_...9876"

    # Switch default by label (case-insensitive)
    switched = store.set_default_account("ORG")
    assert switched["alias"] == "work"
    assert switched["is_default"] is True
    all_accs = {a["alias"]: a for a in store.list_accounts()}
    assert all_accs["work"]["is_default"] is True
    assert all_accs["personal"]["is_default"] is False

    # Custom endpoint provider coexists cleanly with independent default
    custom = store.upsert_account(
        alias="local-gw",
        provider="openai",
        token="sk-customEndpointKey5555",
        base_url="http://127.0.0.1:4000/v1",
    )
    assert custom["provider"] == "openai"
    assert custom["is_default"] is True
    assert len(store.list_accounts(provider="huggingface")) == 2
    assert len(store.list_accounts(provider="openai")) == 1

    # Removing default HF account promotes remaining HF account to default
    removed = store.remove_account("work", provider="huggingface")
    assert removed["alias"] == "work"
    assert raw_work not in json.dumps(removed)
    remaining_hf = store.list_accounts(provider="huggingface")
    assert len(remaining_hf) == 1
    assert remaining_hf[0]["alias"] == "personal"
    assert remaining_hf[0]["is_default"] is True


def test_labels_and_lookup_by_alias_username_label(tmp_path: Path) -> None:
    store = AccountStore(state_dir=tmp_path / "state", env_file=tmp_path / ".env")
    tok = "hf_researchTeamTokenABCD"
    store.upsert_account(alias="lab", token=tok, username="dr-roshi", labels=["research"])

    updated = store.add_label("lab", "gated-llama")
    assert updated["labels"] == ["research", "gated-llama"]
    # Case-insensitive duplicate ignored
    updated = store.add_label("lab", "RESEARCH")
    assert updated["labels"] == ["research", "gated-llama"]

    # Resolve by alias, username, and label (case-insensitive)
    assert store.resolve_token("huggingface", account="LAB") == tok
    assert store.resolve_token("huggingface", account="DR-ROSHI") == tok
    assert store.resolve_token("huggingface", account="Gated-Llama") == tok

    # Remove label
    after_rm = store.remove_label("lab", "GATED-LLAMA")
    assert after_rm["labels"] == ["research"]
    # Label no longer resolves as explicit selector; falls back to default (same account here)
    store.upsert_account(alias="other", token="hf_otherDefaultTokenZZZZ", make_default=True)
    assert store.resolve_token("huggingface", account="gated-llama") == "hf_otherDefaultTokenZZZZ"


def test_resolution_precedence_env_selectors_and_dotenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# User secrets\n"
        'export HF_TOKEN="hf_dotenvFallbackToken0001"\n'
        "HUGGING_FACE_HUB_TOKEN=hf_dotenvSecondary0002 # comment\n",
        encoding="utf-8",
    )
    store = AccountStore(state_dir=tmp_path / "state", env_file=env_file)

    # Step 4: ~/.env fallback when no stored accounts and no process env
    tok, src = store.resolve_token_with_source("huggingface")
    assert tok == "hf_dotenvFallbackToken0001"
    assert src.startswith("dotenv:")

    # Step 3: Default stored account beats ~/.env
    store.upsert_account(alias="default-acct", token="hf_storedDefaultToken1111", make_default=True)
    store.upsert_account(alias="work-acct", token="hf_storedWorkToken2222", labels=["work"])
    tok, src = store.resolve_token_with_source("huggingface")
    assert tok == "hf_storedDefaultToken1111"
    assert src == "default_account:default-acct"

    # Step 2: Active os.environ (e.g. Antigravity auth.json delivery) beats default stored account
    monkeypatch.setenv("HF_TOKEN", "hf_activeEnvToken3333")
    tok, src = store.resolve_token_with_source("huggingface")
    assert tok == "hf_activeEnvToken3333"
    assert src == "env:HF_TOKEN"

    # Step 1a: AGY_ACCOUNT matching stored account beats ambient HF_TOKEN
    monkeypatch.setenv("AGY_ACCOUNT", "work")
    tok, src = store.resolve_token_with_source("huggingface")
    assert tok == "hf_storedWorkToken2222"
    assert src == "account:work-acct"

    # Step 1b: ROSHI_ACCOUNT takes precedence over AGY_ACCOUNT
    monkeypatch.setenv("ROSHI_ACCOUNT", "default-acct")
    tok, src = store.resolve_token_with_source("huggingface")
    assert tok == "hf_storedDefaultToken1111"
    assert src == "account:default-acct"

    # Step 1c: Explicit account argument overrides both env vars
    tok, src = store.resolve_token_with_source("huggingface", account="work-acct")
    assert tok == "hf_storedWorkToken2222"
    assert src == "account:work-acct"

    # Step 1 -> Step 2 fallthrough when AGY_ACCOUNT is an Antigravity-managed account not in accounts.json
    monkeypatch.delenv("ROSHI_ACCOUNT", raising=False)
    monkeypatch.setenv("AGY_ACCOUNT", "antigravity-cloud-account")
    tok, src = store.resolve_token_with_source("huggingface")
    assert tok == "hf_activeEnvToken3333"
    assert src == "env:HF_TOKEN"


def test_token_env_reference_and_get_hf_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_dir = tmp_path / "state"
    env_file = tmp_path / ".env"
    store = AccountStore(state_dir=state_dir, env_file=env_file)

    store.upsert_account(alias="envref", token_env="HF_WORK_TEST_TOKEN", make_default=True)
    # Not configured until env var exists
    assert store.list_accounts()[0]["token_configured"] is False
    assert get_hf_token(state_dir=state_dir, env_file=env_file) is None

    monkeypatch.setenv("HF_WORK_TEST_TOKEN", "hf_envRefSecretToken7777")
    listed = store.list_accounts()[0]
    assert listed["token_configured"] is True
    assert listed["token_preview"] == "hf_...7777"
    assert listed["storage_mode"] == "env_ref"
    assert "hf_envRefSecretToken7777" not in json.dumps(listed)
    assert get_hf_token(state_dir=state_dir, env_file=env_file) == "hf_envRefSecretToken7777"


def test_strict_secret_masking_everywhere(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    secret = "hf_SUPER_SECRET_RAW_TOKEN_9876543210"
    state_dir = tmp_path / "state"
    store = AccountStore(state_dir=state_dir, env_file=tmp_path / ".env")
    store.upsert_account(alias="secret-acct", token=secret, labels=["private"])

    assert mask_token(secret) == "hf_...3210"
    assert mask_token("short") == "***"
    assert mask_token("") is None

    # safe_dict / list_accounts / accounts_summary
    raw_records = json.loads((state_dir / "accounts.json").read_text(encoding="utf-8"))["accounts"]
    sd = safe_dict(raw_records[0])
    assert "token" not in sd
    assert secret not in json.dumps(sd)
    assert secret not in json.dumps(store.list_accounts())
    assert secret not in json.dumps(store.accounts_summary())

    # ManagerConfig.to_safe_dict()
    cfg = ManagerConfig(state_dir=state_dir, vault_dir=tmp_path / "vault", cache_dir=tmp_path / "cache")
    cfg_safe = cfg.to_safe_dict()
    assert cfg_safe["hf_token_configured"] is True
    assert cfg_safe["hf_token_preview"] == "hf_...3210"
    assert secret not in json.dumps(cfg_safe)

    # MCP tools list_accounts / manage_accounts
    mcp_list_out = mcp_list_accounts()
    assert secret not in mcp_list_out
    assert "hf_...3210" in mcp_list_out

    mcp_add_out = mcp_manage_accounts(
        action="add",
        alias="second-acct",
        token="hf_ANOTHER_SECRET_TOKEN_4444",
        label="staging",
    )
    assert "hf_ANOTHER_SECRET_TOKEN_4444" not in mcp_add_out
    assert "hf_...4444" in mcp_add_out

    # CLI accounts commands (including hidden getpass prompt & --token-stdin)
    monkeypatch.setattr("getpass.getpass", lambda _prompt: "hf_HIDDEN_PROMPT_TOKEN_5555")
    assert cli_main(["accounts", "add", "cli-prompted", "--label", "cli"]) == 0
    out_prompt = capsys.readouterr().out
    assert "hf_HIDDEN_PROMPT_TOKEN_5555" not in out_prompt
    assert "hf_...5555" in out_prompt

    monkeypatch.setattr("sys.stdin", io.StringIO("hf_STDIN_SECRET_TOKEN_6666\n"))
    assert cli_main(["accounts", "add", "cli-stdin", "--token-stdin", "--default"]) == 0
    out_stdin = capsys.readouterr().out
    assert "hf_STDIN_SECRET_TOKEN_6666" not in out_stdin
    assert "hf_...6666" in out_stdin

    assert cli_main(["accounts", "list"]) == 0
    out_list = capsys.readouterr().out
    for raw in (
        secret,
        "hf_ANOTHER_SECRET_TOKEN_4444",
        "hf_HIDDEN_PROMPT_TOKEN_5555",
        "hf_STDIN_SECRET_TOKEN_6666",
    ):
        assert raw not in out_list

    assert cli_main(["accounts", "label", "cli-stdin", "prod"]) == 0
    assert "prod" in capsys.readouterr().out
    assert cli_main(["accounts", "unlabel", "cli-stdin", "prod"]) == 0
    assert "prod" not in json.loads(capsys.readouterr().out)["account"]["labels"]
    assert cli_main(["accounts", "default", "cli-prompted"]) == 0
    assert json.loads(capsys.readouterr().out)["account"]["is_default"] is True
    assert cli_main(["accounts", "remove", "cli-stdin"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "removed"


def test_parse_dotenv_file_handles_formats(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n"
        "# comment line\n"
        "export HF_TOKEN='hf_singleQuoted1234'\n"
        'OTHER_KEY="value with spaces"\n'
        "PLAIN_KEY=plainval # trailing comment\n"
        "MALFORMED_LINE_WITHOUT_EQUALS\n",
        encoding="utf-8",
    )
    parsed = parse_dotenv_file(env_file)
    assert parsed["HF_TOKEN"] == "hf_singleQuoted1234"
    assert parsed["OTHER_KEY"] == "value with spaces"
    assert parsed["PLAIN_KEY"] == "plainval"
    assert "MALFORMED_LINE_WITHOUT_EQUALS" not in parsed


def test_auth_json_valid_and_huggingface_only() -> None:
    auth_path = REPO_ROOT / "auth.json"
    assert auth_path.exists(), "auth.json must exist at repository root"
    data = json.loads(auth_path.read_text(encoding="utf-8"))
    providers = data.get("providers")
    assert isinstance(providers, dict)
    assert list(providers.keys()) == ["huggingface"]
    assert "civitai" not in providers
    assert "civitai" not in auth_path.read_text(encoding="utf-8").lower()

    hf = providers["huggingface"]
    assert hf["type"] == "api_key"
    assert hf["optional"] is True
    assert hf["delivery"] == "env"
    assert hf["env"] == {"HF_TOKEN": "{key}"}
    assert hf["domains"] == [
        "huggingface.co",
        "cdn-lfs.huggingface.co",
        "cdn-lfs-us-1.huggingface.co",
    ]
    assert hf["setupUrl"] == "https://roshi.env.local/setup/hf"
    assert isinstance(hf.get("setupInstructions"), str) and hf["setupInstructions"].strip()


def test_version_consistency_across_manifests() -> None:
    assert __version__ == "0.3.0"
    assert f'version = "{__version__}"' in (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert json.loads((REPO_ROOT / "plugin.json").read_text(encoding="utf-8"))["version"] == __version__
    server_json = json.loads((REPO_ROOT / "server.json").read_text(encoding="utf-8"))
    assert server_json["version"] == __version__
    assert server_json["packages"][0]["version"] == __version__
    assert (
        json.loads((REPO_ROOT / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))["version"]
        == __version__
    )
    mkt = json.loads((REPO_ROOT / ".claude-plugin" / "marketplace.json").read_text(encoding="utf-8"))
    assert mkt["metadata"]["version"] == __version__
    assert mkt["plugins"][0]["version"] == __version__
    assert (
        json.loads((REPO_ROOT / ".codex-plugin" / "plugin.json").read_text(encoding="utf-8"))["version"]
        == __version__
    )


def test_daemon_accounts_api_and_dashboard_awareness(tmp_path: Path) -> None:
    cfg = ManagerConfig(
        vault_dir=tmp_path / "vault",
        state_dir=tmp_path / "state",
        cache_dir=tmp_path / "cache",
        daemon_host="127.0.0.1",
        daemon_port=0,
    )
    cfg.ensure_dirs()
    core = DaemonCore(cfg)
    srv = build_http_server(core, host="127.0.0.1", port=0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    raw_secret = "hf_DAEMON_HTTP_SECRET_8899"
    try:
        base = f"http://127.0.0.1:{port}"
        with httpx.Client(trust_env=False, timeout=5.0) as hc:
            r_add = hc.post(
                f"{base}/api/v1/accounts",
                json={
                    "action": "upsert",
                    "alias": "daemon-hf",
                    "provider": "huggingface",
                    "token": raw_secret,
                    "labels": ["gated"],
                    "make_default": True,
                },
            )
            assert r_add.status_code == 200
            assert raw_secret not in r_add.text
            assert r_add.json()["account"]["token_preview"] == "hf_...8899"

            r_get = hc.get(f"{base}/api/v1/accounts")
            assert r_get.status_code == 200
            assert raw_secret not in r_get.text
            body = r_get.json()
            assert body["hf_token_configured"] is True
            assert body["hf_token_preview"] == "hf_...8899"
            assert body["count"] == 1

            r_health = hc.get(f"{base}/api/v1/health")
            assert r_health.status_code == 200
            assert r_health.json()["dashboard_url"] == "https://roshi.models.local"

            r_html = hc.get(f"{base}/")
            assert r_html.status_code == 200
            assert "/api/v1/accounts" in r_html.text
            assert "Hugging Face Accounts" in DASHBOARD_HTML
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=2.0)


def test_canonical_https_urls_and_local_ca_helpers() -> None:
    from model_manager_mcp.client import integration_snippets
    from model_manager_mcp.roshi_ecosystem import (
        AGENT_BOARD_URL,
        ENVIRONMENT_MANAGER_URL,
        MODEL_MANAGER_URL,
        ONE_LEGAL_URL,
        SERVER_MANAGER_URL,
        SPEECH_DAEMON_URL,
        build_local_ssl_context,
        internal_fallback_url,
    )

    cfg = ManagerConfig()
    assert cfg.daemon_base_url == "https://roshi.models.local"
    assert cfg.candidate_daemon_urls()[0] == "https://roshi.models.local"
    assert SERVER_MANAGER_URL == "https://roshi.servers.local"
    assert MODEL_MANAGER_URL == "https://roshi.models.local"
    assert AGENT_BOARD_URL == "https://roshi.board.local"
    assert SPEECH_DAEMON_URL == "https://roshi.speech.local"
    assert ENVIRONMENT_MANAGER_URL == "https://roshi.env.local"
    assert ONE_LEGAL_URL == "https://roshi.onelegal.local"
    snippets = integration_snippets()
    assert "https://roshi.models.local" in snippets["register_sibling_model_python"]
    assert "https://roshi.speech.local" in snippets["register_sibling_model_python"]
    assert "127.0.0.1" not in snippets["register_sibling_model_python"]
    fb = internal_fallback_url("https://roshi.models.local/api/v1/health")
    assert fb is not None and fb.endswith(":8780/api/v1/health")
    assert build_local_ssl_context() is not None
