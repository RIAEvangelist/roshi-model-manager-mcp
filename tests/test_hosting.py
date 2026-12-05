"""Comprehensive tests for Local-Only / Intranet (LAN) hosting in Roshi's Model Manager MCP."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any

import httpx
import pytest

from model_manager_mcp.cli import main as cli_main
from model_manager_mcp.config import ManagerConfig, load_config
from model_manager_mcp.daemon import DaemonCore, build_http_server
from model_manager_mcp.dashboard import DASHBOARD_HTML
from model_manager_mcp.hosting import (
    detect_lan_ipv4_addresses,
    get_hosting_info,
    is_loopback_address,
    is_request_loopback,
    is_rfc1918_ipv4,
    load_hosting_config,
    mask_token,
    set_hosting_mode,
)
from model_manager_mcp.server import manage_hosting as mcp_manage_hosting


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Isolate every test from host ~/.roshi-model-manager-mcp and live Server Manager."""
    for var in (
        "ROSHI_MODEL_STATE_DIR",
        "ROSHI_MODEL_VAULT",
        "ROSHI_MODEL_CACHE_DIR",
        "ROSHI_MODEL_DAEMON_HOST",
        "ROSHI_MODEL_DAEMON_PORT",
        "ROSHI_MODEL_DAEMON_TOKEN",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("ROSHI_MODEL_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("ROSHI_MODEL_VAULT", str(tmp_path / "vault"))
    monkeypatch.setenv("ROSHI_MODEL_CACHE_DIR", str(tmp_path / "cache"))
    # Avoid contacting any real Server Manager daemon during unit tests unless explicitly tested.
    monkeypatch.setattr("model_manager_mcp.hosting.notify_server_manager", lambda **kwargs: False)


def _start_test_server(tmp_path: Path, *, require_auth: bool = False):
    cfg = ManagerConfig(
        vault_dir=tmp_path / "vault",
        state_dir=tmp_path / "state",
        cache_dir=tmp_path / "cache",
        daemon_host="127.0.0.1",
        daemon_port=0,
    )
    cfg.ensure_dirs()
    core = DaemonCore(cfg)
    srv = build_http_server(core, host="127.0.0.1", port=0, require_auth=require_auth)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{port}", core


def test_hosting_helpers_and_rfc1918_detection() -> None:
    assert is_rfc1918_ipv4("192.168.1.42") is True
    assert is_rfc1918_ipv4("10.0.0.5") is True
    assert is_rfc1918_ipv4("172.16.0.1") is True
    assert is_rfc1918_ipv4("172.31.255.254") is True
    assert is_rfc1918_ipv4("172.32.0.1") is False
    assert is_rfc1918_ipv4("127.0.0.1") is False
    assert is_rfc1918_ipv4("169.254.1.10") is False
    assert is_rfc1918_ipv4("8.8.8.8") is False
    assert is_rfc1918_ipv4("not-an-ip") is False

    lan_ips = detect_lan_ipv4_addresses()
    assert isinstance(lan_ips, list)
    for ip in lan_ips:
        assert is_rfc1918_ipv4(ip)

    assert is_loopback_address("127.0.0.1") is True
    assert is_loopback_address("::1") is True
    assert is_loopback_address("::ffff:127.0.0.1") is True
    assert is_loopback_address("192.168.1.20") is False

    assert is_request_loopback("127.0.0.1", {}) is True
    assert is_request_loopback("127.0.0.1", {"X-Forwarded-For": "192.168.1.50"}) is False
    assert is_request_loopback("127.0.0.1", {"X-Real-IP": "10.0.0.9"}) is False
    assert is_request_loopback("192.168.1.50", {}) is False

    assert mask_token("") == ""
    assert mask_token("rsh_abcdefghijklmnopqrstuvwxyz") == "rsh_...wxyz"


def test_hosting_mode_persistence_sync_and_secret_masking(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    monkeypatch.setattr("model_manager_mcp.hosting.detect_lan_ipv4_addresses", lambda: ["192.168.1.88"])

    synced_calls: list[dict[str, Any]] = []

    def _fake_notify(*, mode: str, bind_host: str, port: int) -> bool:
        synced_calls.append({"mode": mode, "bind_host": bind_host, "port": port})
        return True

    monkeypatch.setattr("model_manager_mcp.hosting.notify_server_manager", _fake_notify)

    # Default state is strictly local_only
    info0 = get_hosting_info(state_dir=state_dir, port=8780)
    assert info0["service"] == "models"
    assert info0["mode"] == "local_only"
    assert info0["intranet_enabled"] is False
    assert info0["canonical_url"] == "https://roshi.models.local/"
    assert info0["intranet_urls"] == []
    assert info0["token_configured"] is False
    assert "bearer_token" not in info0

    # Enable intranet -> generates rsh_ token, binds 0.0.0.0, notifies Server Manager
    info1 = set_hosting_mode(mode="intranet", require_auth=True, state_dir=state_dir)
    assert info1["mode"] == "intranet"
    assert info1["intranet_enabled"] is True
    assert info1["bind_host"] == "0.0.0.0"
    assert info1["auth_required"] is True
    assert info1["token_configured"] is True
    assert info1["token_preview"].startswith("rsh_...")
    assert info1["server_manager_synced"] is True
    assert info1["intranet_urls"] == ["https://roshi.models.local/", "http://192.168.1.88:8780/"]
    assert "bearer_token" not in info1
    assert synced_calls[-1] == {"mode": "intranet", "bind_host": "0.0.0.0", "port": 8780}

    raw_cfg = load_hosting_config(state_dir)
    raw_token1 = raw_cfg["bearer_token"]
    assert raw_token1.startswith("rsh_")
    assert raw_token1 not in json.dumps(info1)

    # Verify load_config reflects hosting.json bind host and token
    loaded_cfg = load_config()
    assert loaded_cfg.daemon_host == "0.0.0.0"
    assert loaded_cfg.daemon_token == raw_token1

    # Rotate token -> changes token, still masked in return value
    info2 = set_hosting_mode(mode="intranet", rotate_token=True, state_dir=state_dir)
    raw_token2 = load_hosting_config(state_dir)["bearer_token"]
    assert raw_token2.startswith("rsh_")
    assert raw_token2 != raw_token1
    assert raw_token2 not in json.dumps(info2)
    assert info2["token_preview"] == mask_token(raw_token2)

    # Switch back to local_only -> updates settings & Server Manager
    info3 = set_hosting_mode(mode="local_only", state_dir=state_dir)
    assert info3["mode"] == "local_only"
    assert info3["intranet_enabled"] is False
    assert info3["bind_host"] == "127.0.0.1"
    assert info3["intranet_urls"] == []
    assert synced_calls[-1] == {"mode": "local_only", "bind_host": "127.0.0.1", "port": 8780}
    assert load_config().daemon_host == "127.0.0.1"

    with pytest.raises(ValueError):
        set_hosting_mode(mode="exposed_internet", state_dir=state_dir)


def test_http_hosting_endpoints_loopback_reveal_and_non_loopback_auth(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("model_manager_mcp.hosting.detect_lan_ipv4_addresses", lambda: ["192.168.1.55"])
    srv, base, _ = _start_test_server(tmp_path)
    try:
        with httpx.Client(trust_env=False, timeout=5.0) as client:
            # 1. Initial GET /api/v1/hosting -> local_only, no raw token
            r0 = client.get(f"{base}/api/v1/hosting")
            assert r0.status_code == 200
            d0 = r0.json()
            assert d0["mode"] == "local_only"
            assert d0["canonical_url"] == "https://roshi.models.local/"
            assert "bearer_token" not in d0

            # 2. POST /api/v1/hosting from loopback -> enable intranet
            r1 = client.post(f"{base}/api/v1/hosting", json={"mode": "intranet", "require_auth": True})
            assert r1.status_code == 200
            d1 = r1.json()
            assert d1["mode"] == "intranet"
            assert d1["intranet_enabled"] is True
            assert d1["auth_required"] is True
            assert d1["token_configured"] is True
            assert "bearer_token" not in d1

            # 3. GET /api/v1/hosting without reveal_token -> masked only
            r2 = client.get(f"{base}/api/v1/hosting")
            assert r2.status_code == 200
            assert "bearer_token" not in r2.json()

            # 4. GET /api/v1/hosting?reveal_token=1 from strictly loopback -> returns raw token
            r3 = client.get(f"{base}/api/v1/hosting?reveal_token=1")
            assert r3.status_code == 200
            d3 = r3.json()
            raw_tok = d3.get("bearer_token", "")
            assert raw_tok.startswith("rsh_")
            assert d3["token_preview"] == mask_token(raw_tok)

            # 5. Simulated non-loopback LAN client (via X-Forwarded-For):
            lan_hdrs = {"X-Forwarded-For": "192.168.1.99"}

            # Without Bearer token -> 401 on GET /api/v1/hosting, POST /api/v1/hosting, and GET /api/v1/status
            assert client.get(f"{base}/api/v1/hosting?reveal_token=1", headers=lan_hdrs).status_code == 401
            assert client.post(f"{base}/api/v1/hosting", json={"mode": "local_only"}, headers=lan_hdrs).status_code == 401
            assert client.get(f"{base}/api/v1/status", headers=lan_hdrs).status_code == 401

            # With invalid Bearer token -> 401
            bad_lan_hdrs = {**lan_hdrs, "Authorization": "Bearer rsh_wrongtoken"}
            assert client.post(f"{base}/api/v1/hosting", json={"mode": "local_only"}, headers=bad_lan_hdrs).status_code == 401

            # With valid Bearer token -> GET /api/v1/hosting?reveal_token=1 succeeds 200 BUT NEVER leaks raw token!
            auth_lan_hdrs = {**lan_hdrs, "Authorization": f"Bearer {raw_tok}"}
            r_lan_get = client.get(f"{base}/api/v1/hosting?reveal_token=1", headers=auth_lan_hdrs)
            assert r_lan_get.status_code == 200
            assert "bearer_token" not in r_lan_get.json()
            assert raw_tok not in r_lan_get.text

            # With valid Bearer token -> GET /api/v1/status succeeds 200
            assert client.get(f"{base}/api/v1/status", headers=auth_lan_hdrs).status_code == 200

            # With valid Bearer token -> POST /api/v1/hosting succeeds 200 (rotate token)
            r_lan_rot = client.post(
                f"{base}/api/v1/hosting",
                json={"mode": "intranet", "rotate_token": True},
                headers=auth_lan_hdrs,
            )
            assert r_lan_rot.status_code == 200
            assert "bearer_token" not in r_lan_rot.json()

            # Old token is now rejected immediately on LAN!
            assert client.get(f"{base}/api/v1/status", headers=auth_lan_hdrs).status_code == 401

            # Invalid mode returns 400
            r_bad = client.post(f"{base}/api/v1/hosting", json={"mode": "bogus"})
            assert r_bad.status_code == 400
    finally:
        srv.shutdown()
        srv.server_close()


def test_mcp_manage_hosting_restarts_daemon_when_running(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    monkeypatch.setattr("model_manager_mcp.server.is_daemon_running", lambda cfg: (True, {"pid": 12345}))
    monkeypatch.setattr("model_manager_mcp.server.stop_daemon_background", lambda cfg: calls.append("stop") or {"status": "stopped"})
    monkeypatch.setattr("model_manager_mcp.server.start_daemon_background", lambda cfg: calls.append("start") or {"status": "started"})

    st0 = json.loads(mcp_manage_hosting(action="status"))
    assert st0["mode"] == "local_only"
    assert st0["daemon_running"] is True
    assert "bearer_token" not in st0

    en = json.loads(mcp_manage_hosting(action="enable_intranet"))
    assert en["mode"] == "intranet"
    assert en["daemon_restarted"] is True
    assert en["token_configured"] is True
    assert "bearer_token" not in en
    assert calls == ["stop", "start"]

    rot = json.loads(mcp_manage_hosting(action="rotate_token"))
    assert rot["token_rotated"] is True
    assert "bearer_token" not in rot

    dis = json.loads(mcp_manage_hosting(action="disable_intranet"))
    assert dis["mode"] == "local_only"
    assert dis["daemon_restarted"] is True
    assert calls == ["stop", "start", "stop", "start"]


def test_cli_hosting_subcommands(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr("model_manager_mcp.cli.is_daemon_running", lambda cfg: (False, {}))

    assert cli_main(["hosting", "status"]) == 0
    out0 = json.loads(capsys.readouterr().out)
    assert out0["mode"] == "local_only"
    assert "bearer_token" not in out0

    assert cli_main(["hosting", "enable-intranet"]) == 0
    out1 = json.loads(capsys.readouterr().out)
    assert out1["mode"] == "intranet"
    assert out1["token_configured"] is True
    raw1 = load_hosting_config(load_config().state_dir)["bearer_token"]
    assert raw1 not in json.dumps(out1)

    assert cli_main(["hosting", "rotate-token"]) == 0
    out2 = json.loads(capsys.readouterr().out)
    assert out2["token_rotated"] is True
    raw2 = load_hosting_config(load_config().state_dir)["bearer_token"]
    assert raw2 != raw1
    assert raw2 not in json.dumps(out2)

    assert cli_main(["hosting", "disable-intranet"]) == 0
    out3 = json.loads(capsys.readouterr().out)
    assert out3["mode"] == "local_only"


def test_dashboard_includes_hosting_controls() -> None:
    assert "Hosting &amp; Intranet (LAN) Access" in DASHBOARD_HTML
    assert "/api/v1/hosting" in DASHBOARD_HTML
    assert "Enable Intranet Access" in DASHBOARD_HTML
    assert "Switch to Local Only" in DASHBOARD_HTML
    assert "Reveal Token" in DASHBOARD_HTML
    assert "Rotate Token" in DASHBOARD_HTML
    assert "Copy Connect Info" in DASHBOARD_HTML
