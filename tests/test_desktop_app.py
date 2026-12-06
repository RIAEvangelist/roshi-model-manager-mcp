"""Tests for Rule 12 Native Chromeless Desktop App Dashboard & PWA support in Roshi's Model Manager MCP."""

from __future__ import annotations

import json
import os
import sys
import threading
from pathlib import Path
from typing import Any

import httpx
import pytest

from model_manager_mcp.cli import main as cli_main
from model_manager_mcp.config import CANONICAL_DAEMON_HOSTNAME, ManagerConfig
from model_manager_mcp.daemon import DaemonCore, build_http_server
from model_manager_mcp.dashboard import DASHBOARD_HTML
from model_manager_mcp.desktop_app import (
    SERVICE_WORKER_JS,
    build_manifest_json,
    convert_png_to_ico,
    dismiss_app_install_prompt,
    find_app_mode_browser,
    find_installed_pwa_or_app,
    get_app_install_status,
    get_desktop_session_info,
    install_local_desktop_app,
    load_app_install_state,
    open_dashboard_window,
    render_app_install_widget,
)
from model_manager_mcp.server import open_dashboard as mcp_open_dashboard

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_NAME = "Roshi's Model Manager"
SHORT_NAME = "Roshi Models"
CANONICAL_URL = f"https://{CANONICAL_DAEMON_HOSTNAME}/"


@pytest.fixture(autouse=True)
def _isolate_desktop_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Isolate every test from host Start Menu, Desktop, HOME, and ~/.roshi-model-manager-mcp."""
    fake_home = tmp_path / "home"
    fake_appdata = tmp_path / "appdata"
    (fake_home / "Desktop").mkdir(parents=True, exist_ok=True)
    fake_appdata.mkdir(parents=True, exist_ok=True)

    monkeypatch.setenv("ROSHI_MODEL_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("ROSHI_MODEL_VAULT", str(tmp_path / "vault"))
    monkeypatch.setenv("ROSHI_MODEL_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("APPDATA", str(fake_appdata))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("XDG_DATA_HOME", str(fake_home / ".local" / "share"))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    monkeypatch.setattr("model_manager_mcp.hosting.notify_server_manager", lambda **kwargs: False)


def _start_test_server(tmp_path: Path):
    cfg = ManagerConfig(
        vault_dir=tmp_path / "vault",
        state_dir=tmp_path / "state",
        cache_dir=tmp_path / "cache",
        daemon_host="127.0.0.1",
        daemon_port=0,
    )
    cfg.ensure_dirs()
    core = DaemonCore(cfg)
    srv = build_http_server(core, host="127.0.0.1", port=0, require_auth=False)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, port, f"http://127.0.0.1:{port}", core


def test_manifest_sw_widget_and_dashboard_injection() -> None:
    manifest = build_manifest_json(
        app_name=APP_NAME,
        short_name=SHORT_NAME,
        description="Local model manager",
        canonical_url=CANONICAL_URL,
    )
    assert manifest["name"] == APP_NAME
    assert manifest["short_name"] == SHORT_NAME
    assert manifest["display"] == "standalone"
    assert manifest["background_color"] == "#08101c"
    assert any(ic["src"] == "/assets/logo.png" for ic in manifest["icons"])

    assert "roshi-local-app" in SERVICE_WORKER_JS
    assert "/api/" in SERVICE_WORKER_JS

    widget = render_app_install_widget(APP_NAME, CANONICAL_URL)
    assert f"Install {APP_NAME} as a Local Desktop App" in widget or "Install Roshi&#x27;s Model Manager as a Local Desktop App" in widget
    assert "beforeinstallprompt" in widget
    assert "/api/v1/app/install" in widget
    assert "/api/v1/app/dismiss-install" in widget
    assert "/api/v1/app/status" in widget
    assert "roshiAppInstallPill" in widget

    assert '<link rel="manifest" href="/manifest.webmanifest" />' in DASHBOARD_HTML
    assert "roshiAppInstallBackdrop" in DASHBOARD_HTML
    assert "roshiAppInstallPill" in DASHBOARD_HTML


def test_convert_png_to_ico_and_session_browser_helpers(tmp_path: Path) -> None:
    logo = REPO_ROOT / "assets" / "logo.png"
    assert logo.exists()
    ico_out = convert_png_to_ico(logo, tmp_path / "app_icon.ico")
    assert ico_out is not None and ico_out.exists()
    raw = ico_out.read_bytes()
    assert raw[:4] == b"\x00\x00\x01\x00"  # ICO header signature

    desk = get_desktop_session_info()
    assert "os" in desk and "desktop_name" in desk and "is_interactive_default" in desk

    exe, label = find_app_mode_browser()
    assert (exe is None and label == "") or (bool(exe) and bool(label))


def test_install_local_desktop_app_and_detection(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    fake_browser = tmp_path / "msedge.exe"
    fake_browser.write_text("stub", encoding="utf-8")
    monkeypatch.setattr("model_manager_mcp.desktop_app.find_app_mode_browser", lambda: (str(fake_browser), "Microsoft Edge"))

    if sys.platform == "win32":
        def _fake_create_lnk(**kwargs: Any) -> None:
            p: Path = kwargs["shortcut_path"]
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"LNK:" + kwargs["arguments"].encode("utf-8"))

        monkeypatch.setattr("model_manager_mcp.desktop_app._create_windows_shortcut", _fake_create_lnk)

    assert find_installed_pwa_or_app(APP_NAME, SHORT_NAME, CANONICAL_DAEMON_HOSTNAME, state_dir=state_dir) is None

    res = install_local_desktop_app(
        app_name=APP_NAME,
        short_name=SHORT_NAME,
        canonical_hostname=CANONICAL_DAEMON_HOSTNAME,
        port=8780,
        logo_path=REPO_ROOT / "assets" / "logo.png",
        state_dir=state_dir,
        create_desktop_shortcut=True,
    )
    assert res["status"] == "installed"
    assert res["installed"] is True
    assert res["canonical_url"] == CANONICAL_URL
    assert Path(res["shortcut_path"]).exists()
    assert Path(res["state_file"]).exists()

    saved = load_app_install_state(state_dir)
    assert saved["installed"] is True
    assert saved["canonical_url"] == CANONICAL_URL

    found = find_installed_pwa_or_app(APP_NAME, SHORT_NAME, CANONICAL_DAEMON_HOSTNAME, state_dir=state_dir)
    assert found is not None
    assert found["installed"] is True
    assert found["source"] == "app_install_json"

    # Also test Chrome Apps PWA detection when app_install.json is absent
    if sys.platform == "win32":
        empty_state = tmp_path / "other_state"
        chrome_apps = Path(os.environ["APPDATA"]) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Chrome Apps"
        chrome_apps.mkdir(parents=True, exist_ok=True)
        pwa_lnk = chrome_apps / "CustomPWA.lnk"
        pwa_lnk.write_bytes(b"header" + CANONICAL_DAEMON_HOSTNAME.encode("utf-16le"))
        # Remove Roshi Apps shortcut created above so Chrome Apps lookup is exercised
        Path(res["shortcut_path"]).unlink(missing_ok=True)
        if res.get("desktop_shortcut_path"):
            Path(res["desktop_shortcut_path"]).unlink(missing_ok=True)
        found_pwa = find_installed_pwa_or_app(APP_NAME, SHORT_NAME, CANONICAL_DAEMON_HOSTNAME, state_dir=empty_state)
        assert found_pwa is not None
        assert found_pwa["source"] == "windows_chrome_apps"
        assert found_pwa["path"] == str(pwa_lnk)


def test_open_dashboard_prefers_installed_app_then_app_mode_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    state_dir = tmp_path / "state"
    monkeypatch.setattr(
        "model_manager_mcp.desktop_app.get_desktop_session_info",
        lambda: {"os": sys.platform, "desktop_name": "Default", "is_interactive_default": True, "warning": ""},
    )
    monkeypatch.setattr("model_manager_mcp.desktop_app._promote_window", lambda pid, markers: None)

    launched_installed: list[dict[str, Any]] = []
    monkeypatch.setattr(
        "model_manager_mcp.desktop_app._launch_installed_app",
        lambda rec: launched_installed.append(rec) or None,
    )
    monkeypatch.setattr(
        "model_manager_mcp.desktop_app.find_installed_pwa_or_app",
        lambda *a, **kw: {
            "installed": True,
            "source": "app_install_json",
            "path": str(tmp_path / "Roshi.lnk"),
            "launch_type": "lnk",
            "canonical_url": CANONICAL_URL,
        },
    )

    daemon_called = {"count": 0}

    def _ensure() -> dict[str, Any]:
        daemon_called["count"] += 1
        return {"status": "already_running"}

    res = open_dashboard_window(
        app_name=APP_NAME,
        short_name=SHORT_NAME,
        canonical_hostname=CANONICAL_DAEMON_HOSTNAME,
        port=8780,
        state_dir=state_dir,
        ensure_daemon=_ensure,
        prefer_installed=True,
    )
    assert daemon_called["count"] == 1
    assert res["opened"] is True
    assert res["launch_mode"] == "installed_app"
    assert res["dashboard_url"] == CANONICAL_URL
    assert "127.0.0.1" not in json.dumps(res)
    assert len(launched_installed) == 1

    # Fallback to --app= browser mode when not installed
    monkeypatch.setattr("model_manager_mcp.desktop_app.find_installed_pwa_or_app", lambda *a, **kw: None)
    monkeypatch.setattr("model_manager_mcp.desktop_app.find_app_mode_browser", lambda: ("/fake/msedge", "Microsoft Edge"))
    monkeypatch.setattr("model_manager_mcp.desktop_app._hostname_resolves", lambda h: True)

    spawned_cmds: list[list[str]] = []

    class _FakeProc:
        pid = 4242

    def _fake_popen(cmd: list[str], **kwargs: Any) -> _FakeProc:
        spawned_cmds.append(cmd)
        return _FakeProc()

    monkeypatch.setattr("model_manager_mcp.desktop_app.subprocess.Popen", _fake_popen)

    res2 = open_dashboard_window(
        app_name=APP_NAME,
        short_name=SHORT_NAME,
        canonical_hostname=CANONICAL_DAEMON_HOSTNAME,
        port=8780,
        state_dir=state_dir,
        prefer_installed=True,
    )
    assert res2["opened"] is True
    assert res2["launch_mode"] == "app_mode_browser"
    assert res2["browser_name"] == "Microsoft Edge"
    assert res2["dashboard_url"] == CANONICAL_URL
    assert spawned_cmds and f"--app={CANONICAL_URL}" in spawned_cmds[0]
    assert "--window-size=1120,840" in spawned_cmds[0]


def test_http_endpoints_loopback_security_and_isolated_desktop_delegation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    srv, port, base_url, core = _start_test_server(tmp_path)
    try:
        with httpx.Client(trust_env=False, timeout=5.0) as client:
            # Manifest
            r_man = client.get(f"{base_url}/manifest.webmanifest")
            assert r_man.status_code == 200
            assert "application/manifest+json" in r_man.headers["content-type"]
            man = r_man.json()
            assert man["name"] == APP_NAME
            assert man["short_name"] == SHORT_NAME

            # Service Worker
            r_sw = client.get(f"{base_url}/sw.js")
            assert r_sw.status_code == 200
            assert "javascript" in r_sw.headers["content-type"]
            assert r_sw.headers.get("service-worker-allowed") == "/"

            # Initial status -> should_prompt True
            r_st0 = client.get(f"{base_url}/api/v1/app/status")
            assert r_st0.status_code == 200
            st0 = r_st0.json()
            assert st0["installed"] is False
            assert st0["should_prompt"] is True
            assert st0["canonical_url"] == CANONICAL_URL

            # Non-loopback clients must be blocked with 403 on install, dismiss-install, open
            for ep in ("/api/v1/app/install", "/api/v1/app/dismiss-install", "/api/v1/app/open"):
                r_forb = client.post(
                    f"{base_url}{ep}",
                    json={},
                    headers={"X-Forwarded-For": "192.168.1.99"},
                )
                assert r_forb.status_code == 403, f"Expected 403 for non-loopback on {ep}"

            # Dismiss on loopback
            r_dis = client.post(f"{base_url}/api/v1/app/dismiss-install", json={})
            assert r_dis.status_code == 200
            assert r_dis.json()["dismissed"] is True

            st1 = client.get(f"{base_url}/api/v1/app/status").json()
            assert st1["dismissed"] is True
            assert st1["should_prompt"] is False

            # Install on loopback (mock shortcut creation)
            monkeypatch.setattr("model_manager_mcp.desktop_app.find_app_mode_browser", lambda: ("/fake/msedge", "Microsoft Edge"))
            if sys.platform == "win32":
                monkeypatch.setattr(
                    "model_manager_mcp.desktop_app._create_windows_shortcut",
                    lambda **kw: (kw["shortcut_path"].parent.mkdir(parents=True, exist_ok=True), kw["shortcut_path"].write_bytes(b"lnk")),
                )

            r_inst = client.post(f"{base_url}/api/v1/app/install", json={"create_desktop_shortcut": True})
            assert r_inst.status_code == 200
            assert r_inst.json()["installed"] is True

            st2 = client.get(f"{base_url}/api/v1/app/status").json()
            assert st2["installed"] is True
            assert st2["should_prompt"] is False

            # Isolated desktop delegation via loopback POST /api/v1/app/open
            # Daemon handler calls open_dashboard_window(..., allow_daemon_delegation=False)
            seen_daemon_open: list[dict[str, Any]] = []

            def _daemon_side_open(**kwargs: Any) -> dict[str, Any]:
                seen_daemon_open.append(kwargs)
                return {
                    "status": "opened",
                    "opened": True,
                    "launch_mode": "installed_app",
                    "dashboard_url": CANONICAL_URL,
                }

            monkeypatch.setattr("model_manager_mcp.daemon.open_dashboard_window", _daemon_side_open)
            monkeypatch.setattr(
                "model_manager_mcp.desktop_app.get_desktop_session_info",
                lambda: {"os": "win32", "desktop_name": "exebox-isolated", "is_interactive_default": False, "warning": "isolated"},
            )
            delegated = open_dashboard_window(
                app_name=APP_NAME,
                short_name=SHORT_NAME,
                canonical_hostname=CANONICAL_DAEMON_HOSTNAME,
                port=port,
                state_dir=core.cfg.state_dir,
            )
            assert delegated["opened"] is True
            assert delegated["delegated_via_daemon"] is True
            assert delegated["dashboard_url"] == CANONICAL_URL
            assert seen_daemon_open and seen_daemon_open[0]["allow_daemon_delegation"] is False
    finally:
        srv.shutdown()
        srv.server_close()


def test_mcp_open_dashboard_and_cli_hosting_commands(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        "model_manager_mcp.server.open_dashboard_window",
        lambda **kw: {"status": "opened", "opened": True, "launch_mode": "installed_app", "dashboard_url": CANONICAL_URL},
    )
    out = json.loads(mcp_open_dashboard())
    assert out["opened"] is True
    assert out["dashboard_url"] == CANONICAL_URL
    assert "127.0.0.1" not in json.dumps(out)

    monkeypatch.setattr(
        "model_manager_mcp.cli.open_dashboard_window",
        lambda **kw: {"status": "opened", "opened": True, "launch_mode": "app_mode_browser", "dashboard_url": CANONICAL_URL},
    )
    rc_open = cli_main(["hosting", "open-dashboard"])
    assert rc_open == 0
    cli_open_data = json.loads(capsys.readouterr().out)
    assert cli_open_data["dashboard_url"] == CANONICAL_URL

    monkeypatch.setattr(
        "model_manager_mcp.cli.install_local_desktop_app",
        lambda **kw: {"status": "installed", "installed": True, "canonical_url": CANONICAL_URL},
    )
    rc_inst = cli_main(["hosting", "install-app", "--no-desktop-shortcut"])
    assert rc_inst == 0
    cli_inst_data = json.loads(capsys.readouterr().out)
    assert cli_inst_data["installed"] is True
    assert cli_inst_data["canonical_url"] == CANONICAL_URL
