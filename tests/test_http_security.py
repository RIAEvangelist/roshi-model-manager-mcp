"""HTTP/HTTPS security regression tests for Roshi's Model Manager MCP."""

from __future__ import annotations

import http.client
import json
import threading
from pathlib import Path

import pytest

from model_manager_mcp.config import ManagerConfig
from model_manager_mcp.daemon import DaemonCore, build_http_server


def _raw_http(
    port: int,
    method: str,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
    try:
        conn.request(method, path, body=body, headers=dict(headers or {}))
        resp = conn.getresponse()
        raw = resp.read()
        return resp.status, {k.lower(): v for k, v in resp.getheaders()}, raw
    finally:
        conn.close()


def test_model_manager_http_security_host_csrf_and_twin_pna(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ROSHI_MODEL_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("ROSHI_MODEL_VAULT", str(tmp_path / "vault"))
    monkeypatch.setenv("ROSHI_MODEL_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr("model_manager_mcp.hosting.notify_server_manager", lambda **kw: False)

    cfg = ManagerConfig(
        vault_dir=tmp_path / "vault",
        state_dir=tmp_path / "state",
        cache_dir=tmp_path / "cache",
        daemon_host="127.0.0.1",
        daemon_port=0,
    )
    cfg.ensure_dirs()
    core = DaemonCore(cfg)
    httpd = build_http_server(core, host="127.0.0.1", port=0, require_auth=False)
    port = int(httpd.server_address[1])
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        # 1. Host allowlist
        assert _raw_http(port, "GET", "/api/v1/health", headers={"Host": "evil.com:8780", "Connection": "close"})[0] == 403
        assert _raw_http(port, "GET", "/api/v1/health", headers={"Host": "attacker.local", "Connection": "close"})[0] == 403
        assert _raw_http(port, "GET", "/api/v1/health", headers={"Host": "roshi.models.local", "Connection": "close"})[0] == 200
        assert _raw_http(port, "GET", "/api/v1/health", headers={"Host": "roshi.models.localhost", "Connection": "close"})[0] == 200

        # 2. CSRF & Content-Type guards
        assert (
            _raw_http(
                port,
                "GET",
                "/api/v1/models",
                headers={"Host": f"127.0.0.1:{port}", "Sec-Fetch-Site": "cross-site", "Connection": "close"},
            )[0]
            == 403
        )
        assert (
            _raw_http(
                port,
                "POST",
                "/api/v1/scan",
                headers={"Host": f"127.0.0.1:{port}", "Content-Type": "application/x-www-form-urlencoded", "Connection": "close"},
                body=b"a=1",
            )[0]
            == 415
        )
        assert (
            _raw_http(
                port,
                "POST",
                "/api/v1/scan",
                headers={
                    "Host": f"127.0.0.1:{port}",
                    "Origin": "https://evil.com",
                    "Sec-Fetch-Site": "cross-site",
                    "Content-Type": "application/json",
                    "Connection": "close",
                },
                body=b"{}",
            )[0]
            == 403
        )

        # 3. Trusted TWiN origins + PNA preflight + strict CORS reflection
        for origin in ("https://ai.precrisis.ai", "https://ai.bosslibraries.com", "https://thewizardnexus.com"):
            st_opt, hdr_opt, _ = _raw_http(
                port,
                "OPTIONS",
                "/api/v1/models",
                headers={
                    "Host": f"127.0.0.1:{port}",
                    "Origin": origin,
                    "Access-Control-Request-Private-Network": "true",
                    "Connection": "close",
                },
            )
            assert st_opt == 204
            assert hdr_opt.get("access-control-allow-origin") == origin
            assert hdr_opt.get("access-control-allow-private-network") == "true"
            assert "Origin" in hdr_opt.get("vary", "")

            st_get, hdr_get, _ = _raw_http(
                port,
                "GET",
                "/api/v1/models",
                headers={
                    "Host": f"127.0.0.1:{port}",
                    "Origin": origin,
                    "Sec-Fetch-Site": "cross-site",
                    "Connection": "close",
                },
            )
            assert st_get == 200
            assert hdr_get.get("access-control-allow-origin") == origin

        for spoof in ("http://bosslibraries.com", "https://evil-precrisis.ai", "https://precrisis.ai.evil.com"):
            st_sp, hdr_sp, _ = _raw_http(
                port,
                "OPTIONS",
                "/api/v1/models",
                headers={"Host": f"127.0.0.1:{port}", "Origin": spoof, "Connection": "close"},
            )
            assert st_sp == 403
            assert "access-control-allow-origin" not in hdr_sp

        # 4. Host-only endpoints protected from cross-origin websites (incl. trailing/dup slashes)
        for restricted in ("/api/v1/hosting/share", "/api/v1/hosting", "/api/v1/hosting/", "/api/v1//hosting", "/api/v1/app/open"):
            st_r, hdr_r, _ = _raw_http(
                port,
                "GET" if "share" in restricted else "POST",
                restricted,
                headers={
                    "Host": f"127.0.0.1:{port}",
                    "Origin": "https://ai.precrisis.ai",
                    "Content-Type": "application/json",
                    "Connection": "close",
                },
                body=None if "share" in restricted else json.dumps({}).encode("utf-8"),
            )
            assert st_r == 403, restricted
            assert "access-control-allow-origin" not in hdr_r

        # HEAD rejection returns Content-Length: 0 and empty body
        st_head, hdr_head, raw_head = _raw_http(
            port, "HEAD", "/api/v1/health", headers={"Host": "evil.com", "Connection": "close"}
        )
        assert st_head == 403
        assert hdr_head.get("content-length") == "0"
        assert raw_head == b""
    finally:
        httpd.shutdown()
        httpd.server_close()
