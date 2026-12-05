"""Strictly read-only, sanitized LAN preview server for viewing Model Manager status & docs on mobile devices.

Keeps the authoritative Supervisor Daemon strictly bound to loopback (served at https://roshi.models.local) with full control isolation.
Only accepts GET requests, strips local file paths and process command lines, and exposes zero mutation endpoints.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx

from .config import load_config
from .roshi_ecosystem import build_local_ssl_context

REPO_ROOT = Path(__file__).resolve().parent.parent
SITE_DIR = REPO_ROOT / "site"

MOBILE_PREVIEW_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Roshi's Model Manager — Live LAN Preview</title>
  <link rel="icon" type="image/png" href="/assets/logo.png" />
  <style>
    :root {
      --bg: #08101c; --card: #0e1726; --card2: #162235; --border: #253449;
      --gold: #d4a853; --gold-soft: rgba(212, 168, 83, 0.32);
      --text: #e6eef8; --muted: #9aa9be; --accent: #38bdf8; --accent2: #d4a853;
      --ok: #34d399; --warn: #f59e0b; --danger: #f87171;
      --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      --sans: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: var(--sans); background: var(--bg); color: var(--text); line-height: 1.45; }
    header {
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px;
      padding: 12px 16px; border-bottom: 1px solid var(--border);
      background: rgba(17,24,39,0.95); position: sticky; top: 0; z-index: 10; backdrop-filter: blur(8px);
    }
    .brand { display: flex; align-items: center; gap: 8px; font-weight: 700; font-size: 15px; }
    .dot { width: 9px; height: 9px; border-radius: 50%; background: var(--ok); box-shadow: 0 0 8px var(--ok); }
    .nav-actions { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
    a.btn, button {
      background: var(--card2); color: var(--text); border: 1px solid var(--border);
      border-radius: 8px; padding: 6px 11px; cursor: pointer; font-size: 13px; text-decoration: none;
    }
    a.btn:hover, button:hover { border-color: var(--accent); }
    main { max-width: 1120px; margin: 0 auto; padding: 14px 14px 48px; display: grid; gap: 14px; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 14px; }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px; overflow: hidden; }
    .card h2 {
      margin: 0 0 10px; font-size: 12px; text-transform: uppercase; letter-spacing: 0.06em;
      color: var(--muted); display: flex; justify-content: space-between; align-items: center; gap: 8px;
    }
    .bar-wrap { background: #0f172a; border-radius: 8px; height: 12px; overflow: hidden; border: 1px solid var(--border); margin: 8px 0; }
    .bar-fill { height: 100%; background: linear-gradient(90deg, var(--accent), var(--accent2)); transition: width 0.35s ease; }
    .bar-fill.high { background: linear-gradient(90deg, var(--warn), var(--danger)); }
    .kv { display: flex; justify-content: space-between; font-size: 13px; color: var(--muted); padding: 2px 0; }
    .kv strong { color: var(--text); font-family: var(--mono); }
    .table-wrap { overflow-x: auto; -webkit-overflow-scrolling: touch; }
    table { width: 100%; border-collapse: collapse; font-size: 13px; min-width: 320px; }
    th, td { text-align: left; padding: 8px 8px; border-bottom: 1px solid var(--border); vertical-align: top; }
    th { color: var(--muted); font-size: 11px; text-transform: uppercase; }
    .pill { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-family: var(--mono); background: var(--card2); border: 1px solid var(--border); margin: 2px 2px 2px 0; }
    .pill.ok { color: var(--ok); border-color: rgba(52,211,153,0.45); }
    .pill.warn { color: var(--warn); border-color: rgba(245,158,11,0.45); }
    .pill.accent { color: var(--accent); border-color: rgba(56,189,248,0.45); }
    .mono { font-family: var(--mono); font-size: 12px; }
    .muted { color: var(--muted); }
    .task-row { display: flex; gap: 8px; margin-bottom: 10px; }
    input[type="text"] {
      flex: 1; min-width: 0; background: #0f172a; color: var(--text); border: 1px solid var(--border);
      border-radius: 8px; padding: 8px 10px; font-size: 14px;
    }
    .chips { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }
    .chip { font-size: 12px; padding: 4px 10px; border-radius: 999px; background: var(--card2); border: 1px solid var(--border); color: var(--accent); cursor: pointer; }
    .empty { color: var(--muted); font-size: 13px; }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <img src="/assets/logo.png" alt="Roshi's Model Manager" style="width:30px;height:30px;object-fit:contain;" />
      <span id="dot" class="dot"></span>
      <span>Roshi's Model Manager</span>
      <span class="pill" style="color:var(--gold);border-color:var(--gold-soft);">Read-Only LAN</span>
    </div>
    <div class="nav-actions">
      <a class="btn" href="/docs/index.html" style="border-color:var(--gold-soft);color:var(--gold);">Docs Site</a>
      <button onclick="refreshAll()">Refresh</button>
    </div>
  </header>

  <main>
    <img src="/assets/roshi-model-manager-mcp-header.png" alt="Roshi's Model Manager MCP" style="width:100%;border-radius:14px;border:1px solid var(--gold-soft);box-shadow:0 12px 32px rgba(0,0,0,0.45);display:block;" />

    <!-- 1. System Status -->
    <div class="grid" id="hwCards"></div>

    <!-- 2. Running Stuff -->
    <div class="grid">
      <div class="card">
        <h2><span>Managed Running Models &amp; Leases</span><span id="managedCount" class="pill">0</span></h2>
        <div class="table-wrap" id="managedTable"></div>
      </div>
      <div class="card">
        <h2><span>External GPU / Model Processes</span><span id="extCount" class="pill">0</span></h2>
        <div class="table-wrap" id="extTable"></div>
      </div>
    </div>

    <!-- 3. Hardware-Aware Model & Task Search -->
    <div class="card">
      <h2><span>Hardware-Aware Model Search</span><span class="mono muted">Filtered for your GPUs + RAM</span></h2>
      <div class="chips">
        <button class="chip" onclick="quickTask('decision eval')">decision / eval</button>
        <button class="chip" onclick="quickTask('fast python coding')">python coding</button>
        <button class="chip" onclick="quickTask('tts voice')">tts</button>
        <button class="chip" onclick="quickTask('asr transcription')">asr</button>
        <button class="chip" onclick="quickTask('flux image generation')">image</button>
        <button class="chip" onclick="quickTask('video generation')">video</button>
        <button class="chip" onclick="quickTask('music generation')">music</button>
        <button class="chip" onclick="quickTask('sound effects')">sound</button>
      </div>
      <div class="task-row">
        <input id="taskInput" type="text" value="decision eval" placeholder="Describe any need (e.g. fast coding, ocr, hallucination eval)..." />
        <button onclick="searchModels(true)">Search</button>
      </div>
      <div id="taskResult" class="empty">Tap a chip or describe any need to find local + Hugging Face models verified against your 2 GPUs, RAM, and disk.</div>
    </div>

    <!-- 4. Installed Models & Runner Adapters -->
    <div class="card">
      <h2><span>Indexed Local Models</span><span id="modelsCount" class="pill">0</span></h2>
      <div class="table-wrap" id="modelsTable"></div>
    </div>

    <div class="card">
      <h2><span>Pluggable Runner Adapters</span><span id="runnerCount" class="pill">0</span></h2>
      <div class="table-wrap" id="runnersTable"></div>
    </div>
  </main>

  <script>
    const esc = s => String(s ?? '').replace(/[&<>"']/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));

    async function refreshAll() {
      const [st, rn, md] = await Promise.all([
        fetch('/preview/status').then(r => r.json()),
        fetch('/preview/runners').then(r => r.json()),
        fetch('/preview/models').then(r => r.json()),
      ]);
      const hw = st.hardware || {};
      const cards = [];
      (hw.gpus || []).forEach(g => {
        const pct = g.vram_total_mb ? Math.round((g.vram_used_mb / g.vram_total_mb) * 100) : 0;
        const isIg = g.gpu_type === 'integrated';
        const memLabel = isIg ? 'Shared GPU Mem' : 'Dedicated VRAM';
        cards.push(`
          <div class="card">
            <h2><span>GPU ${g.index}: ${esc(g.name)}</span><span class="pill ${pct > 85 ? 'warn' : 'ok'}">${isIg ? 'Integrated · ' + pct + '%' : 'Discrete · ' + pct + '%'}</span></h2>
            <div class="bar-wrap"><div class="bar-fill ${pct > 85 ? 'high' : ''}" style="width:${pct}%"></div></div>
            <div class="kv"><span>${memLabel}</span><strong>${g.vram_used_mb} / ${g.vram_total_mb} MiB</strong></div>
            <div class="kv"><span>Available</span><strong>${g.vram_free_mb} MiB</strong></div>
            <div class="kv"><span>${isIg ? 'Backends' : 'CUDA Arch / Temp'}</span><strong>${isIg ? esc((g.supported_backends || []).join(' · ')) : esc(g.cuda_arch || '-') + ' · ' + (g.temperature_c ?? '-') + '°C'}</strong></div>
          </div>
        `);
      });
      const ramPct = Math.round(hw.ram_used_pct || 0);
      cards.push(`
        <div class="card">
          <h2><span>System RAM &amp; Vault Disk</span><span class="pill accent">${esc(hw.os)} ${esc(hw.arch)}</span></h2>
          <div class="bar-wrap"><div class="bar-fill ${ramPct > 85 ? 'high' : ''}" style="width:${ramPct}%"></div></div>
          <div class="kv"><span>RAM Free / Total</span><strong>${hw.ram_free_mb} / ${hw.ram_total_mb} MiB</strong></div>
          <div class="kv"><span>Disk Free</span><strong>${hw.disk_free_gb} GB</strong></div>
          <div class="kv"><span>Active Leases / Queue</span><strong>${(st.active_leases||[]).length} / ${(st.vram_queue||[]).length}</strong></div>
        </div>
      `);
      document.getElementById('hwCards').innerHTML = cards.join('');

      const models = md.models || [];
      document.getElementById('modelsCount').textContent = models.length;
      document.getElementById('modelsTable').innerHTML = models.length === 0
        ? '<div class="empty">No models indexed yet.</div>'
        : '<table><thead><tr><th>Model</th><th>Modality</th><th>Format</th><th>Size</th><th>Est. VRAM</th><th>Source</th></tr></thead><tbody>' +
          models.map(m => `<tr><td><strong>${esc(m.display_name)}</strong></td><td><span class="pill accent">${esc(m.modality)}</span></td><td class="mono">${esc(m.format)}</td><td class="mono">${m.size_gb} GB</td><td class="mono">${m.estimated_vram_mb} MiB</td><td><span class="pill">${esc(m.source)}</span></td></tr>`).join('') +
          '</tbody></table>';

      const managed = st.managed_instances || [];
      document.getElementById('managedCount').textContent = managed.length;
      document.getElementById('managedTable').innerHTML = managed.length === 0
        ? '<div class="empty">No managed model instances currently started.</div>'
        : '<table><thead><tr><th>Model</th><th>Runner</th><th>VRAM</th><th>Leases</th></tr></thead><tbody>' +
          managed.map(i => `<tr><td><strong>${esc(i.model_name)}</strong></td><td class="mono">${esc(i.runner_id)}</td><td class="mono">${i.measured_vram_mb || i.estimated_vram_mb} MiB</td><td>${(i.leases||[]).map(l => `<span class="pill accent">${esc(l.owner)}</span>`).join(' ') || '-'}</td></tr>`).join('') +
          '</tbody></table>';

      const ext = st.external_processes || [];
      document.getElementById('extCount').textContent = ext.length;
      document.getElementById('extTable').innerHTML = ext.length === 0
        ? '<div class="empty">No external GPU/model processes detected.</div>'
        : '<table><thead><tr><th>Process</th><th>Kind</th><th>RAM</th><th>VRAM</th></tr></thead><tbody>' +
          ext.slice(0, 12).map(p => `<tr><td>${esc(p.process_name)}</td><td><span class="pill">${esc(p.detected_kind)}</span></td><td class="mono">${p.ram_mb} MiB</td><td class="mono">${p.vram_mb} MiB</td></tr>`).join('') +
          '</tbody></table>';

      const runners = rn.runners || [];
      document.getElementById('runnerCount').textContent = runners.filter(r => r.installed).length + '/' + runners.length + ' installed';
      document.getElementById('runnersTable').innerHTML = '<table><thead><tr><th>Runner</th><th>Status</th><th>Modalities</th></tr></thead><tbody>' +
        runners.map(r => `<tr><td><strong>${esc(r.runner_id)}</strong></td><td><span class="pill ${r.installed ? 'ok' : ''}">${r.installed ? 'installed' : 'available'}</span></td><td class="mono muted">${esc((r.modalities||[]).join(', '))}</td></tr>`).join('') +
        '</tbody></table>';
    }

    function quickTask(t) {
      document.getElementById('taskInput').value = t;
      searchModels(true);
    }

    async function searchModels(includeOnline) {
      const q = document.getElementById('taskInput').value.trim();
      if (!q) return;
      document.getElementById('taskResult').innerHTML = '<div class="empty">Searching local + Hugging Face Hub and checking fit against your GPUs &amp; RAM...</div>';
      const res = await fetch('/preview/search-compatible?need=' + encodeURIComponent(q) + '&include_online=' + (includeOnline ? 'true' : 'false')).then(r => r.json());
      const items = res.results || [];
      const badgeCls = v => v === 'fits_gpu_now' ? 'ok' : (v === 'fits_secondary_gpu' ? 'accent' : 'warn');
      document.getElementById('taskResult').innerHTML = `
        <div style="margin-bottom:8px;">Modality: <span class="pill accent">${esc(res.resolved_modality)}</span> · <span class="pill ok">${items.length} compatible</span>${res.filtered_out_incompatible ? ` · <span class="muted">${res.filtered_out_incompatible} too large filtered</span>` : ''}</div>
        <div class="table-wrap">${items.length === 0 ? '<div class="empty">No compatible matches found.</div>' :
          '<table><thead><tr><th>Model &amp; Hardware Fit</th><th>Verdict</th><th>VRAM / Disk</th><th>Runner</th></tr></thead><tbody>' +
          items.slice(0, 10).map(m => `<tr>
            <td><strong>${esc(m.display_name)}</strong> <span class="pill">${esc(m.source_origin)}</span><br><span class="muted" style="font-size:12px;">${esc(m.fit_reason)}</span></td>
            <td><span class="pill ${badgeCls(m.fit_verdict)}">${esc(m.fit_verdict)}</span></td>
            <td class="mono">${m.estimated_vram_mb} MiB<br><span class="muted">${m.disk_gb} GB</span></td>
            <td class="mono">${esc(m.recommended_runner)}<br><span class="pill ${m.runner_ready ? 'ok' : ''}">${m.runner_ready ? 'ready' : 'install'}</span></td>
          </tr>`).join('') + '</tbody></table>'}</div>
      `;
    }

    refreshAll();
    searchModels(false);
    setInterval(refreshAll, 8000);
  </script>
</body>
</html>
"""


def _sanitize_status(data: dict[str, Any]) -> dict[str, Any]:
    out = dict(data)
    clean_ext = []
    for p in data.get("external_processes", []):
        clean_ext.append(
            {
                "process_name": p.get("process_name"),
                "detected_kind": p.get("detected_kind"),
                "owner_hint": p.get("owner_hint"),
                "ram_mb": p.get("ram_mb", 0),
                "vram_mb": p.get("vram_mb", 0),
            }
        )
    out["external_processes"] = clean_ext
    out["recent_events"] = [
        {"event_type": e.get("event_type"), "actor": e.get("actor"), "summary": e.get("summary")}
        for e in data.get("recent_events", [])
    ]
    return out


def _sanitize_models(models: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "model_id": m.get("model_id"),
            "display_name": m.get("display_name"),
            "modality": m.get("modality"),
            "task_tags": m.get("task_tags", []),
            "format": m.get("format"),
            "preferred_runner": m.get("preferred_runner"),
            "size_gb": m.get("size_gb", 0),
            "estimated_vram_mb": m.get("estimated_vram_mb", 0),
            "quantization": m.get("quantization"),
            "source": m.get("source"),
            "fits_current_free_vram": m.get("fits_current_free_vram"),
        }
        for m in models
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="Strictly read-only sanitized LAN preview server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8781)
    args = parser.parse_args()

    cfg = load_config()
    ssl_ctx = build_local_ssl_context()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *a: Any) -> None:
            return

        def _send_bytes(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            self._send_bytes(code, json.dumps(payload, default=str).encode("utf-8"), "application/json; charset=utf-8")

        def _daemon_get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
            last_exc: Exception | None = None
            for base in cfg.candidate_daemon_urls():
                try:
                    verify = ssl_ctx if base.startswith("https://") else True
                    with httpx.Client(trust_env=False, verify=verify, timeout=10.0) as hc:
                        r = hc.get(f"{base}{path}", params=params)
                        return r.json()
                except (httpx.HTTPError, OSError) as exc:
                    last_exc = exc
            if last_exc:
                raise last_exc
            return {}

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            if path == "/":
                self._send_bytes(200, MOBILE_PREVIEW_HTML.encode("utf-8"), "text/html; charset=utf-8")
                return

            if path == "/preview/status":
                self._send_json(200, _sanitize_status(self._daemon_get("/api/v1/status")))
                return

            if path == "/preview/runners":
                raw = self._daemon_get("/api/v1/runners")
                clean = [
                    {
                        "runner_id": r.get("runner_id"),
                        "display_name": r.get("display_name"),
                        "installed": r.get("installed"),
                        "modalities": r.get("modalities", []),
                        "formats": r.get("formats", []),
                    }
                    for r in raw.get("runners", [])
                ]
                self._send_json(200, {"runners": clean})
                return

            if path == "/preview/models":
                raw = self._daemon_get("/api/v1/models")
                self._send_json(200, {"models": _sanitize_models(raw.get("models", []))})
                return

            if path == "/preview/search-compatible":
                need = qs.get("need", ["decision"])[0]
                include_online = qs.get("include_online", ["true"])[0]
                raw = self._daemon_get(
                    "/api/v1/models/search-compatible",
                    {"need": need, "include_online": include_online, "limit": "12"},
                )
                clean_results = [
                    {
                        "display_name": m.get("display_name"),
                        "source_origin": m.get("source_origin"),
                        "modality": m.get("modality"),
                        "format": m.get("format"),
                        "estimated_vram_mb": m.get("estimated_vram_mb"),
                        "disk_gb": m.get("disk_gb"),
                        "fit_verdict": m.get("fit_verdict"),
                        "fit_reason": m.get("fit_reason"),
                        "recommended_runner": m.get("recommended_runner"),
                        "runner_ready": m.get("runner_ready"),
                    }
                    for m in raw.get("results", [])
                ]
                self._send_json(
                    200,
                    {
                        "need": raw.get("need"),
                        "resolved_modality": raw.get("resolved_modality"),
                        "filtered_out_incompatible": raw.get("filtered_out_incompatible", 0),
                        "results": clean_results,
                    },
                )
                return

            if path == "/preview/task":
                task = qs.get("task", ["decision"])[0]
                raw = self._daemon_get("/api/v1/tasks/resolve", {"task": task})
                self._send_json(
                    200,
                    {
                        "task_query": raw.get("task_query"),
                        "resolved_modality": raw.get("resolved_modality"),
                        "availability": raw.get("availability"),
                        "installed_candidates": _sanitize_models(raw.get("installed_candidates", [])),
                        "recommended_to_install": raw.get("recommended_to_install", []),
                    },
                )
                return

            if path.startswith("/assets/"):
                assets_dir = (REPO_ROOT / "assets").resolve()
                target = (assets_dir / path[len("/assets/") :].lstrip("/")).resolve()
                if assets_dir in target.parents and target.exists() and target.is_file():
                    ctype, _ = mimetypes.guess_type(str(target))
                    self._send_bytes(200, target.read_bytes(), ctype or "application/octet-stream")
                    return

            if path == "/docs" or path == "/docs/":
                path = "/docs/index.html"
            if path.startswith("/docs/"):
                rel = path[len("/docs/") :].lstrip("/")
                target = (SITE_DIR / rel).resolve()
                if SITE_DIR.resolve() in target.parents and target.exists() and target.is_file():
                    ctype, _ = mimetypes.guess_type(str(target))
                    self._send_bytes(200, target.read_bytes(), ctype or "application/octet-stream")
                    return

            self._send_json(404, {"error": "not_found"})

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    srv.daemon_threads = True
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
