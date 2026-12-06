"""Self-contained zero-Node localhost status dashboard with live SSE telemetry."""

from __future__ import annotations

from .desktop_app import render_app_install_widget

_DASHBOARD_BODY = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <meta name="theme-color" content="#08101c" />
  <title>Roshi's Model Manager — Live Local Dashboard</title>
  <link rel="icon" type="image/png" href="/assets/logo.png" />
  <link rel="manifest" href="/manifest.webmanifest" />
  <style>
    :root {
      --bg: #08101c;
      --card: #0e1726;
      --card2: #162235;
      --border: #253449;
      --gold: #d4a853;
      --gold-soft: rgba(212, 168, 83, 0.32);
      --text: #e6eef8;
      --muted: #9aa9be;
      --accent: #38bdf8;
      --accent2: #d4a853;
      --ok: #34d399;
      --warn: #f59e0b;
      --danger: #f87171;
      --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      --sans: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0; font-family: var(--sans); background: var(--bg); color: var(--text);
      line-height: 1.45;
    }
    header {
      display: flex; align-items: center; justify-content: space-between;
      padding: 14px 24px; border-bottom: 1px solid var(--border);
      background: rgba(17, 24, 39, 0.92); position: sticky; top: 0; z-index: 10;
      backdrop-filter: blur(8px);
    }
    .brand { display: flex; align-items: center; gap: 12px; font-weight: 700; font-size: 16px; }
    .dot { width: 10px; height: 10px; border-radius: 50%; background: var(--ok); box-shadow: 0 0 10px var(--ok); }
    .dot.offline { background: var(--danger); box-shadow: 0 0 10px var(--danger); }
    .controls { display: flex; gap: 8px; align-items: center; }
    button {
      background: var(--card2); color: var(--text); border: 1px solid var(--border);
      border-radius: 8px; padding: 6px 12px; cursor: pointer; font-size: 13px;
    }
    button:hover { border-color: var(--accent); }
    button.primary {
      background: linear-gradient(90deg, var(--accent), var(--gold));
      color: #08101c; border: none; font-weight: 700;
    }
    button.primary:hover { filter: brightness(1.06); }
    button.danger { border-color: rgba(248,113,113,0.4); color: var(--danger); }
    .hosting-grid { display: flex; flex-wrap: wrap; gap: 12px; align-items: center; justify-content: space-between; }
    .hosting-urls { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }
    .hosting-url-chip {
      display: inline-flex; align-items: center; gap: 6px; padding: 5px 10px;
      border-radius: 8px; background: #0b1322; border: 1px solid var(--border);
      font-family: var(--mono); font-size: 12px; color: var(--accent); text-decoration: none;
    }
    .hosting-url-chip:hover { border-color: var(--gold); color: var(--gold); }
    .hosting-token-bar {
      display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
      margin-top: 12px; padding: 10px 12px; border-radius: 10px;
      background: #0b1322; border: 1px solid rgba(212,168,83,0.28);
    }
    .pill.gold { color: var(--gold); border-color: var(--gold-soft); background: rgba(212,168,83,0.12); }
    main { max-width: 1360px; margin: 0 auto; padding: 20px 24px 48px; display: grid; gap: 18px; }
    .grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 16px; }
    .card {
      background: var(--card); border: 1px solid var(--border); border-radius: 12px;
      padding: 16px 18px;
    }
    .card h2 {
      margin: 0 0 12px; font-size: 13px; text-transform: uppercase; letter-spacing: 0.06em;
      color: var(--muted); display: flex; justify-content: space-between; align-items: center;
    }
    .bar-wrap { background: #0f172a; border-radius: 8px; height: 12px; overflow: hidden; border: 1px solid var(--border); margin: 8px 0; }
    .bar-fill { height: 100%; background: linear-gradient(90deg, var(--accent), var(--accent2)); transition: width 0.35s ease; }
    .bar-fill.high { background: linear-gradient(90deg, var(--warn), var(--danger)); }
    .kv { display: flex; justify-content: space-between; font-size: 13px; color: var(--muted); }
    .kv strong { color: var(--text); font-family: var(--mono); }
    table { width: 100%; border-collapse: collapse; font-size: 13px; }
    th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); vertical-align: top; }
    th { color: var(--muted); font-weight: 600; font-size: 12px; text-transform: uppercase; letter-spacing: 0.04em; }
    .pill {
      display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px;
      font-family: var(--mono); background: var(--card2); border: 1px solid var(--border);
    }
    .pill.ok { color: var(--ok); border-color: rgba(52,211,153,0.4); }
    .pill.warn { color: var(--warn); border-color: rgba(245,158,11,0.4); }
    .pill.accent { color: var(--accent); border-color: rgba(56,189,248,0.4); }
    .mono { font-family: var(--mono); font-size: 12px; }
    .muted { color: var(--muted); }
    .task-row { display: flex; gap: 8px; margin-bottom: 12px; }
    input[type="text"] {
      flex: 1; background: #0f172a; color: var(--text); border: 1px solid var(--border);
      border-radius: 8px; padding: 8px 12px; font-size: 13px;
    }
    .events { max-height: 220px; overflow-y: auto; font-family: var(--mono); font-size: 12px; }
    .event-line { padding: 5px 0; border-bottom: 1px dashed rgba(40,53,72,0.7); }
    .empty { color: var(--muted); font-size: 13px; padding: 10px 0; }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <img src="/assets/logo.png" alt="Roshi's Model Manager" style="width:30px;height:30px;object-fit:contain;" />
      <span id="liveDot" class="dot"></span>
      <span>Roshi's Model Manager</span>
      <span class="pill" style="color:var(--gold);border-color:var(--gold-soft);">100% Local Supervisor</span>
      <span id="headerHostingPill" class="pill ok">LOCAL ONLY</span>
    </div>
    <div class="controls">
      <span id="lastUpdate" class="mono muted">Connecting...</span>
      <button onclick="triggerScan()">Scan System Models</button>
      <button onclick="refreshAll()">Refresh</button>
    </div>
  </header>

  <main>
    <img src="/assets/roshi-model-manager-mcp-header.png" alt="Roshi's Model Manager MCP" style="width:100%;max-height:240px;object-fit:cover;object-position:center 38%;border-radius:14px;border:1px solid var(--gold-soft);box-shadow:0 12px 32px rgba(0,0,0,0.45);" />

    <!-- 1. System Status -->
    <div class="grid-2" id="hardwareCards"></div>

    <!-- 1b. Hosting & Intranet (LAN) Access -->
    <div class="card" id="hostingCard">
      <h2>
        <span>Hosting &amp; Intranet (LAN) Access</span>
        <span id="hostingStatusPill" class="pill ok">LOCAL ONLY</span>
      </h2>
      <div id="hostingBox" class="empty">Loading hosting mode...</div>
    </div>

    <!-- 2. Running Stuff (Managed Models, External GPU Processes & VRAM Queue) -->
    <div class="card">
      <h2><span>Managed Running Models &amp; Active Leases</span><span id="managedCount" class="pill">0</span></h2>
      <div id="managedTable"></div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h2><span>Unmanaged External GPU &amp; Model Processes</span><span id="extCount" class="pill">0</span></h2>
        <div id="externalTable"></div>
      </div>
      <div class="card">
        <h2><span>Collaborative VRAM Wait Queue</span><span id="queueCount" class="pill">0</span></h2>
        <div id="queueTable"></div>
      </div>
    </div>

    <!-- 3. Hardware-Aware Model & Task Search -->
    <div class="card">
      <h2>
        <span>Hardware-Aware Model &amp; Task Search ("What fits my machine for...?")</span>
        <span class="mono muted">Local + Curated + Live Hugging Face Hub</span>
      </h2>
      <div class="task-row">
        <input id="taskQuery" type="text" placeholder="Describe any need: fast python coding, hallucination eval, german asr, flux image, ambient music..." value="decision eval" />
        <button onclick="searchCompatible(true)">Search Hub + Local</button>
        <button onclick="searchCompatible(false)">Local / Curated Only</button>
      </div>
      <div id="taskResult" class="empty">Describe any need to discover compatible models automatically filtered for your GPUs, RAM, disk, and runners.</div>
    </div>

    <!-- 4. Hugging Face Accounts & Credentials -->
    <div class="card">
      <h2>
        <span>Hugging Face Accounts &amp; Credentials</span>
        <span id="hfAuthBadge" class="pill">Checking...</span>
      </h2>
      <div id="accountsBox" class="empty">Loading credential status...</div>
    </div>

    <!-- 5. Runners & Live Event Feed -->
    <div class="grid-2">
      <div class="card">
        <h2><span>Runner Adapters</span><span id="runnerCount" class="pill">0</span></h2>
        <div id="runnersTable"></div>
      </div>
      <div class="card">
        <h2><span>Live Collaboration Event Feed (SSE)</span></h2>
        <div id="eventsBox" class="events"></div>
      </div>
    </div>
  </main>

  <script>
    const esc = (s) => String(s ?? '').replace(/[&<>"']/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));
    let lastHostingInfo = null;
    let revealedBearerToken = null;

    function getStoredToken() {
      try { return sessionStorage.getItem('roshi_models_bearer_token') || ''; } catch (_) { return ''; }
    }
    function setStoredToken(tok) {
      try {
        if (tok) sessionStorage.setItem('roshi_models_bearer_token', tok);
        else sessionStorage.removeItem('roshi_models_bearer_token');
      } catch (_) {}
    }
    async function apiFetch(url, opts = {}) {
      const headers = Object.assign({}, opts.headers || {});
      const tok = getStoredToken();
      if (tok && !headers['Authorization']) headers['Authorization'] = 'Bearer ' + tok;
      let resp = await fetch(url, Object.assign({}, opts, { headers }));
      if (resp.status === 401) {
        const entered = window.prompt('This Roshi Model Manager instance requires a Bearer token for LAN access. Paste your rsh_... token:');
        if (entered && entered.trim()) {
          setStoredToken(entered.trim());
          headers['Authorization'] = 'Bearer ' + entered.trim();
          resp = await fetch(url, Object.assign({}, opts, { headers }));
        }
      }
      return resp;
    }

    function renderStatus(data) {
      const hw = data.hardware || {};
      const cards = [];
      (hw.gpus || []).forEach(g => {
        const pct = g.vram_total_mb ? Math.round((g.vram_used_mb / g.vram_total_mb) * 100) : 0;
        const isIg = g.gpu_type === 'integrated';
        const memLabel = isIg ? 'Shared GPU Memory' : 'Dedicated VRAM';
        cards.push(`
          <div class="card">
            <h2><span>GPU ${g.index}: ${esc(g.name)}</span><span class="pill ${pct > 85 ? 'warn' : 'ok'}">${isIg ? 'Integrated' : pct + '% VRAM'}</span></h2>
            <div class="bar-wrap"><div class="bar-fill ${pct > 85 ? 'high' : ''}" style="width:${pct}%"></div></div>
            <div class="kv"><span>${memLabel} Used / Total</span><strong>${g.vram_used_mb} / ${g.vram_total_mb} MiB</strong></div>
            <div class="kv"><span>Free ${isIg ? 'Pool' : 'VRAM'}</span><strong>${g.vram_free_mb} MiB</strong></div>
            <div class="kv"><span>Backends / Arch</span><strong>${esc(g.cuda_arch || (g.supported_backends || []).join(', ') || g.compute_capability || '-')}</strong></div>
          </div>
        `);
      });
      const ramPct = Math.round(hw.ram_used_pct || 0);
      cards.push(`
        <div class="card">
          <h2><span>System Memory & Vault Disk</span><span class="pill accent">${esc(hw.os)} ${esc(hw.arch)}</span></h2>
          <div class="bar-wrap"><div class="bar-fill ${ramPct > 85 ? 'high' : ''}" style="width:${ramPct}%"></div></div>
          <div class="kv"><span>RAM Free / Total</span><strong>${hw.ram_free_mb} / ${hw.ram_total_mb} MiB (${ramPct}% used)</strong></div>
          <div class="kv"><span>Vault Disk Free</span><strong>${hw.disk_free_gb} GB</strong></div>
          <div class="kv"><span>Active Leases</span><strong>${(data.active_leases || []).length}</strong></div>
        </div>
      `);
      document.getElementById('hardwareCards').innerHTML = cards.join('');

      const managed = data.managed_instances || [];
      document.getElementById('managedCount').textContent = managed.length;
      document.getElementById('managedTable').innerHTML = managed.length === 0
        ? '<div class="empty">No managed model instances running. Ask an agent or use CLI <code>start</code> / <code>ensure-task</code>.</div>'
        : `<table><thead><tr><th>Model</th><th>Runner</th><th>Endpoint</th><th>VRAM</th><th>Leases / Owner</th><th>Actions</th></tr></thead><tbody>` +
          managed.map(i => `
            <tr>
              <td><strong>${esc(i.model_name)}</strong><br><span class="pill">${esc(i.modality)}</span> ${i.pinned ? '<span class="pill warn">PINNED</span>' : ''}</td>
              <td class="mono">${esc(i.runner_id)}<br><span class="muted">PID ${esc(i.pid || '-')}</span></td>
              <td class="mono">${esc(i.endpoint_url || '-')}</td>
              <td class="mono">${esc(i.measured_vram_mb || i.estimated_vram_mb)} MiB</td>
              <td>${(i.leases || []).map(l => `<span class="pill accent">${esc(l.owner)}</span> <span class="muted">${esc(l.purpose)}</span>`).join('<br>') || '<span class="muted">unleased</span>'}</td>
              <td><button class="danger" onclick="stopInstance('${esc(i.instance_id)}')">Stop</button></td>
            </tr>`).join('') + '</tbody></table>';

      const ext = data.external_processes || [];
      document.getElementById('extCount').textContent = ext.length;
      document.getElementById('externalTable').innerHTML = ext.length === 0
        ? '<div class="empty">No unmanaged GPU or model server processes detected.</div>'
        : `<table><thead><tr><th>PID</th><th>Process</th><th>Kind</th><th>VRAM</th><th>RAM</th></tr></thead><tbody>` +
          ext.map(p => `<tr><td class="mono">${p.pid}</td><td>${esc(p.process_name)}</td><td><span class="pill">${esc(p.detected_kind)}</span></td><td class="mono">${p.vram_mb} MiB</td><td class="mono">${p.ram_mb} MiB</td></tr>`).join('') + '</tbody></table>';

      const q = data.vram_queue || [];
      document.getElementById('queueCount').textContent = q.length;
      document.getElementById('queueTable').innerHTML = q.length === 0
        ? '<div class="empty">VRAM queue is empty.</div>'
        : `<table><thead><tr><th>Requester</th><th>Task / Model</th><th>Needs</th><th>Status</th></tr></thead><tbody>` +
          q.map(x => `<tr><td>${esc(x.requester)}</td><td class="mono">${esc(x.model_id || x.task)}</td><td class="mono">${x.required_vram_mb} MiB</td><td><span class="pill ${x.status === 'ready' ? 'ok' : 'warn'}">${esc(x.status)}</span></td></tr>`).join('') + '</tbody></table>';

      const ev = (data.recent_events || []).slice().reverse();
      document.getElementById('eventsBox').innerHTML = ev.length === 0
        ? '<div class="empty">No events recorded yet.</div>'
        : ev.map(e => `<div class="event-line"><span class="pill">${esc(e.event_type)}</span> <span class="muted">[${esc(e.actor)}]</span> ${esc(e.summary)}</div>`).join('');

      document.getElementById('lastUpdate').textContent = 'Updated ' + new Date().toLocaleTimeString();
    }

    async function refreshAll() {
      try {
        const [st, rn, ac, ho] = await Promise.all([
          apiFetch('/api/v1/status').then(r => r.json()),
          apiFetch('/api/v1/runners').then(r => r.json()),
          apiFetch('/api/v1/accounts').then(r => r.json()).catch(() => null),
          apiFetch('/api/v1/hosting').then(r => r.json()).catch(() => null),
        ]);
        renderStatus(st);
        if (ac) renderAccounts(ac);
        if (ho && ho.mode) renderHosting(ho);
        const runners = rn.runners || [];
        document.getElementById('runnerCount').textContent = runners.filter(r => r.installed).length + '/' + runners.length + ' installed';
        document.getElementById('runnersTable').innerHTML = `<table><thead><tr><th>Runner</th><th>Status</th><th>Modalities</th></tr></thead><tbody>` +
          runners.map(r => `<tr><td><strong>${esc(r.runner_id)}</strong></td><td><span class="pill ${r.installed ? 'ok' : ''}">${r.installed ? 'installed' : 'available'}</span></td><td class="mono muted">${esc((r.modalities || []).join(', '))}</td></tr>`).join('') + '</tbody></table>';
        document.getElementById('liveDot').classList.remove('offline');
      } catch (e) {
        document.getElementById('liveDot').classList.add('offline');
      }
    }

    function renderHosting(h) {
      lastHostingInfo = h;
      const isLan = !!h.intranet_enabled;
      const pillText = isLan ? 'INTRANET (LAN)' : 'LOCAL ONLY';
      const pillCls = isLan ? 'pill warn' : 'pill ok';
      const hdrPill = document.getElementById('headerHostingPill');
      const cardPill = document.getElementById('hostingStatusPill');
      if (hdrPill) { hdrPill.textContent = pillText; hdrPill.className = pillCls; }
      if (cardPill) { cardPill.textContent = pillText; cardPill.className = pillCls; }

      const toggleBtn = isLan
        ? `<button class="danger" onclick="toggleHostingMode('local_only')">Switch to Local Only</button>`
        : `<button class="primary" onclick="toggleHostingMode('intranet')">Enable Intranet Access</button>`;

      const syncBadge = h.server_manager_synced
        ? `<span class="pill accent">Server Manager Synced</span>`
        : `<span class="pill">Standalone Hosting</span>`;

      const restartNote = h.restart_required
        ? `<div class="muted" style="font-size:12px;margin-top:8px;color:var(--warn);">Socket bind updated to <code>${esc(h.bind_host)}</code>. Restart daemon (<code>roshi-models daemon restart</code> or via Server Manager) if direct LAN IP access is needed immediately.</div>`
        : '';

      if (!isLan) {
        revealedBearerToken = null;
        document.getElementById('hostingBox').innerHTML = `
          <div class="hosting-grid">
            <div>
              <div style="font-size:13px;">Bound strictly to loopback (<code>127.0.0.1</code>). Canonical URL: <a href="${esc(h.canonical_url)}" class="hosting-url-chip" style="padding:2px 8px;">${esc(h.canonical_url)}</a> ${syncBadge}</div>
              <div class="muted" style="font-size:12px;margin-top:6px;">Enable Intranet (LAN) access to connect from phones, tablets, or other machines on your private network with mandatory Bearer authentication.</div>
            </div>
            <div>${toggleBtn}</div>
          </div>${restartNote}`;
        return;
      }

      const urls = h.intranet_urls || [h.canonical_url];
      const urlChips = urls.map(u => `<a class="hosting-url-chip" href="${esc(u)}" target="_blank" rel="noopener">${esc(u)}</a>`).join('');
      const tokenDisplay = revealedBearerToken
        ? `<code style="color:var(--gold);user-select:all;">${esc(revealedBearerToken)}</code> <button onclick="hideHostingToken()">Hide</button>`
        : `<code class="muted">${esc(h.token_preview || 'rsh_...')}</code> <button onclick="revealHostingToken()">Reveal Token</button>`;

      document.getElementById('hostingBox').innerHTML = `
        <div class="hosting-grid">
          <div>
            <span class="pill gold">Bearer Auth Required</span>
            ${syncBadge}
            <span class="muted" style="font-size:12px;margin-left:6px;">Reachable on your private LAN</span>
          </div>
          <div style="display:flex;gap:8px;flex-wrap:wrap;">
            <button onclick="copyConnectInfo()">Copy Connect Info</button>
            ${toggleBtn}
          </div>
        </div>
        <div class="hosting-urls">${urlChips}</div>
        <div class="hosting-token-bar">
          <span class="muted" style="font-size:12px;">LAN Bearer Token (local reveal only):</span>
          ${tokenDisplay}
          <button onclick="rotateHostingToken()">Rotate Token</button>
          <span id="hostingFeedback" class="muted" style="font-size:12px;margin-left:auto;"></span>
        </div>${restartNote}`;
    }

    async function toggleHostingMode(mode) {
      revealedBearerToken = null;
      const res = await apiFetch('/api/v1/hosting', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({mode, require_auth: true, rotate_token: false}),
      }).then(r => r.json());
      if (res && res.mode) renderHosting(res);
    }

    async function revealHostingToken() {
      const res = await apiFetch('/api/v1/hosting?reveal_token=1').then(r => r.json());
      if (res && res.bearer_token) {
        revealedBearerToken = res.bearer_token;
        renderHosting(res);
      } else {
        const fb = document.getElementById('hostingFeedback');
        if (fb) fb.textContent = 'Token reveal is only allowed from this host machine (loopback).';
      }
    }

    function hideHostingToken() {
      revealedBearerToken = null;
      if (lastHostingInfo) renderHosting(lastHostingInfo);
    }

    async function rotateHostingToken() {
      revealedBearerToken = null;
      const res = await apiFetch('/api/v1/hosting', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({mode: lastHostingInfo ? lastHostingInfo.mode : 'intranet', require_auth: true, rotate_token: true}),
      }).then(r => r.json());
      if (res && res.mode) {
        renderHosting(res);
        const fb = document.getElementById('hostingFeedback');
        if (fb) fb.textContent = 'Bearer token rotated.';
      }
    }

    async function copyConnectInfo() {
      const h = lastHostingInfo;
      if (!h) return;
      const lines = [
        "Roshi's Model Manager — Intranet (LAN) Access",
        'URLs: ' + (h.intranet_urls || [h.canonical_url]).join(' , '),
        'Auth: Authorization: Bearer ' + (revealedBearerToken || (h.token_preview || '<REVEAL_ON_HOST>')),
        (h.connect_instructions && h.connect_instructions.curl_example) ? ('Example: ' + h.connect_instructions.curl_example) : '',
      ].filter(Boolean).join('\\n');
      try {
        await navigator.clipboard.writeText(lines);
        const fb = document.getElementById('hostingFeedback');
        if (fb) fb.textContent = 'Connect info copied!';
      } catch (_) {
        window.prompt('Copy LAN connect info:', lines);
      }
    }

    function renderAccounts(data) {
      const badge = document.getElementById('hfAuthBadge');
      if (data.hf_token_configured) {
        badge.className = 'pill ok';
        badge.textContent = `HF Auth Ready · ${data.hf_token_source || 'configured'} (${data.hf_token_preview || '***'})`;
      } else {
        badge.className = 'pill';
        badge.textContent = 'Public Hub Only (No HF Token)';
      }
      const list = data.accounts || [];
      const selectorNote = data.active_account_selector
        ? `<div class="muted" style="font-size:12px;margin-bottom:8px;">Active account selector env: <span class="pill accent">${esc(data.active_account_selector)}</span></div>`
        : '';
      const hint = '<div class="muted" style="font-size:12px;margin-top:8px;">Add tokens securely via CLI <code>roshi-models accounts add &lt;alias&gt;</code>, Antigravity\'s <strong>Accounts</strong> tab, or <code>~/.env</code>. Raw tokens are never displayed.</div>';
      if (list.length === 0) {
        document.getElementById('accountsBox').innerHTML = selectorNote + '<div class="empty">No stored accounts in <code>accounts.json</code> yet.</div>' + hint;
        return;
      }
      document.getElementById('accountsBox').innerHTML = selectorNote +
        `<table><thead><tr><th>Alias</th><th>Provider</th><th>User</th><th>Labels</th><th>Token</th><th>Actions</th></tr></thead><tbody>` +
        list.map(a => `<tr>
          <td><strong>${esc(a.alias)}</strong> ${a.is_default ? '<span class="pill ok">DEFAULT</span>' : ''}</td>
          <td class="mono">${esc(a.provider)}</td>
          <td class="mono muted">${esc(a.username || '-')}</td>
          <td>${(a.labels || []).map(l => `<span class="pill accent">${esc(l)}</span>`).join(' ') || '<span class="muted">-</span>'}</td>
          <td class="mono">${a.token_configured ? `<span class="pill ok">${esc(a.token_preview || '***')}</span>` : '<span class="pill warn">missing</span>'}${a.token_env ? ` <span class="muted">(${esc(a.token_env)})</span>` : ''}</td>
          <td>${a.is_default ? '<span class="muted">active</span>' : `<button onclick="setDefaultAccount('${esc(a.alias)}','${esc(a.provider)}')">Set Default</button>`}</td>
        </tr>`).join('') + '</tbody></table>' + hint;
    }

    async function setDefaultAccount(alias, provider) {
      await apiFetch('/api/v1/accounts', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({action: 'set_default', alias, provider})});
      refreshAll();
    }

    async function stopInstance(id) {
      await apiFetch('/api/v1/models/stop', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({instance_id: id})});
      refreshAll();
    }

    async function triggerScan() {
      document.getElementById('lastUpdate').textContent = 'Scanning caches...';
      await apiFetch('/api/v1/scan', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({})});
      refreshAll();
    }

    async function searchCompatible(includeOnline) {
      const q = document.getElementById('taskQuery').value.trim();
      if (!q) return;
      document.getElementById('taskResult').innerHTML = '<div class="empty">Searching local catalog' + (includeOnline ? ' + Hugging Face Hub' : '') + ' and checking hardware fit...</div>';
      const url = '/api/v1/models/search-compatible?need=' + encodeURIComponent(q) + '&include_online=' + (includeOnline ? 'true' : 'false') + '&limit=12';
      const res = await apiFetch(url).then(r => r.json());
      const items = res.results || [];
      const badgeCls = v => v === 'fits_gpu_now' ? 'ok' : (v === 'fits_secondary_gpu' ? 'accent' : 'warn');
      document.getElementById('taskResult').innerHTML =
        `<div style="margin-bottom:8px;">Modality: <span class="pill accent">${esc(res.resolved_modality)}</span> · Matches: <span class="pill ok">${items.length} compatible</span>${res.filtered_out_incompatible ? ` · <span class="muted">${res.filtered_out_incompatible} too large filtered out</span>` : ''}</div>` +
        (items.length === 0 ? '<div class="empty">No compatible models matched. Try broader keywords.</div>' :
          `<table><thead><tr><th>Model</th><th>Origin</th><th>Fit Verdict</th><th>Est. VRAM / Disk</th><th>Runner</th></tr></thead><tbody>` +
          items.map(m => `<tr>
            <td><strong>${esc(m.display_name)}</strong><br><span class="muted" style="font-size:12px;">${esc(m.fit_reason)}</span></td>
            <td><span class="pill">${esc(m.source_origin)}</span></td>
            <td><span class="pill ${badgeCls(m.fit_verdict)}">${esc(m.fit_verdict)}</span></td>
            <td class="mono">${m.estimated_vram_mb} MiB<br><span class="muted">${m.disk_gb} GB</span></td>
            <td class="mono">${esc(m.recommended_runner)}<br><span class="pill ${m.runner_ready ? 'ok' : ''}">${m.runner_ready ? 'ready' : 'install'}</span></td>
          </tr>`).join('') + '</tbody></table>');
    }

    refreshAll();
    try {
      const es = new EventSource('/api/v1/events');
      es.addEventListener('status', (ev) => {
        try { renderStatus(JSON.parse(ev.data)); } catch (_) {}
      });
      es.onerror = () => document.getElementById('liveDot').classList.add('offline');
      es.onopen = () => document.getElementById('liveDot').classList.remove('offline');
    } catch (_) {}
    setInterval(refreshAll, 15000);
  </script>
__ROSHI_APP_INSTALL_WIDGET__
</body>
</html>
"""

DASHBOARD_HTML = _DASHBOARD_BODY.replace(
    "__ROSHI_APP_INSTALL_WIDGET__",
    render_app_install_widget("Roshi's Model Manager", "https://roshi.models.local/"),
)
