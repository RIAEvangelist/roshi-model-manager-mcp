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
  <link rel="manifest" href="/manifest.webmanifest" />
  <link rel="icon" type="image/png" href="/assets/logo.png" />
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
    html, body { max-width: 100%; overflow-x: clip; }
    body {
      margin: 0; font-family: var(--sans); background: var(--bg); color: var(--text);
      line-height: 1.45;
    }
    .sr-only {
      position: absolute; width: 1px; height: 1px; padding: 0; margin: -1px;
      overflow: hidden; clip: rect(0, 0, 0, 0); white-space: nowrap; border: 0;
    }
    .skip-link {
      position: fixed; top: -120px; left: 16px; z-index: 1200;
      background: #f2cf83; color: #08101c; padding: 10px 14px; border-radius: 8px;
      font-weight: 800; font-size: 13px; border: 2px solid #ffffff; text-decoration: none;
    }
    .skip-link:focus, .skip-link:focus-visible { top: 12px; }
    :focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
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
    button.danger { border-color: rgba(248,113,113,0.4); color: var(--danger); }
    main { max-width: 1360px; margin: 0 auto; padding: 20px 24px 48px; display: grid; gap: 18px; }
    .grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 16px; }
    .grid-2 > *, main > * { min-width: 0; }
    .card {
      background: var(--card); border: 1px solid var(--border); border-radius: 12px;
      padding: 16px 18px; min-width: 0; overflow: hidden;
    }
    .card h2 {
      margin: 0 0 12px; font-size: 13px; text-transform: uppercase; letter-spacing: 0.06em;
      color: var(--muted); display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap;
      cursor: pointer; user-select: none;
    }
    .card h2:hover { color: var(--text); }
    .card h2 > span:first-child::before {
      content: "▾"; display: inline-block; margin-right: 7px; color: var(--gold);
      font-size: 11px; transition: transform 0.16s ease;
    }
    .card.collapsed h2 { margin-bottom: 0; }
    .card.collapsed h2 > span:first-child::before { transform: rotate(-90deg); }
    .card.collapsed > :not(h2) { display: none !important; }
    .kill-btn { padding: 3px 9px; font-size: 11px; border-radius: 6px; }
    .bar-wrap { background: #0f172a; border-radius: 8px; height: 10px; overflow: hidden; border: 1px solid var(--border); margin: 6px 0 8px; }
    .bar-fill { height: 100%; background: linear-gradient(90deg, var(--accent), var(--accent2)); transition: width 0.35s ease; }
    .bar-fill.high { background: linear-gradient(90deg, var(--warn), var(--danger)); }
    .kv { display: flex; justify-content: space-between; align-items: baseline; gap: 14px; font-size: 13px; color: var(--muted); padding: 2px 0; }
    .kv strong { color: var(--text); font-family: var(--mono); text-align: right; word-break: break-word; }
    .table-wrap { width: 100%; overflow-x: auto; -webkit-overflow-scrolling: touch; }
    table { width: 100%; border-collapse: collapse; font-size: 13px; }
    th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); vertical-align: middle; }
    th { color: var(--muted); font-weight: 600; font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; white-space: nowrap; }
    .num { font-family: var(--mono); font-size: 12px; white-space: nowrap; text-align: right; }
    .filter-btn { font-size: 11px; padding: 3px 9px; border-radius: 999px; }
    .filter-btn.active { border-color: var(--gold); color: var(--gold); }
    @media (max-width: 900px) {
      header { padding: 12px 14px; flex-wrap: wrap; gap: 10px; }
      .controls { flex-wrap: wrap; }
      main { padding: 14px 12px 40px; gap: 14px; min-width: 0; }
      .grid-2 { grid-template-columns: minmax(0, 1fr); }
      .card { padding: 14px; max-inline-size: 100%; overflow-wrap: anywhere; }
      .task-row { flex-wrap: wrap; }
    }
    .pill {
      display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; white-space: nowrap;
      font-family: var(--mono); background: var(--card2); border: 1px solid var(--border);
    }
    .mokugyo-loader {
      display: flex; flex-direction: column; align-items: center; justify-content: center;
      gap: 10px; padding: 18px 16px; text-align: center; grid-column: 1 / -1;
    }
    .mokugyo-loader.compact { flex-direction: row; padding: 12px 14px; gap: 16px; text-align: left; justify-content: flex-start; }
    .mokugyo-stage { position: relative; width: 132px; height: 106px; flex-shrink: 0; }
    .mokugyo-loader.compact .mokugyo-stage { width: 88px; height: 70px; }
    .mokugyo-img {
      position: absolute; left: 8px; bottom: 0; width: 86px; height: 86px; object-fit: contain;
      transform-origin: 50% 82%; animation: drumPulse 1.2s ease-in-out infinite;
      filter: drop-shadow(0 6px 14px rgba(0, 0, 0, 0.55));
    }
    .mokugyo-loader.compact .mokugyo-img { left: 5px; width: 56px; height: 56px; }
    .mokugyo-mallet-img {
      position: absolute; left: 26px; top: 12px; width: 82px; height: auto; object-fit: contain;
      transform-origin: 92% 48%; animation: malletTap 1.2s cubic-bezier(0.45, 0.05, 0.55, 0.95) infinite;
      filter: drop-shadow(0 4px 10px rgba(0, 0, 0, 0.55)); pointer-events: none;
    }
    .mokugyo-loader.compact .mokugyo-mallet-img { left: 17px; top: 8px; width: 54px; }
    .mokugyo-overlay { position: absolute; inset: 0; width: 100%; height: 100%; overflow: visible; pointer-events: none; }
    .mokugyo-ripple { transform-origin: 44px 36px; animation: rippleOut 1.2s ease-out infinite; }
    .mokugyo-ripple-2 { transform-origin: 44px 36px; animation: rippleOut 1.2s ease-out 0.14s infinite; }
    @keyframes malletTap {
      0%, 100% { transform: rotate(20deg); }
      38% { transform: rotate(0deg); }
      45% { transform: rotate(-2deg); }
      68% { transform: rotate(15deg); }
    }
    @keyframes drumPulse {
      0%, 39%, 100% { transform: scale(1, 1); }
      45% { transform: scale(1.045, 0.96); }
      56% { transform: scale(0.99, 1.015); }
    }
    @keyframes rippleOut {
      0%, 39% { opacity: 0; transform: scale(0.4); }
      46% { opacity: 0.9; transform: scale(0.75); }
      95% { opacity: 0; transform: scale(1.9); }
      100% { opacity: 0; transform: scale(1.9); }
    }
    .loader-caption { font-size: 13px; color: var(--gold); letter-spacing: 0.02em; }
    .loader-sub { font-size: 12px; color: var(--muted); }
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
    .modal-bg { position: fixed; inset: 0; background: rgba(4, 10, 20, 0.78); display: none; align-items: center; justify-content: center; z-index: 999; padding: 18px; }
    .modal-bg.open { display: flex; }
    .modal-box { width: 100%; max-width: 640px; max-height: 85vh; overflow: auto; background: var(--card); border: 1px solid var(--gold-soft); border-radius: 14px; padding: 18px 20px; box-shadow: 0 24px 60px rgba(0,0,0,0.55); }
    .reclaim-row { display: flex; align-items: center; justify-content: space-between; gap: 10px; padding: 8px 10px; border: 1px solid var(--border); border-radius: 9px; background: rgba(8,16,28,0.65); margin-bottom: 8px; }
    .reclaim-row label { display: flex; align-items: flex-start; gap: 10px; cursor: pointer; flex: 1; font-size: 13px; }
    .btn-reclaim { background: rgba(212,168,83,0.16); color: var(--gold); border: 1px solid var(--gold-soft); padding: 4px 10px; border-radius: 7px; font-size: 11.5px; font-weight: 700; cursor: pointer; }
    .btn-reclaim:hover { background: rgba(212,168,83,0.28); }
    .btn-reset-gpu { background: rgba(56,189,248,0.14); color: var(--cyan); border: 1px solid rgba(56,189,248,0.4); padding: 3px 9px; border-radius: 6px; font-size: 11.5px; font-weight: 600; cursor: pointer; }
    .btn-reset-gpu:hover { background: rgba(56,189,248,0.26); }
    .toast { position: fixed; right: 20px; bottom: 20px; z-index: 1200; max-width: 440px; padding: 12px 16px; border-radius: 10px; background: #102038; border: 1px solid var(--gold); color: var(--text); font-size: 13px; font-weight: 600; box-shadow: 0 14px 36px rgba(0,0,0,0.55); opacity: 0; transform: translateY(12px); pointer-events: none; transition: opacity .2s ease, transform .2s ease; }
    .toast.show { opacity: 1; transform: translateY(0); pointer-events: auto; }
    .toast.ok { border-color: var(--ok); }
    .toast.err { border-color: var(--danger); color: #fecaca; }
    .hosting-grid { display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; }
    .hosting-urls { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }
    .hosting-url-chip { display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px; border-radius: 999px; background: rgba(56,189,248,0.12); border: 1px solid rgba(56,189,248,0.35); color: var(--accent); font-family: var(--mono); font-size: 12px; text-decoration: none; }
    .hosting-token-bar { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; margin-top: 10px; padding: 8px 10px; border-radius: 9px; background: rgba(8,16,28,0.65); border: 1px solid var(--border); }
  </style>
</head>
<body>
  <a class="skip-link" href="#main-content">Skip to main content</a>
  <header>
    <div class="brand">
      <img src="/assets/logo.png" alt="Roshi's Model Manager" style="width:30px;height:30px;object-fit:contain;" />
      <span id="liveDot" class="dot"></span>
      <span>Roshi's Model Manager</span>
      <span class="pill" style="color:var(--gold);border-color:var(--gold-soft);">100% Local Supervisor</span>
    </div>
    <div class="controls">
      <span id="lastUpdate" class="mono muted">Connecting...</span>
      <button onclick="triggerScan()">Scan System Models</button>
      <button onclick="refreshAll()">Refresh</button>
    </div>
  </header>

  <main id="main-content" tabindex="-1">
    <img src="/assets/roshi-model-manager-mcp-header.png" alt="Roshi's Model Manager MCP" style="display:block;width:100%;height:auto;max-height:460px;object-fit:contain;background:#08101c;border-radius:14px;border:1px solid var(--gold-soft);box-shadow:0 12px 32px rgba(0,0,0,0.45);" />

    <!-- 1. System Status -->
    <div class="grid-2" id="hardwareCards">
      <div class="card mokugyo-loader">
        <div class="mokugyo-stage">
          <svg class="mokugyo-overlay" viewBox="0 0 132 106" fill="none" aria-hidden="true">
            <circle class="mokugyo-ripple" cx="44" cy="36" r="18" stroke="#d4a853" stroke-width="1.8"/>
            <circle class="mokugyo-ripple-2" cx="44" cy="36" r="18" stroke="#38bdf8" stroke-width="1.3"/>
          </svg>
          <img class="mokugyo-img" src="/assets/mokugyo.png" alt="Carved wooden Zen mokugyo" />
          <img class="mokugyo-mallet-img" src="/assets/mokugyo-mallet.png" alt="Zen mokugyo mallet" />
        </div>
        <div class="loader-caption">Gathering live GPU, NPU, RAM &amp; runner telemetry...</div>
        <div class="loader-sub">Listening to local hardware sensors</div>
      </div>
    </div>

    <!-- 2. Hardware-Aware Model & Task Search (Local + Curated + Live Hugging Face Hub) -->
    <div class="card" data-section="model-search">
      <h2>
        <span>Hardware-Aware Model &amp; Task Search ("What fits my machine for...?")</span>
        <span class="mono muted">Local + Curated + Live Hugging Face Hub</span>
      </h2>
      <div class="task-row">
        <input id="taskQuery" type="text" placeholder="Describe any need: fast python coding, hallucination eval, german asr, flux image, ambient music..." value="decision eval" onkeydown="if(event.key==='Enter')searchCompatible(true)" />
        <button onclick="searchCompatible(true)">Search Hub + Local</button>
        <button onclick="searchCompatible(false)">Local / Curated Only</button>
      </div>
      <div id="taskResult" class="empty">Describe any need to discover compatible models automatically filtered for your GPUs, RAM, disk, and runners.</div>
    </div>

    <!-- 3. Running Models & Live GPU Activity -->
    <div class="card" data-section="running-models">
      <h2><span>Running AI Models (Managed + Live Discovered)</span><span id="managedCount" class="pill">0</span></h2>
      <div class="table-wrap" id="managedTable"></div>
    </div>

    <div class="card" data-section="gpu-processes">
      <h2>
        <span>What's Actually Using the GPU (Live Per-Process Breakdown)</span>
        <span style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;" onclick="event.stopPropagation()">
          <button class="btn-reclaim" onclick="openReclaimModal()" title="Preview & clear Dedicated VRAM held by idle background apps, browser GPU helpers, or loaded models">Clear Idle VRAM</button>
          <button id="gpuFilterAll" class="filter-btn active" onclick="setGpuFilter('all')">All GPU Processes</button>
          <button id="gpuFilterAi" class="filter-btn" onclick="setGpuFilter('ai')">AI / Model Runners Only</button>
          <span id="extCount" class="pill">0</span>
        </span>
      </h2>
      <div class="table-wrap" id="externalTable"></div>
    </div>

    <div class="card" data-section="vram-queue">
      <h2><span>Collaborative VRAM Wait Queue</span><span id="queueCount" class="pill">0</span></h2>
      <div class="table-wrap" id="queueTable"></div>
    </div>

    <!-- 4. Runners & Live Event Feed -->
    <div class="grid-2">
      <div class="card" data-section="runners">
        <h2>
          <span>Runner Adapters</span>
          <span style="display:flex;gap:6px;align-items:center;" onclick="event.stopPropagation()">
            <button class="btn-reclaim" onclick="openAddRunnerModal()" title="Register a custom local runner executable">+ Add Runner</button>
            <span id="runnerCount" class="pill">0</span>
          </span>
        </h2>
        <div id="runnersLoader" style="display:none;margin-bottom:10px;"></div>
        <div class="table-wrap" id="runnersTable"></div>
      </div>
      <div class="card" data-section="events">
        <h2><span>Live Collaboration Event Feed (SSE)</span></h2>
        <div id="eventsBox" class="events"></div>
      </div>
    </div>

    <!-- 5. Hugging Face Accounts & Hosting (Collapsible) -->
    <div class="grid-2">
      <div class="card" data-section="accounts">
        <h2>
          <span>Hugging Face Accounts &amp; Credentials</span>
          <span id="hfAuthBadge" class="pill">Checking...</span>
        </h2>
        <div id="accountsBox" class="empty">Loading credential status...</div>
      </div>
      <div class="card" data-section="hosting">
        <h2>
          <span>Hosting &amp; Intranet (LAN) Access</span>
          <span id="hostingModeBadge" class="pill ok">Local Only</span>
        </h2>
        <div id="hostingBox" class="empty">Loading hosting mode...</div>
      </div>
    </div>
  </main>

  <!-- RECLAIM DEDICATED VRAM MODAL -->
  <div id="reclaimModal" class="modal-bg" onclick="if(event.target===this) closeReclaimModal()">
    <div class="modal-box">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;margin-bottom:8px;">
        <h3 style="margin:0;color:var(--gold);font-size:16px;">Clear / Reclaim Dedicated VRAM</h3>
        <button class="filter-btn" onclick="closeReclaimModal()">Close</button>
      </div>
      <p class="muted" style="font-size:12.5px;margin:0 0 12px;line-height:1.45;">
        Windows isolates Dedicated VRAM per process. Select loaded AI models to unload gracefully, browser GPU helpers to reset (tabs stay open), or idle background apps to stop so their VRAM returns to your GPU immediately.
      </p>
      <div id="reclaimBody"></div>
      <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;margin-top:14px;flex-wrap:wrap;">
        <span id="reclaimSummary" class="mono muted" style="font-size:12.5px;"></span>
        <div style="display:flex;gap:8px;">
          <button class="filter-btn" onclick="closeReclaimModal()">Cancel</button>
          <button id="reclaimExecBtn" class="primary" onclick="executeReclaimVram()">Reclaim Selected VRAM</button>
        </div>
      </div>
    </div>
  </div>

  <!-- ADD CUSTOM RUNNER MODAL -->
  <div id="addRunnerModal" class="modal-bg" onclick="if(event.target===this) closeAddRunnerModal()">
    <div class="modal-box" role="dialog" aria-modal="true" aria-label="Add Custom Runner Adapter" style="max-width:520px;">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;margin-bottom:10px;">
        <h3 style="margin:0;color:var(--gold);font-size:15.5px;">Add Custom Runner Adapter</h3>
        <button class="filter-btn" onclick="closeAddRunnerModal()">Close</button>
      </div>
      <p class="muted" style="font-size:12.5px;margin:0 0 12px;line-height:1.45;">
        Register any local inference server or CLI executable under <code>~/.roshi-model-manager-mcp/custom_runners/</code>.
      </p>
      <div style="display:grid;gap:10px;">
        <div><label class="muted" style="font-size:11.5px;display:block;margin-bottom:4px;">Runner ID *</label><input id="ar-id" style="width:100%;" placeholder="e.g. koboldcpp or sglang-local" /></div>
        <div><label class="muted" style="font-size:11.5px;display:block;margin-bottom:4px;">Display Name</label><input id="ar-name" style="width:100%;" placeholder="e.g. KoboldCpp Local Server" /></div>
        <div><label class="muted" style="font-size:11.5px;display:block;margin-bottom:4px;">Executable Command or Path *</label><input id="ar-exe" style="width:100%;" placeholder="e.g. koboldcpp.exe or C:\tools\runner.exe" /></div>
        <div style="display:grid;grid-template-columns:2fr 1fr;gap:10px;">
          <div><label class="muted" style="font-size:11.5px;display:block;margin-bottom:4px;">Modalities (comma-separated)</label><input id="ar-mods" style="width:100%;" value="llm" /></div>
          <div><label class="muted" style="font-size:11.5px;display:block;margin-bottom:4px;">Default Port</label><input id="ar-port" type="number" style="width:100%;" value="8090" /></div>
        </div>
        <div><label class="muted" style="font-size:11.5px;display:block;margin-bottom:4px;">Command Template (optional, space-separated)</label><input id="ar-cmd" style="width:100%;" placeholder="e.g. koboldcpp.exe --model {model_path} --port {port}" /></div>
      </div>
      <div style="display:flex;justify-content:flex-end;gap:8px;margin-top:14px;">
        <button class="filter-btn" onclick="closeAddRunnerModal()">Cancel</button>
        <button class="primary" onclick="submitAddRunner()">Add Runner</button>
      </div>
    </div>
  </div>

  <!-- IN-PAGE CONFIRM MODAL (works in embedded webviews where window.confirm is blocked) -->
  <div id="confirmModal" class="modal-bg" onclick="if(event.target===this) resolveConfirm(false)">
    <div class="modal-box" role="dialog" aria-modal="true" aria-labelledby="confirmTitle" style="max-width:460px;">
      <h3 id="confirmTitle" style="margin:0 0 8px;color:var(--gold);font-size:15.5px;">Confirm Action</h3>
      <p id="confirmMsg" class="muted" style="font-size:13px;margin:0 0 16px;line-height:1.5;white-space:pre-line;"></p>
      <div style="display:flex;justify-content:flex-end;gap:8px;">
        <button class="filter-btn" onclick="resolveConfirm(false)">Cancel</button>
        <button id="confirmOkBtn" class="danger" onclick="resolveConfirm(true)">Confirm</button>
      </div>
    </div>
  </div>
  <div id="toast" class="toast" role="status" aria-live="polite"></div>

  <script>
    function syncModelManagerDashboardLocale() {
      const supported = ['en', 'es', 'zh-Hans', 'hi', 'ar', 'pt', 'fr', 'ja', 'ko', 'de'];
      let chosen = null;
      try {
        const q = new URLSearchParams(window.location.search || '').get('lang');
        if (q) chosen = q.trim();
      } catch (_) {}
      if (!chosen) {
        try { chosen = window.localStorage.getItem('roshi_model_manager_site_lang'); } catch (_) {}
      }
      if (!chosen && typeof navigator !== 'undefined') {
        const langs = Array.isArray(navigator.languages) && navigator.languages.length ? navigator.languages : (navigator.language ? [navigator.language] : []);
        for (const raw of langs) {
          const lower = String(raw || '').toLowerCase();
          const exact = supported.find(c => c.toLowerCase() === lower);
          if (exact) { chosen = exact; break; }
          try {
            if (typeof Intl !== 'undefined' && typeof Intl.Locale === 'function') {
              const loc = new Intl.Locale(raw).maximize();
              if (loc.language === 'zh') { chosen = 'zh-Hans'; break; }
              if (supported.includes(loc.language)) { chosen = loc.language; break; }
            }
          } catch (_) {}
          const base = lower.split('-')[0];
          if (base === 'zh') { chosen = 'zh-Hans'; break; }
          if (supported.includes(base)) { chosen = base; break; }
        }
      }
      const locale = supported.includes(chosen) ? chosen : 'en';
      document.documentElement.lang = locale;
      document.documentElement.dir = locale === 'ar' ? 'rtl' : 'ltr';
    }
    syncModelManagerDashboardLocale();
    document.addEventListener('keydown', function (ev) {
      if (ev.key === 'Escape') {
        const am = document.getElementById('addRunnerModal');
        const cm = document.getElementById('confirmModal');
        const rm = document.getElementById('reclaimModal');
        if (am && am.classList.contains('open') && typeof closeAddRunnerModal === 'function') closeAddRunnerModal();
        if (cm && cm.classList.contains('open') && typeof resolveConfirm === 'function') resolveConfirm(false);
        if (rm && rm.classList.contains('open') && typeof closeReclaimModal === 'function') closeReclaimModal();
      }
    });
    const esc = (s) => String(s ?? '').replace(/[&<>"']/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));
    const fmtGb = (mb) => (Number(mb || 0) / 1024).toFixed(1);
    const COLLAPSE_KEY = 'roshi_mm_collapsed_v1';
    const getCollapsedSet = () => {
      try { return new Set(JSON.parse(localStorage.getItem(COLLAPSE_KEY) || '[]')); }
      catch (_) { return new Set(); }
    };
    const saveCollapsedSet = (set) => {
      try { localStorage.setItem(COLLAPSE_KEY, JSON.stringify([...set])); } catch (_) {}
    };
    function toggleCardCollapse(card) {
      if (!card) return;
      const key = card.getAttribute('data-section');
      const isNow = card.classList.toggle('collapsed');
      if (key) {
        const s = getCollapsedSet();
        if (isNow) s.add(key); else s.delete(key);
        saveCollapsedSet(s);
      }
    }
    function applySavedCollapses(root=document) {
      const s = getCollapsedSet();
      root.querySelectorAll('.card[data-section]').forEach(c => {
        if (s.has(c.getAttribute('data-section'))) c.classList.add('collapsed');
      });
    }
    document.addEventListener('click', (ev) => {
      const rib = ev.target.closest('button.runner-install-btn');
      if (rib) {
        ev.stopPropagation();
        installRunnerUi(rib.dataset.runner, rib.dataset.strategy || '', rib);
        return;
      }
      const rub = ev.target.closest('button.runner-uninstall-btn');
      if (rub) {
        ev.stopPropagation();
        uninstallRunnerUi(rub.dataset.runner, rub);
        return;
      }
      const rrm = ev.target.closest('button.runner-remove-btn');
      if (rrm) {
        ev.stopPropagation();
        removeCustomRunnerUi(rrm.dataset.runner, rrm);
        return;
      }
      const ub = ev.target.closest('button.unload-ollama-btn');
      if (ub) {
        ev.stopPropagation();
        unloadOllamaVram(ub);
        return;
      }
      const rb = ev.target.closest('button.reset-gpu-btn');
      if (rb) {
        ev.stopPropagation();
        resetBrowserGpuHelper(Number(rb.dataset.pid), rb.dataset.name || 'browser', Number(rb.dataset.vram || 0), rb);
        return;
      }
      const kb = ev.target.closest('button.kill-btn');
      if (kb) {
        ev.stopPropagation();
        killExternalProc(Number(kb.dataset.pid), kb.dataset.name || 'process', Number(kb.dataset.vram || 0), kb);
        return;
      }
      const h2 = ev.target.closest('.card > h2');
      if (!h2) return;
      if (ev.target.closest('button, a, input, select')) return;
      toggleCardCollapse(h2.parentElement);
    });
    applySavedCollapses();
    const mokugyoHtml = (caption, sub, compact=false) => `
      <div class="${compact ? 'mokugyo-loader compact' : 'card mokugyo-loader'}">
        <div class="mokugyo-stage">
          <svg class="mokugyo-overlay" viewBox="0 0 132 106" fill="none" aria-hidden="true">
            <circle class="mokugyo-ripple" cx="44" cy="36" r="18" stroke="#d4a853" stroke-width="1.8"/>
            <circle class="mokugyo-ripple-2" cx="44" cy="36" r="18" stroke="#38bdf8" stroke-width="1.3"/>
          </svg>
          <img class="mokugyo-img" src="/assets/mokugyo.png" alt="Carved wooden Zen mokugyo" />
          <img class="mokugyo-mallet-img" src="/assets/mokugyo-mallet.png" alt="Zen mokugyo mallet" />
        </div>
        <div><div class="loader-caption">${esc(caption)}</div>${sub ? `<div class="loader-sub">${esc(sub)}</div>` : ''}</div>
      </div>`;

    function renderStatus(data) {
      const hw = data.hardware || {};
      const cards = [];
      const collapsed = getCollapsedSet();
      const cCls = (k) => collapsed.has(k) ? 'card collapsed' : 'card';
      (hw.gpus || []).forEach(g => {
        const memPct = g.vram_total_mb ? Math.round((g.vram_used_mb / g.vram_total_mb) * 100) : 0;
        const utilPct = g.utilization_pct !== null && g.utilization_pct !== undefined ? Math.round(g.utilization_pct) : memPct;
        const isIg = g.gpu_type === 'integrated';
        const memLabel = isIg ? 'Shared GPU Memory' : 'Dedicated GPU Memory';
        const secKey = 'hw-gpu-' + g.index;
        cards.push(`
          <div class="${cCls(secKey)}" data-section="${secKey}">
            <h2><span>GPU ${g.index}: ${esc(g.name)}</span><span class="pill ${utilPct > 85 ? 'warn' : 'ok'}">${isIg ? 'Integrated' : 'Discrete'} · ${utilPct}% GPU</span></h2>
            <div class="bar-wrap"><div class="bar-fill ${utilPct > 85 ? 'high' : ''}" style="width:${utilPct}%"></div></div>
            <div class="kv"><span>${memLabel}</span><strong>${fmtGb(g.vram_used_mb)} / ${fmtGb(g.vram_total_mb)} GB (${memPct}%)</strong></div>
            ${!isIg && g.shared_vram_mb ? `<div class="kv"><span>Shared GPU Memory</span><strong>${fmtGb(g.shared_used_mb || 0)} / ${fmtGb(g.shared_vram_mb)} GB</strong></div>` : `<div class="kv"><span>Available Pool</span><strong>${fmtGb(g.vram_free_mb)} GB</strong></div>`}
            <div class="kv"><span>${isIg ? 'Backends' : 'CUDA / Temp'}</span><strong>${isIg ? esc((g.supported_backends || []).join(' · ')) : esc(g.cuda_arch || '-') + ' · ' + (g.temperature_c ?? '-') + '°C'}</strong></div>
          </div>
        `);
      });
      (hw.npus || []).forEach(n => {
        const secKey = 'hw-npu-' + n.index;
        cards.push(`
          <div class="${cCls(secKey)}" data-section="${secKey}">
            <h2><span>NPU ${n.index}: ${esc(n.name)}</span><span class="pill accent">NPU · Ready</span></h2>
            <div class="bar-wrap"><div class="bar-fill" style="width:4%"></div></div>
            <div class="kv"><span>Vendor</span><strong>${esc((n.vendor || 'npu').toUpperCase())}</strong></div>
            <div class="kv"><span>Backends</span><strong>${esc((n.supported_backends || []).join(' · '))}</strong></div>
            <div class="kv"><span>Best For</span><strong>Low-power decision / eval / embeddings</strong></div>
          </div>
        `);
      });

      const cpuPct = Math.round(hw.cpu_used_pct || 0);
      cards.push(`
        <div class="${cCls('hw-cpu')}" data-section="hw-cpu">
          <h2><span>CPU</span><span class="pill ${cpuPct > 85 ? 'warn' : 'ok'}">${cpuPct}% Load</span></h2>
          <div class="bar-wrap"><div class="bar-fill ${cpuPct > 85 ? 'high' : ''}" style="width:${cpuPct}%"></div></div>
          <div class="kv"><span>Processor</span><strong>${esc(hw.cpu_name || hw.arch)}</strong></div>
          <div class="kv"><span>Cores / Threads</span><strong>${hw.cpu_cores_physical || '-'}C / ${hw.cpu_cores_logical || '-'}T</strong></div>
          <div class="kv"><span>Clock / OS</span><strong>${hw.cpu_ghz ? hw.cpu_ghz + ' GHz' : '-'} · ${esc(hw.os)}</strong></div>
        </div>
      `);

      const ramPct = Math.round(hw.ram_used_pct || 0);
      cards.push(`
        <div class="${cCls('hw-ram')}" data-section="hw-ram">
          <h2><span>Memory (RAM)</span><span class="pill ${ramPct > 85 ? 'warn' : 'accent'}">${ramPct}% Used</span></h2>
          <div class="bar-wrap"><div class="bar-fill ${ramPct > 85 ? 'high' : ''}" style="width:${ramPct}%"></div></div>
          <div class="kv"><span>Used / Total</span><strong>${fmtGb(hw.ram_used_mb)} / ${fmtGb(hw.ram_total_mb)} GB</strong></div>
          <div class="kv"><span>Available</span><strong>${fmtGb(hw.ram_free_mb)} GB</strong></div>
          <div class="kv"><span>Active Leases / Queue</span><strong>${(data.active_leases || []).length} / ${(data.vram_queue || []).length}</strong></div>
        </div>
      `);

      const diskPct = Math.round(hw.disk_used_pct || 0);
      cards.push(`
        <div class="${cCls('hw-disk')}" data-section="hw-disk">
          <h2><span>Vault Disk Storage</span><span class="pill ${diskPct > 90 ? 'warn' : 'ok'}">${diskPct}% Full</span></h2>
          <div class="bar-wrap"><div class="bar-fill ${diskPct > 90 ? 'high' : ''}" style="width:${diskPct}%"></div></div>
          <div class="kv"><span>Free Space</span><strong>${hw.disk_free_gb ?? '-'} GB</strong></div>
          <div class="kv"><span>Used / Total</span><strong>${hw.disk_used_gb ?? '-'} / ${hw.disk_total_gb ?? '-'} GB</strong></div>
          <div class="kv"><span>Model Vault</span><strong>~/RoshiModels</strong></div>
        </div>
      `);
      document.getElementById('hardwareCards').innerHTML = cards.join('');

      const managed = data.managed_instances || [];
      const extModels = data.live_external_models || [];
      const totalLoaded = managed.length + extModels.length;
      document.getElementById('managedCount').textContent = totalLoaded + ' loaded';
      const rows = [];
      managed.forEach(i => {
        rows.push(`<tr>
          <td><strong>${esc(i.model_name)}</strong><br><span class="pill">${esc(i.modality)}</span> ${i.pinned ? '<span class="pill warn">PINNED</span>' : ''}</td>
          <td class="mono">${esc(i.runner_id)}<br><span class="muted">PID ${esc(i.pid || '-')}</span></td>
          <td class="mono">${esc(i.endpoint_url || '-')}</td>
          <td class="num">${esc(i.measured_vram_mb || i.estimated_vram_mb)} MiB</td>
          <td>${(i.leases || []).map(l => `<span class="pill accent">${esc(l.owner)}</span> <span class="muted">${esc(l.purpose)}</span>`).join('<br>') || '<span class="muted">unleased</span>'}</td>
          <td><button class="danger" onclick="stopInstance('${esc(i.instance_id)}')">Stop</button></td>
        </tr>`);
      });
      extModels.forEach(m => {
        rows.push(`<tr>
          <td><strong>${esc(m.model_name)}</strong><br><span class="pill accent">${esc(m.status || 'external')}</span>${m.quantization ? ` <span class="pill">${esc(m.quantization)}</span>` : ''}</td>
          <td class="mono">${esc(m.runner_id)}${m.pid ? `<br><span class="muted">PID ${m.pid}</span>` : ''}</td>
          <td class="mono">${esc(m.endpoint_url || '-')}</td>
          <td class="num">${m.vram_mb || 0} MiB<br><span class="muted">${esc(m.processor || '')}</span></td>
          <td><span class="muted">External (${esc(m.source)})</span></td>
          <td><span class="pill">external</span></td>
        </tr>`);
      });
      const extAll = data.external_processes || [];
      const ollamaUp = extAll.some(p => (p.detected_kind || '') === 'ollama');
      document.getElementById('managedTable').innerHTML = rows.length === 0
        ? `<div class="empty">No AI models are currently loaded in GPU/RAM.${ollamaUp ? ' (Ollama service is running idle with 0 models loaded.)' : ''} Use <code>start_model</code> or <code>ensure_task_model</code> to load one.</div>`
        : `<table><thead><tr><th>Model</th><th>Runner</th><th>Endpoint</th><th style="text-align:right">VRAM</th><th>Leases / Owner</th><th>Actions</th></tr></thead><tbody>` + rows.join('') + '</tbody></table>';

      window.__lastExtProcs = extAll;
      renderExternalProcesses();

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

    let gpuFilterMode = 'all';
    function setGpuFilter(mode) {
      gpuFilterMode = mode;
      document.getElementById('gpuFilterAll')?.classList.toggle('active', mode === 'all');
      document.getElementById('gpuFilterAi')?.classList.toggle('active', mode === 'ai');
      renderExternalProcesses();
    }
    const kindLabel = (k) => ({
      desktop_gpu_process: 'Desktop GPU',
      external_gpu_process: 'App GPU',
      python_gpu_process: 'Python GPU',
      python_ml_worker: 'Python AI',
      ollama: 'Ollama',
      'llama.cpp': 'llama.cpp',
      'nemo-speech.cpp': 'NeMo Speech',
      'roshi-speech-mcp': 'Roshi Speech',
      comfyui: 'ComfyUI',
      lmstudio: 'LM Studio',
    }[k] || k || 'GPU');
    const shortGpu = (p) => {
      if (p.gpu_name) {
        const s = p.gpu_name.replace('NVIDIA GeForce ', '').replace(' Laptop GPU', '').replace('(R)', '');
        return `GPU ${p.gpu_index}: ${s}`;
      }
      return p.is_ai_model_process ? 'Idle / CPU' : '—';
    };
    const PROTECTED_PROCS = new Set(['system', 'csrss.exe', 'dwm.exe', 'wininit.exe', 'lsass.exe', 'smss.exe', 'services.exe', 'registry', 'winlogon.exe']);
    let _toastTimer = null;
    function showToast(msg, kind = 'ok', ms = 4500) {
      const el = document.getElementById('toast');
      if (!el) return;
      el.textContent = msg;
      el.className = 'toast show ' + (kind || '');
      clearTimeout(_toastTimer);
      _toastTimer = setTimeout(() => el.classList.remove('show'), ms);
    }
    let _confirmResolver = null;
    function askConfirm(title, msg, okLabel = 'Confirm', okClass = 'danger') {
      return new Promise((resolve) => {
        _confirmResolver = resolve;
        const m = document.getElementById('confirmModal');
        document.getElementById('confirmTitle').textContent = title;
        document.getElementById('confirmMsg').textContent = msg;
        const okBtn = document.getElementById('confirmOkBtn');
        okBtn.textContent = okLabel;
        okBtn.className = okClass;
        m.classList.add('open');
      });
    }
    function resolveConfirm(val) {
      document.getElementById('confirmModal')?.classList.remove('open');
      if (_confirmResolver) {
        const fn = _confirmResolver;
        _confirmResolver = null;
        fn(Boolean(val));
      }
    }
    async function forceStatusRefresh() {
      const st = await fetch('/api/v1/status?force=1').then(r => r.json());
      renderStatus(st);
      return st;
    }
    async function killExternalProc(pid, name, vramMb, btnEl) {
      const ok = await askConfirm(
        `Stop ${name}?`,
        `PID ${pid} (${vramMb} MiB Dedicated VRAM)\\n\\nStopping this process terminates it and immediately returns its Dedicated VRAM to your GPU.`,
        'Stop & Free VRAM',
        'danger'
      );
      if (!ok) return;
      if (btnEl) { btnEl.disabled = true; btnEl.textContent = 'Stopping...'; }
      try {
        const res = await fetch('/api/v1/external/stop', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({pid, dry_run: false, include_children: true, actor: 'dashboard_user'}),
        }).then(r => r.json());
        await forceStatusRefresh();
        if (res.status === 'stopped') {
          showToast(`Stopped ${name} (PID ${pid}) — Dedicated VRAM freed and view refreshed.`, 'ok');
        } else if (res.status === 'not_found') {
          showToast(`${name} (PID ${pid}) had already exited — view refreshed.`, 'ok');
        } else {
          showToast('Could not stop process: ' + (res.error || res.status), 'err', 6000);
        }
      } catch (e) {
        showToast('Error stopping process: ' + e, 'err', 6000);
      }
    }
    async function resetBrowserGpuHelper(pid, name, vramMb, btnEl) {
      const ok = await askConfirm(
        `Clear VRAM for ${name}?`,
        `GPU helper PID ${pid} (${vramMb} MiB Dedicated VRAM)\\n\\nOnly the browser GPU helper restarts — your open tabs stay intact.`,
        'Clear VRAM',
        'primary'
      );
      if (!ok) return;
      if (btnEl) { btnEl.disabled = true; btnEl.textContent = 'Clearing...'; }
      try {
        const res = await fetch('/api/v1/external/stop', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({pid, dry_run: false, include_children: false, actor: 'dashboard_user'}),
        }).then(r => r.json());
        await forceStatusRefresh();
        if (res.status === 'stopped' || res.status === 'not_found') {
          showToast(`Reset ${name} GPU helper (PID ${pid}) — tabs kept open & VRAM refreshed.`, 'ok');
        } else {
          showToast('Could not reset GPU helper: ' + (res.error || res.status), 'err', 6000);
        }
      } catch (e) {
        showToast('Error resetting GPU helper: ' + e, 'err', 6000);
      }
    }
    async function unloadOllamaVram(btnEl) {
      if (btnEl) { btnEl.disabled = true; btnEl.textContent = 'Unloading...'; }
      try {
        const res = await fetch('/api/v1/vram/reclaim', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({unload_managed: false, unload_ollama: true, stop_pids: [], reset_gpu_pids: [], dry_run: false, actor: 'dashboard_user'}),
        }).then(r => r.json());
        await forceStatusRefresh();
        showToast(res.message || `Ollama VRAM unload complete (freed ${res.vram_freed_mb || 0} MiB).`, 'ok');
      } catch (e) {
        showToast('Error unloading Ollama VRAM: ' + e, 'err', 6000);
      } finally {
        if (btnEl) { btnEl.disabled = false; btnEl.textContent = 'Unload'; }
      }
    }
    function closeReclaimModal() {
      document.getElementById('reclaimModal')?.classList.remove('open');
    }
    function updateReclaimSummary() {
      const checks = [...document.querySelectorAll('#reclaimBody input[type="checkbox"]:checked')];
      const total = checks.reduce((acc, el) => acc + Number(el.dataset.vram || 0), 0);
      const sum = document.getElementById('reclaimSummary');
      if (sum) sum.textContent = checks.length ? `Selected: ${checks.length} item(s) · ~${total} MiB (${(total / 1024).toFixed(2)} GiB) Dedicated VRAM` : 'Nothing selected';
      const btn = document.getElementById('reclaimExecBtn');
      if (btn) btn.disabled = checks.length === 0;
    }
    async function openReclaimModal() {
      const modal = document.getElementById('reclaimModal');
      const body = document.getElementById('reclaimBody');
      if (!modal || !body) return;
      modal.classList.add('open');
      body.innerHTML = mokugyoHtml('Scanning Dedicated VRAM allocations...', 'Finding idle apps & loaded models safe to clear', true);
      try {
        const plan = await fetch('/api/v1/vram/reclaim', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({dry_run: true}),
        }).then(r => r.json());
        const rows = [];
        (plan.managed_models || []).forEach(m => {
          rows.push(`<div class="reclaim-row"><label><input type="checkbox" data-kind="managed" data-vram="${Number(m.vram_mb || 0)}" checked onchange="updateReclaimSummary()" /><div><strong>Unload Managed Model: ${esc(m.model_id)}</strong><br><span class="muted" style="font-size:12px;">Gracefully stops managed instance &amp; releases lease</span></div></label><span class="pill accent">${Number(m.vram_mb || 0)} MiB</span></div>`);
        });
        (plan.ollama_models || []).forEach(m => {
          rows.push(`<div class="reclaim-row"><label><input type="checkbox" data-kind="ollama" data-vram="${Number(m.vram_mb || 0)}" checked onchange="updateReclaimSummary()" /><div><strong>Unload Ollama Model: ${esc(m.model_name)}</strong><br><span class="muted" style="font-size:12px;">Unloads via keep_alive=0 (keeps Ollama running)</span></div></label><span class="pill accent">${Number(m.vram_mb || 0)} MiB</span></div>`);
        });
        (plan.process_candidates || []).forEach(c => {
          const badge = c.mode === 'reset_gpu'
            ? '<span class="pill accent">Reset GPU</span>'
            : '<span class="pill warn">Stop Idle App</span>';
          rows.push(`<div class="reclaim-row"><label><input type="checkbox" data-kind="${esc(c.mode)}" data-pid="${Number(c.pid)}" data-vram="${Number(c.vram_mb || 0)}" ${c.default_selected ? 'checked' : ''} onchange="updateReclaimSummary()" /><div><strong>${esc(c.process_name)}</strong> <span class="mono muted">(${c.pid})</span> ${badge}<br><span class="muted" style="font-size:12px;">${esc(c.safe_note)}</span></div></label><span class="pill">${Number(c.vram_mb || 0)} MiB</span></div>`);
        });
        body.innerHTML = rows.length ? rows.join('') : '<div class="empty">No non-OS Dedicated VRAM allocations found to clear!</div>';
        updateReclaimSummary();
      } catch (e) {
        body.innerHTML = `<div class="empty">Error scanning VRAM: ${esc(e.message || e)}</div>`;
      }
    }
    async function executeReclaimVram() {
      const checks = [...document.querySelectorAll('#reclaimBody input[type="checkbox"]:checked')];
      if (!checks.length) return;
      const unload_managed = checks.some(c => c.dataset.kind === 'managed');
      const unload_ollama = checks.some(c => c.dataset.kind === 'ollama');
      const reset_gpu_pids = checks.filter(c => c.dataset.kind === 'reset_gpu').map(c => Number(c.dataset.pid));
      const stop_pids = checks.filter(c => c.dataset.kind === 'stop_process').map(c => Number(c.dataset.pid));
      const body = document.getElementById('reclaimBody');
      if (body) body.innerHTML = mokugyoHtml('Reclaiming Dedicated VRAM...', 'Unloading models & clearing selected GPU allocations', true);
      try {
        const res = await fetch('/api/v1/vram/reclaim', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({unload_managed, unload_ollama, reset_gpu_pids, stop_pids, dry_run: false, actor: 'dashboard_user'}),
        }).then(r => r.json());
        closeReclaimModal();
        await forceStatusRefresh();
        const msg = res.message || `Reclaimed ${res.vram_freed_mb || 0} MiB Dedicated VRAM`;
        showToast(msg, 'ok', 5500);
        document.getElementById('lastUpdate').textContent = msg + ' · ' + new Date().toLocaleTimeString();
      } catch (e) {
        closeReclaimModal();
        showToast('Reclaim error: ' + e, 'err', 6000);
      }
    }
    function renderExternalProcesses() {
      const all = window.__lastExtProcs || [];
      const ext = gpuFilterMode === 'ai' ? all.filter(p => p.is_ai_model_process) : all;
      document.getElementById('extCount').textContent = ext.length + (gpuFilterMode === 'ai' ? ' AI' : '');
      document.getElementById('externalTable').innerHTML = ext.length === 0
        ? `<div class="empty">${gpuFilterMode === 'ai' ? 'No external AI model runner processes detected.' : 'No GPU or model server processes detected.'}</div>`
        : `<table><thead><tr><th>Process</th><th>Category</th><th>GPU</th><th style="text-align:right">GPU %</th><th style="text-align:right">Dedicated VRAM</th><th style="text-align:right">Shared / RAM</th><th style="text-align:right">Action</th></tr></thead><tbody>` +
          ext.map(p => {
            const pct = Number(p.gpu_util_pct || 0);
            const pctPill = pct > 0 ? `<span class="pill ${pct > 50 ? 'warn' : 'ok'}">${pct.toFixed(1)}%</span>` : '<span class="muted">0%</span>';
            const shr = p.shared_gpu_mb ? `${p.shared_gpu_mb} MiB shr · ` : '';
            const pname = String(p.process_name || '');
            const plow = pname.toLowerCase();
            const cmd = String(p.cmdline || '').toLowerCase();
            const isProt = PROTECTED_PROCS.has(plow) || Number(p.pid) <= 4;
            const isGpuHelper = cmd.includes('--type=gpu-process') && Number(p.vram_mb || 0) > 0;
            const isOllama = p.detected_kind === 'ollama';
            let actionCell = '';
            if (isProt) {
              actionCell = '<span class="pill muted" title="Critical OS process">OS</span>';
            } else {
              const btns = [];
              if (isOllama) {
                btns.push(`<button class="btn-reset-gpu unload-ollama-btn" title="Unload Ollama models from VRAM without killing Ollama">Unload</button>`);
              } else if (isGpuHelper) {
                btns.push(`<button class="btn-reset-gpu reset-gpu-btn" data-pid="${Number(p.pid)}" data-name="${esc(pname || 'browser')}" data-vram="${Number(p.vram_mb || 0)}" title="Restart only the GPU helper to free VRAM (keeps tabs open)">Clear VRAM</button>`);
              }
              btns.push(`<button class="danger kill-btn" data-pid="${Number(p.pid)}" data-name="${esc(pname || 'process')}" data-vram="${Number(p.vram_mb || 0)}">Kill</button>`);
              actionCell = `<span style="display:inline-flex;gap:5px;align-items:center;justify-content:flex-end;">${btns.join('')}</span>`;
            }
            return `<tr>
              <td><strong>${esc(p.process_name)}</strong> <span class="mono muted">(${p.pid})</span></td>
              <td><span class="pill ${p.is_ai_model_process ? 'accent' : ''}">${esc(kindLabel(p.detected_kind))}</span></td>
              <td class="mono muted" style="white-space:nowrap">${esc(shortGpu(p))}</td>
              <td class="num">${pctPill}</td>
              <td class="num">${p.vram_mb ? p.vram_mb + ' MiB' : '<span class="muted">0 MiB</span>'}</td>
              <td class="num muted">${shr}${p.ram_mb} MiB RAM</td>
              <td class="num">${actionCell}</td>
            </tr>`;
          }).join('') + '</tbody></table>';
    }

    function renderRunners(runners) {
      const list = runners || [];
      document.getElementById('runnerCount').textContent = list.filter(r => r.installed).length + '/' + list.length + ' installed';
      document.getElementById('runnersTable').innerHTML = `<table><thead><tr><th>Runner</th><th>Status</th><th>Modalities</th><th style="text-align:right">Action</th></tr></thead><tbody>` +
        list.map(r => {
          const rid = String(r.runner_id || '');
          const strat = String(r.install_strategy || '');
          const installed = Boolean(r.installed);
          const isCustom = Boolean(r.is_custom);
          const hasManaged = Boolean(r.has_managed_files);
          const statusHtml = installed
            ? `<span class="pill ok">installed</span>${isCustom ? ' <span class="pill accent">custom</span>' : (hasManaged ? ' <span class="pill">managed</span>' : '')}`
            : `<span class="pill">available</span>${isCustom ? ' <span class="pill accent">custom</span>' : ''}`;
          const btns = [];
          if (isCustom) {
            btns.push(`<button class="danger runner-remove-btn" data-runner="${esc(rid)}">Remove</button>`);
          } else if (!installed) {
            btns.push(`<button class="btn-reset-gpu runner-install-btn" data-runner="${esc(rid)}" data-strategy="${esc(strat)}">Install</button>`);
          } else if (hasManaged) {
            btns.push(`<button class="danger runner-uninstall-btn" data-runner="${esc(rid)}">Uninstall</button>`);
          } else if (strat !== 'external_app') {
            btns.push(`<button class="btn-reset-gpu runner-install-btn" data-runner="${esc(rid)}" data-strategy="${esc(strat)}" title="Install a Model Manager managed copy under ~/.cache/roshi-model-manager-mcp/">Install Managed</button>`);
          } else {
            btns.push(`<span class="pill muted" title="System-installed external app — manage via Windows Apps / winget">System App</span>`);
          }
          return `<tr>
            <td><strong>${esc(rid)}</strong>${r.version ? `<br><span class="mono muted" style="font-size:11px;">${esc(String(r.version).slice(0, 48))}</span>` : ''}</td>
            <td style="white-space:nowrap;">${statusHtml}</td>
            <td class="mono muted">${esc((r.modalities || []).join(', '))}</td>
            <td class="num" style="white-space:nowrap;">${btns.join(' ')}</td>
          </tr>`;
        }).join('') + '</tbody></table>';
    }
    async function refreshRunners(force = true) {
      const rn = await fetch('/api/v1/runners' + (force ? '?refresh=1' : '')).then(r => r.json());
      renderRunners(rn.runners || []);
      return rn;
    }
    function setRunnersLoader(show, caption = '', sub = '') {
      const el = document.getElementById('runnersLoader');
      if (!el) return;
      if (!show) { el.style.display = 'none'; el.innerHTML = ''; return; }
      el.style.display = 'block';
      el.innerHTML = mokugyoHtml(caption, sub, true);
    }
    async function installRunnerUi(runnerId, strategy, btnEl) {
      try {
        if (btnEl) { btnEl.disabled = true; btnEl.textContent = 'Checking...'; }
        const plan = await fetch('/api/v1/runners/install', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({runner_id: runnerId, dry_run: true}),
        }).then(r => r.json());
        const p = plan.plan || plan;
        if (strategy === 'external_app' && p.manual_commands) {
          showToast(`${runnerId}: ${p.manual_commands.join(' | ')}`, 'ok', 8000);
          return;
        }
        const details = [
          `Strategy: ${p.install_strategy || strategy || 'managed'}`,
          p.target_dir ? `Target: ${p.target_dir}` : '',
          p.asset_name ? `Release asset: ${p.asset_name}` : '',
          p.packages ? `Packages: ${p.packages.join(', ')}` : '',
        ].filter(Boolean).join('\\n');
        const ok = await askConfirm(
          `Install Runner "${runnerId}"?`,
          `${details}\\n\\nProceed with installing this runner into Roshi Model Manager's isolated cache?`,
          'Install Runner',
          'primary'
        );
        if (!ok) return;
        setRunnersLoader(true, `Installing ${runnerId}...`, 'Downloading binaries / creating isolated Python venv');
        const res = await fetch('/api/v1/runners/install', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({runner_id: runnerId, dry_run: false}),
        }).then(r => r.json());
        await refreshRunners(true);
        if (res.status === 'installed') {
          showToast(`Installed runner "${runnerId}" successfully!`, 'ok');
        } else if (res.status === 'manual_install_required') {
          const cmds = (res.plan && res.plan.manual_commands) ? res.plan.manual_commands.join(' | ') : 'Manual install required';
          showToast(`${runnerId}: ${cmds}`, 'ok', 8000);
        } else {
          showToast(`Install ${runnerId}: ${res.error || res.status}`, 'err', 7000);
        }
      } catch (e) {
        showToast('Runner install error: ' + e, 'err', 6000);
      } finally {
        setRunnersLoader(false);
        if (btnEl && btnEl.isConnected) { btnEl.disabled = false; btnEl.textContent = 'Install'; }
      }
    }
    async function uninstallRunnerUi(runnerId, btnEl) {
      try {
        const plan = await fetch('/api/v1/runners/uninstall', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({runner_id: runnerId, dry_run: true}),
        }).then(r => r.json());
        const paths = (plan.paths_to_remove || []).join('\\n') || '(no managed files found)';
        const ok = await askConfirm(
          `Uninstall Managed Runner "${runnerId}"?`,
          `This removes Model Manager's managed files:\\n${paths}\\n\\n(System binaries outside ~/.cache/roshi-model-manager-mcp/ are untouched.)`,
          'Uninstall',
          'danger'
        );
        if (!ok) return;
        if (btnEl) { btnEl.disabled = true; btnEl.textContent = 'Removing...'; }
        setRunnersLoader(true, `Uninstalling ${runnerId}...`, 'Removing managed runner cache');
        const res = await fetch('/api/v1/runners/uninstall', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({runner_id: runnerId, dry_run: false}),
        }).then(r => r.json());
        await refreshRunners(true);
        if (res.status === 'uninstalled') {
          showToast(`Uninstalled managed runner "${runnerId}".`, 'ok');
        } else {
          showToast(`Uninstall ${runnerId}: ${res.error || res.status}`, 'err', 6000);
        }
      } catch (e) {
        showToast('Runner uninstall error: ' + e, 'err', 6000);
      } finally {
        setRunnersLoader(false);
      }
    }
    function openAddRunnerModal() {
      document.getElementById('addRunnerModal')?.classList.add('open');
    }
    function closeAddRunnerModal() {
      document.getElementById('addRunnerModal')?.classList.remove('open');
    }
    async function submitAddRunner() {
      const payload = {
        runner_id: (document.getElementById('ar-id')?.value || '').trim(),
        display_name: (document.getElementById('ar-name')?.value || '').trim(),
        executable: (document.getElementById('ar-exe')?.value || '').trim(),
        modalities: (document.getElementById('ar-mods')?.value || 'llm').trim(),
        default_port: Number(document.getElementById('ar-port')?.value || 8090),
        command_template: (document.getElementById('ar-cmd')?.value || '').trim(),
      };
      if (!payload.runner_id || !payload.executable) {
        showToast('Runner ID and Executable path/command are required.', 'err');
        return;
      }
      try {
        const res = await fetch('/api/v1/runners/custom/add', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify(payload),
        }).then(r => r.json());
        if (res.status !== 'added') {
          showToast('Add runner failed: ' + (res.error || res.status), 'err', 6000);
          return;
        }
        closeAddRunnerModal();
        ['ar-id', 'ar-name', 'ar-exe', 'ar-cmd'].forEach(id => { const el = document.getElementById(id); if (el) el.value = ''; });
        await refreshRunners(true);
        showToast(`Added custom runner adapter "${res.runner_id}"!`, 'ok');
      } catch (e) {
        showToast('Add runner error: ' + e, 'err', 6000);
      }
    }
    async function removeCustomRunnerUi(runnerId, btnEl) {
      const ok = await askConfirm(
        `Remove Custom Runner "${runnerId}"?`,
        `This deletes ~/.roshi-model-manager-mcp/custom_runners/${runnerId}.json and removes it from the Runner Adapters list.`,
        'Remove Runner',
        'danger'
      );
      if (!ok) return;
      if (btnEl) { btnEl.disabled = true; btnEl.textContent = 'Removing...'; }
      try {
        const res = await fetch('/api/v1/runners/custom/remove', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({runner_id: runnerId}),
        }).then(r => r.json());
        await refreshRunners(true);
        if (res.status === 'removed') {
          showToast(`Removed custom runner "${runnerId}".`, 'ok');
        } else {
          showToast('Remove runner failed: ' + (res.error || res.status), 'err', 6000);
        }
      } catch (e) {
        showToast('Remove runner error: ' + e, 'err', 6000);
      }
    }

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
      return fetch(url, Object.assign({}, opts, { headers }));
    }
    function renderHosting(h) {
      if (!h) return;
      lastHostingInfo = h;
      const isLan = h.mode === 'intranet';
      const badge = document.getElementById('hostingModeBadge');
      if (badge) {
        badge.className = isLan ? 'pill accent' : 'pill ok';
        badge.textContent = isLan ? 'Intranet (LAN)' : 'Local Only';
      }
      const syncBadge = h.server_manager_synced ? '<span class="pill ok">Server Manager Synced</span>' : '';
      const toggleBtn = isLan
        ? `<button class="danger" onclick="toggleHostingMode('local_only')">Switch to Local Only</button>`
        : `<button class="primary" onclick="toggleHostingMode('intranet')">Enable Intranet Access</button>`;
      const box = document.getElementById('hostingBox');
      if (!box) return;
      if (!isLan) {
        revealedBearerToken = null;
        box.innerHTML = `<div class="hosting-grid"><div><div style="font-size:13px;">Bound strictly to loopback (<code>127.0.0.1</code>). Canonical URL: <a href="${esc(h.canonical_url)}" class="hosting-url-chip" style="padding:2px 8px;">${esc(h.canonical_url)}</a> ${syncBadge}</div></div><div>${toggleBtn}</div></div>`;
        return;
      }
      const urls = h.intranet_urls || [h.canonical_url];
      const urlChips = urls.map(u => `<a class="hosting-url-chip" href="${esc(u)}" target="_blank" rel="noopener">${esc(u)}</a>`).join('');
      const tokenDisplay = revealedBearerToken
        ? `<code style="color:var(--gold);user-select:all;">${esc(revealedBearerToken)}</code> <button class="filter-btn" onclick="hideHostingToken()">Hide</button>`
        : `<code class="muted">${esc(h.token_preview || 'rsh_...')}</code> <button class="filter-btn" onclick="revealHostingToken()">Reveal Token</button>`;
      box.innerHTML = `<div class="hosting-grid"><div><span class="pill accent">Bearer Auth Required</span> ${syncBadge}</div><div style="display:flex;gap:8px;flex-wrap:wrap;"><button class="filter-btn" onclick="copyConnectInfo()">Copy Connect Info</button>${toggleBtn}</div></div><div class="hosting-urls">${urlChips}</div><div class="hosting-token-bar"><span class="muted" style="font-size:12px;">LAN Bearer Token:</span>${tokenDisplay}<button class="filter-btn" onclick="rotateHostingToken()">Rotate Token</button></div>`;
    }
    async function toggleHostingMode(mode) {
      revealedBearerToken = null;
      const res = await apiFetch('/api/v1/hosting', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({mode, require_auth:true, rotate_token:false})}).then(r => r.json());
      if (res && res.mode) { renderHosting(res); showToast(`Hosting mode set to ${res.mode}.`, 'ok'); }
    }
    async function revealHostingToken() {
      const res = await apiFetch('/api/v1/hosting?reveal_token=1').then(r => r.json());
      if (res && res.bearer_token) { revealedBearerToken = res.bearer_token; renderHosting(res); }
      else showToast('Token reveal is only allowed from this host machine.', 'err');
    }
    function hideHostingToken() { revealedBearerToken = null; if (lastHostingInfo) renderHosting(lastHostingInfo); }
    async function rotateHostingToken() {
      revealedBearerToken = null;
      const res = await apiFetch('/api/v1/hosting', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({mode: lastHostingInfo ? lastHostingInfo.mode : 'intranet', require_auth:true, rotate_token:true})}).then(r => r.json());
      if (res && res.mode) { renderHosting(res); showToast('LAN Bearer token rotated.', 'ok'); }
    }
    async function copyConnectInfo() {
      const h = lastHostingInfo;
      if (!h) return;
      const lines = ["Roshi's Model Manager — Intranet (LAN) Access", 'URLs: ' + (h.intranet_urls || [h.canonical_url]).join(' , '), 'Auth: Authorization: Bearer ' + (revealedBearerToken || (h.token_preview || '<REVEAL_ON_HOST>'))].join('\\n');
      try { await navigator.clipboard.writeText(lines); showToast('Connect info copied to clipboard!', 'ok'); } catch (_) { showToast('Copy unavailable in this browser context.', 'err'); }
    }
    function renderAccounts(data) {
      const badge = document.getElementById('hfAuthBadge');
      const box = document.getElementById('accountsBox');
      if (!badge || !box || !data) return;
      if (data.hf_token_configured) {
        badge.className = 'pill ok';
        badge.textContent = `HF Auth Ready · ${data.hf_token_source || 'configured'} (${data.hf_token_preview || '***'})`;
      } else {
        badge.className = 'pill';
        badge.textContent = 'Public Hub Only (No HF Token)';
      }
      const list = data.accounts || [];
      const setupLink = '<div class="muted" style="font-size:12px;margin-top:8px;">Manage shared Hugging Face OAuth in <a href="https://roshi.env.local/setup/hf" target="_blank" rel="noopener" style="color:var(--accent);">Roshi Environment HF Setup</a>.</div>';
      if (!list.length) {
        box.innerHTML = `<div class="empty">${data.hf_token_configured ? 'Connected via shared Roshi Environment Hugging Face OAuth vault.' : 'No Hugging Face token configured yet.'}</div>` + setupLink;
        return;
      }
      box.innerHTML = `<table><thead><tr><th>Alias</th><th>Provider</th><th>User</th><th>Token</th><th>Action</th></tr></thead><tbody>` +
        list.map(a => `<tr><td><strong>${esc(a.alias)}</strong> ${a.is_default ? '<span class="pill ok">DEFAULT</span>' : ''}</td><td class="mono">${esc(a.provider)}</td><td class="mono muted">${esc(a.username || '-')}</td><td class="mono">${a.token_configured ? `<span class="pill ok">${esc(a.token_preview || '***')}</span>` : '<span class="pill warn">missing</span>'}</td><td>${a.is_default ? '<span class="muted">active</span>' : `<button class="filter-btn" onclick="setDefaultAccount('${esc(a.alias)}','${esc(a.provider)}')">Set Default</button>`}</td></tr>`).join('') + '</tbody></table>' + setupLink;
    }
    async function setDefaultAccount(alias, provider) {
      await apiFetch('/api/v1/accounts', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({action:'set_default', alias, provider})});
      refreshAll();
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
        renderRunners(rn.runners || []);
        if (ac) renderAccounts(ac);
        if (ho) renderHosting(ho);
        document.getElementById('liveDot').classList.remove('offline');
      } catch (e) {
        document.getElementById('liveDot').classList.add('offline');
      }
    }

    async function stopInstance(id) {
      await fetch('/api/v1/models/stop', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({instance_id: id})});
      refreshAll();
    }

    async function triggerScan() {
      document.getElementById('lastUpdate').textContent = 'Scanning caches...';
      await fetch('/api/v1/scan', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({})});
      refreshAll();
    }

    async function searchCompatible(includeOnline) {
      const q = document.getElementById('taskQuery').value.trim();
      if (!q) return;
      document.getElementById('taskResult').innerHTML = mokugyoHtml(
        'Searching ' + (includeOnline ? 'local catalog + Hugging Face Hub...' : 'local & curated catalog...'),
        'Evaluating fit against your GPUs, NPU, RAM & disk',
        true
      );
      const url = '/api/v1/models/search-compatible?need=' + encodeURIComponent(q) + '&include_online=' + (includeOnline ? 'true' : 'false') + '&limit=12';
      const res = await fetch(url).then(r => r.json());
      const items = res.results || [];
      const badgeCls = v => v === 'fits_gpu_now' ? 'ok' : (v === 'fits_secondary_gpu' ? 'accent' : 'warn');
      const originLabel = o => ({huggingface_hub: 'HF Hub', curated_verified: 'Curated', installed_local: 'Installed'}[o] || o);
      document.getElementById('taskResult').innerHTML =
        `<div style="margin-bottom:8px;">Modality: <span class="pill accent">${esc(res.resolved_modality)}</span> · Matches: <span class="pill ok">${items.length} compatible</span>${res.online_results_checked ? ` · <span class="pill">HF Hub checked: ${res.online_results_checked}</span>` : ''}${res.filtered_out_incompatible ? ` · <span class="muted">${res.filtered_out_incompatible} too large filtered out</span>` : ''}</div>` +
        (items.length === 0 ? '<div class="empty">No compatible models matched. Try broader keywords.</div>' :
          `<div class="table-wrap"><table><thead><tr><th>Model</th><th>Source</th><th>Fit Verdict</th><th style="text-align:right">Est. VRAM / Disk</th><th>Runner</th></tr></thead><tbody>` +
          items.map(m => {
            const hfRepo = (m.source_uri || '').startsWith('hf://') ? (m.source_uri || '').slice(5).split(':')[0] : '';
            const titleHtml = hfRepo
              ? `<a href="https://huggingface.co/${encodeURI(hfRepo)}" target="_blank" rel="noopener" style="color:var(--text);font-weight:700;text-decoration:none;border-bottom:1px dashed var(--gold-soft);">${esc(m.display_name)}</a>`
              : `<strong>${esc(m.display_name)}</strong>`;
            return `<tr>
              <td>${titleHtml}<br><span class="muted" style="font-size:12px;">${esc(m.fit_reason)}</span></td>
              <td><span class="pill ${m.source_origin === 'huggingface_hub' ? 'accent' : (m.source_origin === 'installed_local' ? 'ok' : '')}">${esc(originLabel(m.source_origin))}</span></td>
              <td><span class="pill ${badgeCls(m.fit_verdict)}">${esc(m.fit_verdict)}</span></td>
              <td class="num">${m.estimated_vram_mb} MiB<br><span class="muted">${m.disk_gb} GB</span></td>
              <td class="mono">${esc(m.recommended_runner)}<br><span class="pill ${m.runner_ready ? 'ok' : ''}">${m.runner_ready ? 'ready' : 'install'}</span></td>
            </tr>`;
          }).join('') + '</tbody></table></div>');
    }

    let _es = null;
    function connectSse() {
      if (_es || document.hidden) return;
      try {
        _es = new EventSource('/api/v1/events');
        _es.addEventListener('status', (ev) => {
          try { renderStatus(JSON.parse(ev.data)); } catch (_) {}
        });
        _es.onerror = () => document.getElementById('liveDot').classList.add('offline');
        _es.onopen = () => document.getElementById('liveDot').classList.remove('offline');
      } catch (_) {}
    }
    function disconnectSse() {
      if (_es) {
        try { _es.close(); } catch (_) {}
        _es = null;
      }
    }
    document.addEventListener('visibilitychange', () => {
      if (document.hidden) {
        disconnectSse();
      } else {
        fetch('/api/v1/status').then(r => r.json()).then(renderStatus).catch(() => {});
        connectSse();
      }
    });
    window.addEventListener('beforeunload', disconnectSse);

    refreshAll();
    connectSse();
  </script>
__ROSHI_APP_INSTALL_WIDGET__
</body>
</html>
"""

DASHBOARD_HTML = _DASHBOARD_BODY.replace(
    "__ROSHI_APP_INSTALL_WIDGET__",
    render_app_install_widget("Roshi's Model Manager", "https://roshi.models.local/"),
)
