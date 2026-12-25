<!-- mcp-name: io.github.RIAEvangelist/roshi-model-manager-mcp -->

<p align="center">
  <a href="https://riaevangelist.github.io/roshi-model-manager-mcp/"><img src="assets/roshi-model-manager-mcp-header.png" alt="Roshi's Model Manager MCP — Roshi meditating in a dark walnut GPU workstation sanctuary with glowing gold-and-cyan Zen ensō halo and multi-model orchestration medallion" width="100%"></a>
</p>

<h1 align="center">Roshi's Model Manager MCP</h1>

<p align="center">
  <strong>100% Local Universal AI Model Manager, Task Capability Resolver &amp; Collaborative Smart VRAM Orchestrator</strong><br>
  Hermes · Antigravity · Claude Code · OpenAI Codex · VS Code / Copilot · Open MCP 2.x Server · Standalone CLI · Always-On Supervisor Daemon
</p>

<p align="center">
  <a href="https://riaevangelist.github.io/roshi-model-manager-mcp/"><strong>Documentation Site</strong></a> ·
  <a href="https://roshi.thewizardnexus.com/"><strong>Roshi Storefront</strong></a> ·
  <a href="https://thewizardnexus.com/"><strong>The Wizard Nexus</strong></a> ·
  <a href="https://github.com/RIAEvangelist/roshi-model-manager-mcp"><strong>GitHub Repository</strong></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/version-0.3.1-d4a853?style=flat-square" alt="Version 0.3.1">
  <img src="https://img.shields.io/badge/python-%3E%3D3.10-38bdf8?style=flat-square&logo=python&logoColor=white" alt="Python >=3.10">
  <img src="https://img.shields.io/badge/MCP-2.x%20stdio%20%2B%20HTTP-0ea5e9?style=flat-square" alt="MCP 2.x stdio + HTTP">
  <img src="https://img.shields.io/badge/hosts-Hermes%20%7C%20Antigravity%20%7C%20Claude%20%7C%20Codex%20%7C%20VS%20Code-1e293b?style=flat-square" alt="Hermes | Antigravity | Claude | Codex | VS Code">
  <img src="https://img.shields.io/badge/platforms-Windows%20%7C%20macOS%20%7C%20Linux-334155?style=flat-square" alt="Windows | macOS | Linux">
  <img src="https://img.shields.io/badge/license-MIT-22c55e?style=flat-square" alt="MIT License">
</p>

<p align="center">
  <strong>Directories &amp; Registries:</strong>
  <a href="https://pypi.org/project/roshi-model-manager-mcp/">PyPI</a> &nbsp;&middot;&nbsp;
  <a href="https://registry.modelcontextprotocol.io/v0.1/servers?search=io.github.RIAEvangelist/roshi-model-manager-mcp">Official MCP Registry</a> &nbsp;&middot;&nbsp;
  <a href="https://github.com/RIAEvangelist/roshi-model-manager-mcp/releases"><strong>GitHub Releases</strong></a> ·
  <a href="https://glama.ai/mcp/servers/@RIAEvangelist/roshi-model-manager-mcp"><strong>Glama Directory</strong></a>
</p>

<p align="center">
  <a href="https://glama.ai/mcp/servers/@RIAEvangelist/roshi-model-manager-mcp">
    <img width="380" height="200" src="https://glama.ai/mcp/servers/@RIAEvangelist/roshi-model-manager-mcp/badge" alt="Roshi's Model Manager MCP on Glama" />
  </a>
</p>

> **100% Local-First Software:** Installed and run locally on **your own machine, device, or private server** — never a cloud SaaS. All data, vaults, and credentials remain on hardware you control (defaults to `local_only`; optional Bearer-authenticated Intranet/LAN hosting is opt-in).

---

## Why Roshi's Model Manager MCP?

One centralized, **100% local control plane** for every model and runner on your system — **LLMs, VLMs, Decision &amp; Eval models** (Jev / Galileo Luna / Google Decisions style), **embeddings, rerankers, speech/ASR/diarization, TTS, image generation, video generation, music, and sound** — with zero cloud lock-in and zero duplicate downloads.

- **Task-Based Capability Resolution (`find_models_for_task` / `ensure_task_model`)**: Ask *"do we have a local model for `decision` / `image` / `video` / `music` / `tts` / `asr` / `llm`?"* — returns already-running endpoints first (no duplicate launches), ranks installed disk models by fit/quality and starts them on demand, or recommends curated hardware-matched models to install.
- **Zero-Duplication System Discovery (`scan_system_models` / `deduplicate_models`)**: Non-destructively indexes existing caches in place (`~/.ollama`, `~/.cache/huggingface`, `ComfyUI`, `LM Studio`, `~/models`, `roshi-speech-mcp`, `roshi-transcription-mcp`), stores new downloads in `~/RoshiModels/`, and offers `dry_run`-first SHA-256 deduplication (hardlinks/symlinks + ComfyUI path wiring).
- **Pluggable Local Runner Adapters**: `llama.cpp`, `ollama`, `onnxruntime` (+ `onnxruntime-genai`), `transformers`, `nemo-speech.cpp`, `whisper.cpp`, `stable-diffusion.cpp`, `comfyui`, `diffusers`, `vllm`, `lmstudio`, and declarative JSON `custom` runners.

---

## Collaborative Smart VRAM Orchestration

<p align="center">
  <img src="assets/roshi-vram-orchestration.png" alt="Roshi enjoying tea in his wood-slat studio as translucent gold-and-cyan holographic cards display balanced GPU VRAM, shared leases, and local AI modalities" width="100%">
</p>

- **Collaborative `memory_plan`**: When GPU VRAM is tight, instead of crashing with OOM or blindly killing another agent's model, Model Manager returns actionable options (`evict`, `offload`, `quantize` via `llama-quantize`/ONNX INT8, `queue`, `switch_alternative`, or `external_coordination`) so the AI, system, and user decide together.
- **Always-On Supervisor Daemon (`https://roshi.models.local`)**: Tracks both managed servers and unmanaged external GPU processes in real time, manages multi-agent **leases** (`owner`, `purpose`, `priority`, `pinned`, `idle_ttl`) and **VRAM queues**, streams live SSE updates, and serves a built-in zero-Node status dashboard.
- **Lightweight Core + Isolated Runtimes**: Core MCP/daemon needs only `mcp`, `psutil`, and `httpx`. Native C/C++ runners install official prebuilt GPU binaries (with opt-in CMake source-build fallback), while Python/ONNX/PyTorch runners live in isolated `uv`/venv environments under `~/.cache/roshi-model-manager-mcp/venvs/`.

---

## Quick Start (Windows)

```powershell
git clone https://github.com/RIAEvangelist/roshi-model-manager-mcp.git
cd roshi-model-manager-mcp
.\setup.ps1 -InstallPlugin -ScanSystem -StartDaemon
```

Open the live local dashboard at `https://roshi.models.local/` or run CLI commands:

```powershell
.\model-manager-tool.ps1 doctor
.\model-manager-tool.ps1 scan
.\model-manager-tool.ps1 find-task decision
.\model-manager-tool.ps1 status
```

## Quick Start (macOS / Linux)

```bash
git clone https://github.com/RIAEvangelist/roshi-model-manager-mcp.git
cd roshi-model-manager-mcp
./setup.sh --install-plugin --scan --start-daemon
```

---

## Storage Layout (Outside Source Repos)

- **Canonical Model Vault:** `~/RoshiModels/`
- **Private State, SQLite DB, Accounts &amp; Logs:** `~/.roshi-model-manager-mcp/` (`accounts.json` written atomically with `0600` on POSIX)
- **Runner Binaries &amp; Isolated Venvs:** `~/.cache/roshi-model-manager-mcp/`

---

## Hugging Face Multi-Account Credentials (Optional)

Need gated weights (Llama, Gemma, Flux, Qwen) or higher Hub rate limits? Configure Hugging Face tokens safely via any of these paths (resolved in order: explicit `account` / `ROSHI_ACCOUNT` / `AGY_ACCOUNT` -> active `HF_TOKEN` env -> default stored account -> `~/.env` fallback):

- **Antigravity `Accounts` Tab (`auth.json`):** Connect Hugging Face directly in the Plugins Manager **Accounts** tab (delivered as `HF_TOKEN` with multi-account `AGY_ACCOUNT` support).
- **CLI (`roshi-models accounts`, hidden prompt):**
  ```bash
  roshi-models accounts add personal --label gated --default
  roshi-models accounts add work --token-env HF_WORK_TOKEN --label work
  roshi-models accounts list
  roshi-models accounts default work
  roshi-models accounts label work enterprise
  ```
- **MCP Tools:** `list_accounts()` and `manage_accounts(action="list"|"add"|"set_default"|"add_label"|"remove_label"|"remove", ...)` — strictly secret-safe (only masked previews like `hf_...abcd` and `token_configured` flags are ever returned; prefer `token_env`, CLI `accounts add`, Antigravity's Accounts tab, or `~/.env` rather than pasting raw tokens into chat).
- **Dashboard:** View live Hugging Face auth status and switch default accounts at `https://roshi.models.local/`.

---

## Local-Only &amp; Intranet (LAN) Hosting

- **Local-Only by Default:** Binds strictly to loopback (`127.0.0.1`) and serves the live dashboard at `https://roshi.models.local/`.
- **Opt-In Intranet (LAN) Access:** Switch to `intranet` mode to reach the dashboard and API from phones, tablets, or other machines on your private network with **mandatory Bearer authentication** (auto-generated `rsh_...` token saved atomically to `~/.roshi-model-manager-mcp/hosting.json` with `0600` on POSIX; raw tokens are never printed in routine status responses and can only be revealed from loopback).
- **One-Click Controls &amp; Server Manager Sync:**
  - **Dashboard:** Toggle `LOCAL ONLY` / `INTRANET (LAN)`, reveal/rotate the Bearer token locally, and copy LAN connect info at `https://roshi.models.local/`.
  - **MCP Tool:** `manage_hosting(action="status"|"enable_intranet"|"disable_intranet"|"rotate_token")` (automatically restarts a running daemon and syncs exposure policy with `roshi-server-manager-mcp` at `https://roshi.servers.local/`).
  - **CLI:** `roshi-models hosting status | enable-intranet | disable-intranet | rotate-token`
  - **HTTP API:** `GET /api/v1/hosting` and `POST /api/v1/hosting`

<!-- ROSHI-ECOSYSTEM-INTEGRATION -->
<!-- ROSHI-AGENT-BOARD-HERMES-V2 -->
## Roshi & TWiN Local MCP Ecosystem (`roshi.models.local`)

- **First-Class Open-Source & Local AI Support:** Works out of the box with **Hermes**, **OpenClaw**, **goose**, **Cline**, **Continue**, **VS Code / GitHub Copilot**, **Ollama / local open-source stacks**, **Antigravity**, **Codex**, and **Claude Code** via standard `stdio` MCP (`bootstrap_mcp.py`) with zero vendor lock-in.
- **Canonical Local Hostname:** `https://roshi.models.local` (zero-config browser alias: `roshi.models.localhost`)
- **Server Manager Preference (`roshi-server-manager-mcp`):** Automatically detects and registers with `https://roshi.servers.local` whenever installed, and proceeds gracefully standalone if you opt not to install it.
- **Agent Board Preference (`roshi-agent-board-mcp`):** Prefers `https://roshi.board.local` (plus optional Git-backed sync boards) for all inter-task, inter-project, inter-agent, inter-system, and cross-machine/team communication, notifications, handoffs, and resource locks.
- **Local AI Models (`roshi-model-manager-mcp`):** Prefers `https://roshi.models.local` for shared GPU VRAM leases and local model reuse when installed; runs standalone if declined.
- **Preferred Sibling Roshi MCPs:** `roshi-server-manager-mcp`, `roshi-speech-mcp`, `roshi-agent-board-mcp`

### Multi-Host Install (Hermes · VS Code / GitHub Copilot · OpenClaw · goose · Antigravity · Codex · Claude Code)

- **Nous Research Hermes Agent** (`config.yaml`):
  ```yaml
  mcp_servers:
    roshi-model-manager-mcp:
      command: python
      args: ["bootstrap_mcp.py"]
  ```
- **VS Code / GitHub Copilot** (`.vscode/mcp.json` included in this repo):
  ```json
  {
    "servers": {
      "roshi-model-manager-mcp": {
        "type": "stdio",
        "command": "python",
        "args": ["bootstrap_mcp.py"]
      }
    }
  }
  ```
- **Official MCP Registry / GitHub MCP Registry / PyPI:** `io.github.RIAEvangelist/roshi-model-manager-mcp` (`pip install roshi-model-manager-mcp`)

## TWiN Ecosystem & License

- **The Wizard Nexus (TWiN):** [thewizardnexus.com](https://thewizardnexus.com/) · [Engineering Tools](https://thewizardnexus.com/technology.html) · [Roshi Storefront](https://roshi.thewizardnexus.com/) · [Redress](https://redress.thewizardnexus.com/) · [Sentinel](https://sentinel.thewizardnexus.com/)
- **Accessibility & i18n:** Status Studio (`https://roshi.models.local/`) and [Documentation Site](https://riaevangelist.github.io/roshi-model-manager-mcp/) ship with WAI-ARIA 1.2 landmarks, 375px mobile navigation, and 10-locale auto-detection (`en`, `es`, `zh-Hans`, `hi`, `ar` RTL, `pt`, `fr`, `ja`, `ko`, `de`).
- **License:** MIT — see [`LICENSE`](LICENSE) (c) 2026 RIAEvangelist (Roshi).
