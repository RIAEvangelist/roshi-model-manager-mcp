---
name: roshi-model-manager-mcp
description: 100% local universal AI model manager and collaborative orchestrator across LLMs, decision/eval models (Jev/Luna/Google Decisions style), VLMs, embeddings, rerankers, speech/ASR/diarization, TTS, image, video, music, and sound runners. Discovers & deduplicates existing caches, answers whether a local model exists for a task and starts it on demand, manages runner binaries & isolated venvs, quantizes local models, and coordinates live GPU VRAM via shared leases, queues, and a localhost status dashboard. Use when managing local models, checking GPU VRAM or running AI servers, resolving which local model handles a task, deduplicating weights, or installing local runners.
---

# Roshi's Model Manager MCP

Centralized 100% local control plane for every local AI model and runner on your system (`llama.cpp`, `ollama`, `onnxruntime` / `onnxruntime-genai`, `transformers`, `nemo-speech.cpp`, `whisper.cpp`, `stable-diffusion.cpp`, `comfyui`, `diffusers`, `vllm`, `lmstudio`, and custom JSON runners).

## 1. Preflight, System Discovery & Deduplication

- Call `model_manager_doctor()` to inspect GPUs, live VRAM/RAM, CUDA compute capability (e.g., `sm_120`), Supervisor Daemon health, installed runners, and indexed models.
- Call `scan_system_models()` to non-destructively index models across `~/.ollama`, `~/.cache/huggingface`, `ComfyUI`, `LM Studio`, `~/models`, `~/RoshiModels/`, and Roshi sibling MCP caches (`roshi-speech-mcp`, `roshi-transcription-mcp`) without breaking external apps.
- Call `deduplicate_models(action="hardlink", dry_run=True)` to preview exact SHA-256 duplicates and reclaimable disk space before linking or removing redundant copies.

## 2. Task-Based Lookup & Collaborative Startup

- Ask *"do we have a local model for `<task>`?"*:
  - `find_models_for_task(task="decision"|"eval"|"llm"|"vlm"|"embedding"|"rerank"|"asr"|"diarization"|"tts"|"image"|"video"|"music"|"sound")`
  - Returns currently running managed models, external services, ranked installed disk models, and hardware-matched curated recommendations (including local DeBERTa/Luna-style eval models and logprob-calibrated Gemma/Qwen decision models).
- Search local + curated + live Hugging Face Hub models verified against this machine's exact GPUs, RAM, disk, and runners:
  - `search_compatible_models(need="fast python coding"|"calibrated hallucination eval"|"ambient synth music", include_online=True, only_compatible=True)`
  - Returns exact fit verdicts (`fits_gpu_now`, `fits_gpu_with_vram_plan`, `fits_secondary_gpu`, `fits_hybrid_ram_offload`) and ready-to-run pull/start actions.
- Reuse or start automatically with `ensure_task_model(task=..., owner=..., purpose=...)`:
  - Reuses already-running instances (attaching a shared lease) so VRAM isn't wasted on duplicate servers.
  - Starts the best installed model if VRAM permits.
  - When VRAM is tight, returns a structured **`memory_plan`** with collaborative options: `evict` idle managed models, `offload` partial GPU/CPU layers, `quantize` locally (`llama-quantize` GGUF or ONNX INT8), `queue` for a VRAM lease, `switch_alternative`, or coordinate around unmanaged external GPU processes.

## 3. Runner Dependencies, Pulling & Local Quantization

- `manage_runners(action="list"|"install"|"uninstall", runner_id=..., dry_run=True, build_from_source=False)` installs official prebuilt GPU release binaries (or isolated per-runner `uv`/Python venvs) with opt-in CMake source-build fallback.
- `manage_models(action="pull", source_uri="hf://org/repo:file"|"ollama://name:tag"|"https://...", dry_run=True)` downloads into `~/RoshiModels/<modality>/`.
- `manage_models(action="quantize", model_id=..., target_quant="Q4_K_M"|"INT8", dry_run=True)` quantizes GGUF or ONNX weights locally.

## 4. Live Status, Shared Leases, Queue & Localhost Dashboard

- `get_running_status()` shows live GPU VRAM/RAM, managed running instances, unmanaged external GPU processes, active leases (`owner`, `purpose`, `priority`, `pinned`), and the VRAM wait queue.
- `manage_leases_and_queue(action="acquire_lease"|"release_lease"|"pin"|"unpin"|"enqueue"|"propose_memory_plan"|"approve_external_stop", ...)` coordinates multi-agent & multi-MCP GPU sharing.
- `manage_daemon(action="dashboard_url"|"install_autostart"|"snippets")` opens the live zero-Node dashboard (`https://roshi.models.local/`), configures optional OS login auto-start, or prints drop-in HTTP snippets for sibling Roshi MCPs.

## 5. Multi-Account Hugging Face Credentials (`auth.json`, CLI & `~/.env`)

- `list_accounts(provider=None)` and `manage_accounts(action="list"|"add"|"set_default"|"add_label"|"remove_label"|"remove", ...)` manage named Hugging Face (and custom endpoint) accounts with labels and default switching in `~/.roshi-model-manager-mcp/accounts.json` (`0600` on POSIX). Raw tokens are **never** returned — only masked previews (`hf_...abcd`) and `token_configured` flags.
- Token resolution order: explicit `account` / `ROSHI_ACCOUNT` / `AGY_ACCOUNT` (matches alias, username, or label) -> active `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` / `HUGGINGFACE_TOKEN` env (including Antigravity's **Accounts** tab via `auth.json`) -> default stored account -> `~/.env` fallback.
- For adding tokens safely without pasting secrets into chat, prefer Antigravity's **Accounts** tab (`auth.json`), `token_env` references, `~/.env`, or the CLI hidden prompt: `roshi-models accounts add <alias> [--label ...] [--default]`.

## 6. Local-Only & Intranet (LAN) Hosting

- Defaults strictly to `local_only` (`127.0.0.1`) at `https://roshi.models.local/`.
- Use `manage_hosting(action="status"|"enable_intranet"|"disable_intranet"|"rotate_token")` or CLI `roshi-models hosting status | enable-intranet | disable-intranet | rotate-token` (or the **Hosting & Intranet (LAN) Access** card at `https://roshi.models.local/`) to opt into private LAN access.
- Enabling `intranet` mode enforces mandatory Bearer auth (auto-generated `rsh_...` token in `~/.roshi-model-manager-mcp/hosting.json`, `0600` on POSIX), syncs exposure policy with `roshi-server-manager-mcp` (`https://roshi.servers.local/`) when running, and restarts the daemon cleanly if already running. Never expose raw tokens outside loopback reveal (`GET /api/v1/hosting?reveal_token=1`).

<!-- ROSHI-ECOSYSTEM-INTEGRATION -->
<!-- ROSHI-AGENT-BOARD-HERMES-V2 -->
## Roshi / TWiN Ecosystem & Hostname (`roshi.models.local`)

- Canonical local hostname: `https://roshi.models.local` (prefers `roshi-server-manager-mcp` at `https://roshi.servers.local` when installed; degrades cleanly standalone if declined).
- Inter-agent / inter-project / cross-machine communication: prefers `roshi-agent-board-mcp` (`https://roshi.board.local`, plus Git-backed sync boards).
- **Local AI Models (`roshi-model-manager-mcp`):** Prefers `https://roshi.models.local` for shared GPU VRAM leases and local model reuse when installed; runs standalone if declined.
- First-class support across **Hermes**, **OpenClaw**, **goose**, **Cline**, **Continue**, **VS Code / GitHub Copilot**, **Antigravity**, **Codex**, and **Claude Code**.
- Preferred sibling Roshi MCPs: `roshi-server-manager-mcp`, `roshi-speech-mcp`, `roshi-agent-board-mcp`.
