"""Hardware-aware model discovery & compatibility search (local catalog + curated + live Hugging Face Hub)."""

from __future__ import annotations

import re
from typing import Any

import httpx

from .catalog import (
    CURATED_CATALOG,
    estimate_vram_mb,
    infer_modality_and_tags,
    infer_quantization,
)
from .config import ManagerConfig, get_hf_token, normalize_task
from .db import ModelManagerDB
from .runners.registry import RunnerRegistry

PARAM_SIZE_RE = re.compile(r"(?:^|[-_/.\s])(\d+(?:\.\d+)?)\s*([bBmM])(?:$|[-_/.\s])")

HF_PIPELINE_BY_MODALITY: dict[str, str] = {
    "llm": "text-generation",
    "vlm": "image-text-to-text",
    "decision": "zero-shot-classification",
    "embedding": "feature-extraction",
    "reranker": "text-classification",
    "asr": "automatic-speech-recognition",
    "tts": "text-to-speech",
    "image": "text-to-image",
    "video": "text-to-video",
    "music": "text-to-audio",
    "sound": "text-to-audio",
}

SECONDARY_GPU_COMPATIBLE_RUNNERS = {"onnxruntime", "llama.cpp", "whisper.cpp", "stable-diffusion.cpp", "ollama"}

FIT_RANK = {
    "fits_gpu_now": 100,
    "fits_secondary_gpu": 82,
    "fits_gpu_with_vram_plan": 75,
    "fits_hybrid_ram_offload": 58,
    "disk_insufficient": 15,
    "too_large_for_hardware": 5,
}


def estimate_size_from_name_or_params(name: str, fmt: str, quant: str | None, param_count: int | None = None) -> tuple[int, float]:
    """Estimate (vram_mb, disk_gb) from parameter count or model name (e.g. '7B', '440M', '32B')."""
    params_b: float | None = None
    if param_count and param_count > 1_000_000:
        params_b = param_count / 1e9
    else:
        m = PARAM_SIZE_RE.search(name or "")
        if m:
            val = float(m.group(1))
            unit = m.group(2).lower()
            params_b = val if unit == "b" else (val / 1000.0)

    if params_b is None:
        # Sensible conservative defaults by format
        if fmt == "onnx":
            return (1200, 0.8)
        if fmt == "gguf":
            return (5400, 4.5)
        return (6500, 5.5)

    q = (quant or "").upper()
    if q.startswith("Q2") or q.startswith("IQ2"):
        bytes_per_param = 0.35
    elif q.startswith("Q3") or q.startswith("IQ3"):
        bytes_per_param = 0.45
    elif q.startswith("Q4") or q.startswith("IQ4") or q == "INT4" or q == "AWQ" or q == "GPTQ":
        bytes_per_param = 0.58
    elif q.startswith("Q5"):
        bytes_per_param = 0.72
    elif q.startswith("Q6"):
        bytes_per_param = 0.85
    elif q.startswith("Q8") or q == "INT8" or q == "FP8":
        bytes_per_param = 1.05
    elif fmt == "gguf":
        # Most users pull Q4_K_M from a GGUF repo
        bytes_per_param = 0.58
    else:
        bytes_per_param = 2.0  # FP16/BF16 safetensors

    disk_gb = round(max(0.15, params_b * bytes_per_param), 2)
    vram_mb = int(max(350, disk_gb * 1024 * 1.22 + 640))
    return (vram_mb, disk_gb)


def evaluate_hardware_fit(
    cfg: ManagerConfig,
    telemetry: dict[str, Any],
    installed_runners: set[str],
    estimated_vram_mb: int,
    disk_gb: float,
    modality: str,
    fmt: str,
    compatible_runners: list[str],
    already_installed: bool = False,
) -> dict[str, Any]:
    """Score whether a model works on this exact machine's GPUs, RAM, disk, and runner setup."""
    gpus = telemetry.get("gpus") or []
    discrete = [g for g in gpus if g.get("gpu_type", "discrete") == "discrete"]
    integrated = [g for g in gpus if g.get("gpu_type") == "integrated"]

    primary = discrete[0] if discrete else (gpus[0] if gpus else None)
    secondary = integrated[0] if (discrete and integrated) else None

    headroom = cfg.vram_headroom_mb
    disk_free_gb = float(telemetry.get("disk_free_gb") or 0.0)
    ram_free_mb = int(telemetry.get("ram_free_mb") or 0)
    ram_total_mb = int(telemetry.get("ram_total_mb") or 0)

    disk_ok = already_installed or (disk_free_gb >= disk_gb + 2.0)

    matching_installed_runners = [r for r in compatible_runners if r in installed_runners]
    runner_ready = len(matching_installed_runners) > 0
    recommended_runner = matching_installed_runners[0] if matching_installed_runners else (compatible_runners[0] if compatible_runners else "llama.cpp")

    can_use_secondary = (
        secondary is not None
        and any(r in SECONDARY_GPU_COMPATIBLE_RUNNERS for r in compatible_runners)
        and int(secondary.get("vram_free_mb") or 0) >= estimated_vram_mb
    )
    can_offload_ram = (
        (fmt in ("gguf", "onnx", "ggml") or modality in ("decision", "embedding", "reranker", "tts", "asr"))
        and ram_free_mb >= estimated_vram_mb + 1024
    )

    verdict = "too_large_for_hardware"
    target_device = "none"
    reason = ""

    if not disk_ok:
        verdict = "disk_insufficient"
        target_device = "disk"
        reason = f"Needs ~{disk_gb} GB disk (+2 GB buffer) but vault has {disk_free_gb} GB free."
    elif primary and int(primary.get("vram_free_mb") or 0) - headroom >= estimated_vram_mb:
        verdict = "fits_gpu_now"
        target_device = primary["name"]
        reason = (
            f"Fits {primary['name']} right now (~{estimated_vram_mb} MiB needed vs. "
            f"{primary['vram_free_mb']} MiB free)."
        )
    elif primary and int(primary.get("vram_total_mb") or 0) - headroom >= estimated_vram_mb:
        verdict = "fits_gpu_with_vram_plan"
        target_device = primary["name"]
        reason = (
            f"Fits {primary['name']} total VRAM ({primary['vram_total_mb']} MiB), "
            f"needs collaborative VRAM plan while busy ({primary['vram_free_mb']} MiB free)."
        )
    elif can_use_secondary and secondary is not None:
        verdict = "fits_secondary_gpu"
        target_device = secondary["name"]
        reason = (
            f"Fits secondary GPU {secondary['name']} (~{estimated_vram_mb} MiB vs. "
            f"{secondary['vram_free_mb']} MiB shared pool) via Vulkan/DirectML/OpenVINO."
        )
    elif can_offload_ram:
        verdict = "fits_hybrid_ram_offload"
        target_device = f"Hybrid GPU + RAM ({ram_free_mb} MiB free)"
        reason = (
            f"Exceeds single GPU VRAM ({primary['vram_total_mb'] if primary else 0} MiB), "
            f"but runs via partial GPU + system RAM offload ({ram_total_mb // 1024} GB RAM)."
        )
    else:
        max_vram = primary["vram_total_mb"] if primary else 0
        reason = f"Estimated ~{estimated_vram_mb} MiB exceeds available GPU VRAM ({max_vram} MiB) and safe RAM budget."

    compatible = verdict not in ("too_large_for_hardware", "disk_insufficient")
    runner_note = (
        f"runner '{recommended_runner}' ready"
        if runner_ready
        else f"install runner '{recommended_runner}' via manage_runners"
    )

    return {
        "compatible": compatible,
        "fit_verdict": verdict,
        "fit_score": FIT_RANK.get(verdict, 0) + (15 if runner_ready else 0) + (20 if already_installed else 0),
        "target_device": target_device,
        "disk_ok": disk_ok,
        "runner_ready": runner_ready,
        "installed_compatible_runners": matching_installed_runners,
        "recommended_runner": recommended_runner,
        "fit_reason": f"{reason} ({runner_note}).",
    }


def _query_huggingface_hub(need: str, modality: str, limit: int = 16) -> tuple[list[dict[str, Any]], str | None]:
    """Query Hugging Face Hub API for matching open local models (with automatic query relaxation)."""
    headers: dict[str, str] = {"Accept": "application/json"}
    if tok := get_hf_token():
        headers["Authorization"] = f"Bearer {tok}"

    raw_terms = [t for t in re.split(r"[^a-zA-Z0-9._+-]+", need.strip()) if len(t) >= 2]
    stop = {
        "for", "with", "that", "model", "models", "local", "need", "good", "best", "want", "find",
        "works", "work", "run", "fast", "small", "tiny", "light", "quick", "large", "high",
        "quality", "calibrated", "open", "free", "offline", "gpu", "cpu", "flagship", "accurate",
    }
    synonyms = {"coding": "coder", "code": "coder", "transcription": "whisper", "tts": "tts", "evals": "eval"}
    keywords = [synonyms.get(t.lower(), t) for t in raw_terms if t.lower() not in stop]

    # Try most specific query first, then relax to core keywords if HF returns too few literal matches
    queries: list[str] = []
    if keywords:
        queries.append(" ".join(keywords[:3]))
        if len(keywords) > 1:
            queries.append(keywords[-1])
            queries.append(keywords[0])
    queries.append("gguf" if modality == "llm" else modality)
    queries = list(dict.fromkeys(q for q in queries if q))

    last_err: str | None = None
    for q in queries:
        params: dict[str, Any] = {
            "search": q,
            "sort": "downloads",
            "direction": "-1",
            "limit": limit,
            "full": "true",
        }
        if modality in HF_PIPELINE_BY_MODALITY and modality not in ("decision", "reranker"):
            params["pipeline_tag"] = HF_PIPELINE_BY_MODALITY[modality]
        try:
            r = httpx.get("https://huggingface.co/api/models", params=params, headers=headers, timeout=8.0)
            r.raise_for_status()
            items = r.json()
            if isinstance(items, list) and len(items) >= 3:
                return (items, None)
            if isinstance(items, list) and items and q == queries[-1]:
                return (items, None)
        except Exception as exc:
            last_err = str(exc)[:180]
            break
    return ([], last_err)


def _parse_hf_candidate(item: dict[str, Any], target_modality: str) -> dict[str, Any] | None:
    repo_id = str(item.get("id") or item.get("modelId") or "").strip()
    if not repo_id:
        return None
    tags = [str(t).lower() for t in (item.get("tags") or [])]
    siblings = item.get("siblings") or []
    gguf_files = [str(s.get("rfilename", "")) for s in siblings if str(s.get("rfilename", "")).lower().endswith(".gguf")]
    onnx_files = [str(s.get("rfilename", "")) for s in siblings if str(s.get("rfilename", "")).lower().endswith(".onnx")]
    has_diffusers = "diffusers" in tags or any(str(s.get("rfilename", "")) == "model_index.json" for s in siblings)

    if gguf_files or "gguf" in tags or "gguf" in repo_id.lower():
        fmt = "gguf"
        suggested_file = next((f for f in gguf_files if "q4_k_m" in f.lower()), None) or (gguf_files[0] if gguf_files else None)
    elif onnx_files or "onnx" in tags or "onnx" in repo_id.lower():
        fmt = "onnx"
        suggested_file = next((f for f in onnx_files if "int8" in f.lower() or "quant" in f.lower()), None) or (onnx_files[0] if onnx_files else None)
    elif has_diffusers:
        fmt = "diffusers"
        suggested_file = None
    else:
        fmt = "safetensors"
        suggested_file = None

    inferred_mod, mod_tags, runners = infer_modality_and_tags(repo_id, fmt, " ".join(tags[:12]))
    # Keep user's requested modality if HF pipeline/tags are compatible
    modality = inferred_mod
    if target_modality == "decision" and any(k in f"{repo_id.lower()} {' '.join(tags)}" for k in ("deberta", "nli", "judge", "eval", "hallucination", "guard", "classify", "qwen", "gemma", "llama", "rerank", "zero-shot")):
        modality = "decision"
    elif target_modality in ("music", "sound") and "text-to-audio" in tags:
        modality = target_modality

    sf_info = item.get("safetensors") or {}
    param_total = sf_info.get("total") if isinstance(sf_info, dict) else None
    quant = infer_quantization(suggested_file or repo_id)
    est_vram_mb, disk_gb = estimate_size_from_name_or_params(suggested_file or repo_id, fmt, quant, param_total)

    # Check if HF sibling sizes are present for exact GGUF file size
    if suggested_file:
        for s in siblings:
            if s.get("rfilename") == suggested_file and isinstance(s.get("size"), int) and s["size"] > 0:
                sz = s["size"]
                disk_gb = round(sz / (1024**3), 2)
                est_vram_mb = estimate_vram_mb(sz, modality, fmt)
                break

    downloads = int(item.get("downloads") or 0)
    likes = int(item.get("likes") or 0)
    source_uri = f"hf://{repo_id}:{suggested_file}" if suggested_file else f"hf://{repo_id}"

    return {
        "candidate_id": f"hf:{repo_id}",
        "display_name": repo_id,
        "source_origin": "huggingface_hub",
        "source_uri": source_uri,
        "suggested_filename": suggested_file,
        "modality": modality,
        "task_tags": list(dict.fromkeys([modality, *mod_tags, *[t for t in tags if len(t) <= 20][:6]])),
        "format": fmt,
        "compatible_runners": runners,
        "quantization": quant or ("Q4_K_M" if fmt == "gguf" else None),
        "estimated_vram_mb": est_vram_mb,
        "disk_gb": disk_gb,
        "downloads": downloads,
        "likes": likes,
        "gated": bool(item.get("gated")),
        "notes": f"HF Hub ({downloads:,} downloads · {likes:,} likes)" + (" · gated (requires HF_TOKEN)" if item.get("gated") else ""),
    }


def search_compatible_models(
    cfg: ManagerConfig,
    db: ModelManagerDB,
    registry: RunnerRegistry,
    telemetry: dict[str, Any],
    need: str,
    modality: str | None = None,
    include_online: bool = True,
    only_compatible: bool = True,
    prefer_installed_runners: bool = False,
    max_vram_mb: int | None = None,
    limit: int = 15,
) -> dict[str, Any]:
    """Search local, curated, and live Hugging Face Hub models tailored to a specific need & this machine's hardware."""
    resolved_mod, keywords = normalize_task(modality or need)
    need_tokens = [t.lower() for t in re.split(r"[^a-zA-Z0-9._+-]+", need or "") if len(t) >= 2]
    all_keywords = list(dict.fromkeys([*keywords, *need_tokens]))
    want_fast = any(w in need_tokens for w in ("fast", "small", "tiny", "light", "quick", "cpu", "low-vram"))
    want_quality = any(w in need_tokens for w in ("best", "high", "flagship", "quality", "accurate", "large", "pro"))

    runners_info = registry.detect_all(persist=False)
    installed_runners = {r["runner_id"] for r in runners_info if r.get("installed")}

    candidates: list[dict[str, Any]] = []
    seen_keys: set[str] = set()

    # 1. Local already-installed models
    for m in db.list_models(limit=500):
        hay = f"{m['display_name']} {m['modality']} {' '.join(m.get('task_tags') or [])} {m.get('notes', '')}".lower()
        rel = (80 if m["modality"] == resolved_mod else 0) + sum(22 for kw in all_keywords if kw in hay)
        if rel <= 0:
            continue
        est_vram = int(m.get("estimated_vram_mb") or 1024)
        if max_vram_mb is not None and est_vram > max_vram_mb:
            continue
        fit = evaluate_hardware_fit(
            cfg,
            telemetry,
            installed_runners,
            est_vram,
            float(m.get("size_gb") or 0.5),
            m["modality"],
            m["format"],
            m.get("compatible_runners") or [],
            already_installed=True,
        )
        key = m["display_name"].lower()
        seen_keys.add(key)
        candidates.append(
            {
                "candidate_id": m["model_id"],
                "display_name": m["display_name"],
                "source_origin": "installed_local",
                "source_uri": m["file_path"],
                "modality": m["modality"],
                "task_tags": m.get("task_tags", []),
                "format": m["format"],
                "compatible_runners": m.get("compatible_runners", []),
                "quantization": m.get("quantization"),
                "estimated_vram_mb": est_vram,
                "disk_gb": m.get("size_gb", 0.0),
                "notes": m.get("notes") or f"Already installed ({m['source']})",
                "relevance_score": rel,
                **fit,
                "next_action": f"start_model(model_id='{m['model_id']}', runner_id='{fit['recommended_runner']}')",
            }
        )

    # 2. Curated verified local catalog
    for c in CURATED_CATALOG:
        hay = f"{c['display_name']} {c['modality']} {' '.join(c['task_tags'])} {c['notes']}".lower()
        rel = (85 if c["modality"] == resolved_mod else 0) + sum(25 for kw in all_keywords if kw in hay)
        if rel <= 0:
            continue
        est_vram = int(c["estimated_vram_mb"])
        if max_vram_mb is not None and est_vram > max_vram_mb:
            continue
        fit = evaluate_hardware_fit(
            cfg,
            telemetry,
            installed_runners,
            est_vram,
            float(c["disk_gb"]),
            c["modality"],
            c["format"],
            c["compatible_runners"],
            already_installed=False,
        )
        key = c["source_uri"].lower()
        if key in seen_keys or c["display_name"].lower() in seen_keys:
            continue
        seen_keys.add(key)
        candidates.append(
            {
                "candidate_id": c["curated_id"],
                "display_name": c["display_name"],
                "source_origin": "curated_verified",
                "source_uri": c["source_uri"],
                "modality": c["modality"],
                "task_tags": c["task_tags"],
                "format": c["format"],
                "compatible_runners": c["compatible_runners"],
                "quantization": infer_quantization(c["display_name"]),
                "estimated_vram_mb": est_vram,
                "disk_gb": c["disk_gb"],
                "notes": c["notes"],
                "relevance_score": rel + (15 if want_fast and est_vram <= 4096 else 0) + (15 if want_quality and c.get("quality_tier") == "flagship" else 0),
                **fit,
                "next_action": f"manage_models(action='pull', source_uri='{c['source_uri']}', dry_run=True)",
            }
        )

    # 3. Live Hugging Face Hub search
    online_error: str | None = None
    online_count = 0
    if include_online:
        raw_items, online_error = _query_huggingface_hub(need, resolved_mod, limit=max(12, limit))
        for item in raw_items:
            parsed = _parse_hf_candidate(item, resolved_mod)
            if not parsed:
                continue
            key = parsed["display_name"].lower()
            if key in seen_keys or parsed["source_uri"].lower() in seen_keys:
                continue
            est_vram = int(parsed["estimated_vram_mb"])
            if max_vram_mb is not None and est_vram > max_vram_mb:
                continue
            fit = evaluate_hardware_fit(
                cfg,
                telemetry,
                installed_runners,
                est_vram,
                float(parsed["disk_gb"]),
                parsed["modality"],
                parsed["format"],
                parsed["compatible_runners"],
                already_installed=False,
            )
            hay = f"{parsed['display_name']} {parsed['modality']} {' '.join(parsed['task_tags'])}".lower()
            rel = (65 if parsed["modality"] == resolved_mod else 20) + sum(20 for kw in all_keywords if kw in hay)
            if parsed["downloads"] > 50_000:
                rel += 15
            elif parsed["downloads"] > 5_000:
                rel += 8
            if want_fast and est_vram <= 4096:
                rel += 15
            if want_quality and est_vram >= 6000 and fit["compatible"]:
                rel += 12
            seen_keys.add(key)
            online_count += 1
            candidates.append(
                {
                    **parsed,
                    "relevance_score": rel,
                    **fit,
                    "next_action": f"manage_models(action='pull', source_uri='{parsed['source_uri']}', dry_run=True)",
                }
            )

    total_before_filter = len(candidates)
    if only_compatible:
        candidates = [c for c in candidates if c["compatible"]]
    if prefer_installed_runners:
        for c in candidates:
            if c["runner_ready"]:
                c["fit_score"] += 40

    candidates.sort(
        key=lambda c: (
            -(c["relevance_score"] + c["fit_score"]),
            c["estimated_vram_mb"] if want_fast else -c["estimated_vram_mb"],
        )
    )

    gpus = telemetry.get("gpus") or []
    return {
        "status": "ok",
        "need": need,
        "resolved_modality": resolved_mod,
        "keywords": all_keywords,
        "hardware_profile": {
            "gpus": [
                {
                    "index": g["index"],
                    "name": g["name"],
                    "gpu_type": g.get("gpu_type", "discrete"),
                    "vram_total_mb": g["vram_total_mb"],
                    "vram_free_mb": g["vram_free_mb"],
                    "backends": g.get("supported_backends", []),
                }
                for g in gpus
            ],
            "ram_total_gb": round((telemetry.get("ram_total_mb") or 0) / 1024, 1),
            "ram_free_gb": round((telemetry.get("ram_free_mb") or 0) / 1024, 1),
            "disk_free_gb": telemetry.get("disk_free_gb", 0),
            "installed_runners": sorted(installed_runners),
        },
        "online_search_enabled": include_online,
        "online_results_checked": online_count,
        "online_error": online_error,
        "filtered_out_incompatible": max(0, total_before_filter - len(candidates)) if only_compatible else 0,
        "results_count": min(len(candidates), limit),
        "results": candidates[:limit],
    }
