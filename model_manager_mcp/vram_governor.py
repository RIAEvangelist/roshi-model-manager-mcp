"""Collaborative Smart VRAM Governor: memory planning, eviction candidates, offload, quantize & queue strategies."""

from __future__ import annotations

import time
from typing import Any

from .config import ManagerConfig
from .db import ModelManagerDB


def build_memory_plan(
    cfg: ManagerConfig,
    db: ModelManagerDB,
    telemetry: dict[str, Any],
    model: dict[str, Any],
    requested_vram_mb: int | None = None,
) -> dict[str, Any]:
    """Evaluate VRAM/RAM fit and build collaborative resolution options when memory is tight."""
    req_mb = int(requested_vram_mb if requested_vram_mb is not None else (model.get("estimated_vram_mb") or 2048))
    headroom = cfg.vram_headroom_mb
    vram_total = int(telemetry.get("vram_total_mb") or 0)
    vram_free = int(telemetry.get("vram_free_mb") or 0)
    ram_free = int(telemetry.get("ram_free_mb") or 0)
    usable_free = max(0, vram_free - headroom)
    deficit_mb = max(0, req_mb - usable_free) if vram_total > 0 else 0

    fits_now = (vram_total > 0 and deficit_mb == 0) or (vram_total == 0 and ram_free >= req_mb)

    active_instances = db.list_instances(active_only=True)
    active_leases = db.list_leases(purge_expired=True)
    leases_by_inst: dict[str, list[dict[str, Any]]] = {}
    for l in active_leases:
        if l.get("instance_id"):
            leases_by_inst.setdefault(l["instance_id"], []).append(l)

    # 1. Evictable managed instances (unpinned, sorted by lowest max-lease-priority then oldest last_used_at)
    evict_candidates: list[dict[str, Any]] = []
    for inst in active_instances:
        inst_leases = leases_by_inst.get(inst["instance_id"], [])
        has_pinned_lease = any(l.get("pinned") for l in inst_leases)
        if inst.get("pinned") or has_pinned_lease:
            continue
        max_prio = max((int(l.get("priority", 0)) for l in inst_leases), default=0)
        vram_held = int(inst.get("measured_vram_mb") or inst.get("estimated_vram_mb") or 0)
        evict_candidates.append(
            {
                "instance_id": inst["instance_id"],
                "model_id": inst["model_id"],
                "runner_id": inst["runner_id"],
                "vram_mb": vram_held,
                "active_leases": [
                    {"owner": l["owner"], "purpose": l["purpose"], "priority": l["priority"]}
                    for l in inst_leases
                ],
                "idle_seconds": int(max(0, time.time() - float(inst.get("last_used_at", time.time())))),
                "_sort_key": (len(inst_leases) > 0, max_prio, float(inst.get("last_used_at", 0))),
            }
        )
    evict_candidates.sort(key=lambda x: x["_sort_key"])

    evict_set: list[dict[str, Any]] = []
    freed = 0
    for c in evict_candidates:
        clean = {k: v for k, v in c.items() if not k.startswith("_")}
        evict_set.append(clean)
        freed += c["vram_mb"]
        if freed >= deficit_mb and deficit_mb > 0:
            break

    # 2. Partial GPU offload / CPU fallback option
    offload_option: dict[str, Any] | None = None
    if not fits_now:
        if model.get("format") == "gguf" and ram_free >= req_mb:
            ratio = min(0.95, max(0.0, usable_free / max(1, req_mb)))
            suggested_layers = int(round(ratio * 40)) if usable_free >= 1024 else 0
            offload_option = {
                "strategy": "offload",
                "feasible": True,
                "suggested_gpu_layers": suggested_layers,
                "estimated_ram_mb": max(512, req_mb - usable_free),
                "summary": (
                    f"Partial GPU offload (-ngl {suggested_layers}) spilling ~{max(512, req_mb - usable_free)} MiB to system RAM ({ram_free} MiB free)."
                    if suggested_layers > 0
                    else f"CPU-only launch (-ngl 0) using ~{req_mb} MiB of your {ram_free} MiB free system RAM."
                ),
            }
        elif model.get("modality") in ("decision", "embedding", "reranker", "tts", "asr") and ram_free >= req_mb:
            offload_option = {
                "strategy": "offload",
                "feasible": True,
                "suggested_gpu_layers": 0,
                "estimated_ram_mb": req_mb,
                "summary": f"Run '{model['display_name']}' on CPU (ONNX/Transformers) using ~{req_mb} MiB RAM without touching GPU VRAM.",
            }

    # 2b. Secondary / Integrated GPU option (e.g. Intel Arc / AMD iGPU via Vulkan / DirectML / OpenVINO)
    secondary_gpu_option: dict[str, Any] | None = None
    if not fits_now:
        sec_gpus = [
            g
            for g in telemetry.get("gpus", [])
            if g.get("gpu_type") == "integrated" and int(g.get("vram_free_mb") or 0) >= req_mb
        ]
        if sec_gpus:
            sg = sec_gpus[0]
            secondary_gpu_option = {
                "strategy": "secondary_gpu",
                "feasible": True,
                "gpu_index": sg["index"],
                "gpu_name": sg["name"],
                "available_memory_mb": sg["vram_free_mb"],
                "supported_backends": sg.get("supported_backends", ["vulkan", "directml"]),
                "summary": (
                    f"Run '{model['display_name']}' on secondary GPU '{sg['name']}' "
                    f"({sg['vram_free_mb']} MiB shared memory free) via Vulkan / DirectML / OpenVINO without using primary discrete VRAM."
                ),
            }

    # 3. Quantize / smaller quant option
    quant_option: dict[str, Any] | None = None
    if not fits_now and model.get("format") in ("gguf", "onnx"):
        cur_q = (model.get("quantization") or "FP16").upper()
        target_q = "Q4_K_M" if model.get("format") == "gguf" else "INT8"
        if cur_q in ("Q4_K_M", "Q4_K_S", "Q4_0") and model.get("format") == "gguf":
            target_q = "Q3_K_M"
        est_after = int(req_mb * (0.55 if cur_q in ("FP16", "BF16", "F16", "Q8_0") else 0.78))
        quant_option = {
            "strategy": "quantize",
            "feasible": True,
            "current_quant": cur_q,
            "recommended_quant": target_q,
            "estimated_vram_after_mb": est_after,
            "summary": f"Quantize '{model['display_name']}' locally to {target_q} (~{est_after} MiB VRAM) or pull a smaller quant.",
        }

    # 4. Lighter installed alternative for the same modality
    alternatives: list[dict[str, Any]] = []
    for cand in db.list_models(modality=model.get("modality"), limit=50):
        if cand["model_id"] == model["model_id"]:
            continue
        c_vram = int(cand.get("estimated_vram_mb") or 0)
        if c_vram < req_mb and (usable_free >= c_vram or c_vram <= int(req_mb * 0.7)):
            alternatives.append(
                {
                    "model_id": cand["model_id"],
                    "display_name": cand["display_name"],
                    "quantization": cand.get("quantization"),
                    "estimated_vram_mb": c_vram,
                    "fits_now": usable_free >= c_vram,
                }
            )
    alternatives.sort(key=lambda x: (-int(x["fits_now"]), x["estimated_vram_mb"]))

    # 5. Unmanaged external GPU processes holding VRAM (informational — never killed automatically)
    external_gpu = [
        {
            "pid": p["pid"],
            "process_name": p["process_name"],
            "vram_mb": p["vram_mb"],
            "detected_kind": p.get("detected_kind"),
            "owner_hint": p.get("owner_hint"),
            "endpoint_url": p.get("endpoint_url"),
        }
        for p in telemetry.get("external_processes", [])
        if int(p.get("vram_mb") or 0) > 0
    ]

    options: list[dict[str, Any]] = []
    if fits_now:
        options.append({"strategy": "start_now", "feasible": True, "summary": "Sufficient VRAM/RAM available to launch immediately."})
    else:
        if evict_set:
            options.append(
                {
                    "strategy": "evict",
                    "feasible": freed >= deficit_mb,
                    "freed_vram_mb": freed,
                    "instances_to_evict": evict_set,
                    "summary": f"Evict {len(evict_set)} unpinned managed instance(s) to free ~{freed} MiB VRAM.",
                }
            )
        if offload_option:
            options.append(offload_option)
        if secondary_gpu_option:
            options.append(secondary_gpu_option)
        if alternatives:
            options.append(
                {
                    "strategy": "switch_alternative",
                    "feasible": any(a["fits_now"] for a in alternatives),
                    "alternatives": alternatives[:5],
                    "summary": f"Switch to a lighter already-installed {model.get('modality')} model ({alternatives[0]['display_name']}, ~{alternatives[0]['estimated_vram_mb']} MiB).",
                }
            )
        if quant_option:
            options.append(quant_option)
        options.append(
            {
                "strategy": "queue",
                "feasible": True,
                "summary": f"Place request into collaborative VRAM queue (waiting for {deficit_mb} MiB to free up).",
            }
        )
        if external_gpu:
            ext_total = sum(p["vram_mb"] for p in external_gpu)
            options.append(
                {
                    "strategy": "external_coordination",
                    "feasible": ext_total >= deficit_mb,
                    "external_gpu_processes": external_gpu,
                    "summary": (
                        f"{len(external_gpu)} unmanaged external GPU process(es) are holding {ext_total} MiB VRAM. "
                        "Coordinate with their owner or call manage_leases_and_queue(action='approve_external_stop', pid=..., dry_run=False) after user confirmation."
                    ),
                }
            )

    return {
        "fits_now": fits_now,
        "model_id": model["model_id"],
        "display_name": model["display_name"],
        "required_vram_mb": req_mb,
        "vram_total_mb": vram_total,
        "vram_free_mb": vram_free,
        "vram_headroom_mb": headroom,
        "usable_vram_mb": usable_free,
        "deficit_mb": deficit_mb,
        "ram_free_mb": ram_free,
        "options": options,
        "collaborative_guidance": (
            "Model fits in current memory."
            if fits_now
            else "VRAM is tight. Review `options` with the user or calling agent and retry start_model with strategy='evict'|'offload'|'queue', switch to an alternative, quantize locally, or explicitly release an external GPU process."
        ),
    }
