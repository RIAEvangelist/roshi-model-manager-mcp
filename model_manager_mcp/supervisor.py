"""Process supervisor, lifecycle manager, health watcher, and collaborative lease/queue coordinator."""

from __future__ import annotations

import os
import socket
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import httpx
import psutil

from .catalog import find_models_for_task
from .config import ManagerConfig
from .db import ModelManagerDB, utc_ts
from .hardware import get_system_telemetry
from .runners.registry import RunnerRegistry
from .vram_governor import build_memory_plan


def find_free_port(preferred: int = 8080, reserved: set[int] | None = None) -> int:
    skip = reserved or set()
    for port in range(preferred, preferred + 200):
        if port in skip:
            continue
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class ModelSupervisor:
    """Supervises managed runner processes, live telemetry, collaborative leases, and VRAM queues."""

    def __init__(self, cfg: ManagerConfig, db: ModelManagerDB, registry: RunnerRegistry) -> None:
        self.cfg = cfg
        self.db = db
        self.registry = registry
        self._lock = threading.RLock()
        self._procs: dict[str, subprocess.Popen[Any]] = {}
        self._external_registered: dict[str, dict[str, Any]] = {}
        self._last_telemetry: dict[str, Any] = {}

    def _active_managed_pids(self) -> set[int]:
        pids: set[int] = set()
        for inst in self.db.list_instances(active_only=True):
            if inst.get("pid"):
                pids.add(int(inst["pid"]))
        return pids

    def refresh_telemetry(self) -> dict[str, Any]:
        """Reconcile managed PIDs, scan external GPU processes, check idle TTLs, and promote ready queue items."""
        with self._lock:
            active = self.db.list_instances(active_only=True)
            managed_pids: set[int] = set()
            for inst in active:
                iid = inst["instance_id"]
                pid = inst.get("pid")
                mode = (inst.get("metadata") or {}).get("mode", "process")
                if mode == "ollama_api":
                    continue
                if pid:
                    if psutil.pid_exists(int(pid)):
                        try:
                            p = psutil.Process(int(pid))
                            if p.status() == psutil.STATUS_ZOMBIE:
                                self.db.mark_instance_stopped(iid, status="exited")
                                self._procs.pop(iid, None)
                                continue
                            managed_pids.add(int(pid))
                        except psutil.Error:
                            self.db.mark_instance_stopped(iid, status="exited")
                            self._procs.pop(iid, None)
                    else:
                        self.db.mark_instance_stopped(iid, status="exited")
                        self._procs.pop(iid, None)
                        self.db.add_event("instance_exited", f"Managed instance {iid} exited.", {"instance_id": iid})

            telemetry = get_system_telemetry(vault_dir=self.cfg.vault_dir, managed_pids=managed_pids)

            # Merge cooperatively registered sibling MCP models into external processes list
            ext_list = list(telemetry.get("external_processes", []))
            ext_pids = {int(x["pid"]) for x in ext_list}
            for reg in list(self._external_registered.values()):
                rpid = int(reg.get("pid") or 0)
                if rpid and not psutil.pid_exists(rpid):
                    self._external_registered.pop(reg["registration_id"], None)
                    continue
                if rpid and rpid in ext_pids:
                    for item in ext_list:
                        if int(item["pid"]) == rpid:
                            item["owner_hint"] = reg.get("owner") or item.get("owner_hint")
                            item["endpoint_url"] = reg.get("endpoint_url") or item.get("endpoint_url")
                            item["metadata"]["registered_model"] = reg.get("model_name")
                else:
                    ext_list.append(
                        {
                            "pid": rpid or 0,
                            "process_name": reg.get("owner", "sibling_mcp"),
                            "cmdline": reg.get("model_name", ""),
                            "vram_mb": int(reg.get("vram_mb") or 0),
                            "ram_mb": int(reg.get("ram_mb") or 0),
                            "gpu_index": 0,
                            "detected_kind": reg.get("owner", "sibling_mcp"),
                            "endpoint_url": reg.get("endpoint_url"),
                            "owner_hint": reg.get("owner"),
                            "metadata": reg,
                        }
                    )

            telemetry["external_processes"] = ext_list
            self.db.replace_external_processes([p for p in ext_list if p.get("pid")])
            self._last_telemetry = telemetry

            # Enforce idle TTL on unpinned managed instances with zero active leases
            now = utc_ts()
            leases = self.db.list_leases(purge_expired=True)
            leased_insts = {l["instance_id"] for l in leases if l.get("instance_id")}
            for inst in self.db.list_instances(active_only=True):
                ttl = inst.get("idle_ttl_sec")
                if ttl and ttl > 0 and not inst.get("pinned") and inst["instance_id"] not in leased_insts:
                    idle = now - float(inst.get("last_used_at", now))
                    if idle >= ttl:
                        self.stop_model(inst["instance_id"], reason=f"idle_ttl_expired ({ttl}s)")

            # Check collaborative VRAM queue for items that now fit
            usable_free = max(0, int(telemetry.get("vram_free_mb") or 0) - self.cfg.vram_headroom_mb)
            for q in self.db.list_queue(active_only=True):
                if q["status"] == "queued" and (
                    telemetry.get("gpu_count", 0) == 0 or usable_free >= int(q["required_vram_mb"])
                ):
                    self.db.update_queue_status(
                        q["queue_id"],
                        "ready",
                        notes=f"VRAM available ({usable_free} MiB usable >= {q['required_vram_mb']} MiB required).",
                    )
                    self.db.add_event(
                        "queue_ready",
                        f"Queued request {q['queue_id']} ({q['requester']}) now has sufficient VRAM.",
                        {"queue_id": q["queue_id"], "requester": q["requester"], "model_id": q.get("model_id")},
                    )

            return telemetry

    def get_running_status(self) -> dict[str, Any]:
        telemetry = self.refresh_telemetry()
        instances = self.db.list_instances(active_only=True)
        leases = self.db.list_leases(purge_expired=True)
        leases_by_inst: dict[str, list[dict[str, Any]]] = {}
        for l in leases:
            if l.get("instance_id"):
                leases_by_inst.setdefault(l["instance_id"], []).append(l)

        enriched_instances = []
        for inst in instances:
            m = self.db.get_model(inst["model_id"])
            enriched_instances.append(
                {
                    **inst,
                    "model_name": m["display_name"] if m else inst["model_id"],
                    "modality": m["modality"] if m else "unknown",
                    "leases": leases_by_inst.get(inst["instance_id"], []),
                }
            )

        return {
            "status": "ok",
            "timestamp": utc_ts(),
            "hardware": {
                "os": telemetry["os"],
                "arch": telemetry["arch"],
                "ram_total_mb": telemetry["ram_total_mb"],
                "ram_used_mb": telemetry["ram_used_mb"],
                "ram_free_mb": telemetry["ram_free_mb"],
                "ram_used_pct": telemetry["ram_used_pct"],
                "disk_free_gb": telemetry["disk_free_gb"],
                "gpu_count": telemetry["gpu_count"],
                "gpus": telemetry["gpus"],
                "vram_total_mb": telemetry["vram_total_mb"],
                "vram_used_mb": telemetry["vram_used_mb"],
                "vram_free_mb": telemetry["vram_free_mb"],
            },
            "managed_instances": enriched_instances,
            "external_processes": telemetry["external_processes"],
            "active_leases": leases,
            "vram_queue": self.db.list_queue(active_only=True),
            "recent_events": self.db.list_events(limit=25),
        }

    def propose_memory_plan(self, model_id_or_name: str, requested_vram_mb: int | None = None) -> dict[str, Any]:
        model = self.db.get_model(model_id_or_name)
        if not model:
            return {"status": "error", "error": f"Model '{model_id_or_name}' not found in catalog."}
        telemetry = self.refresh_telemetry()
        return {"status": "ok", "memory_plan": build_memory_plan(self.cfg, self.db, telemetry, model, requested_vram_mb)}

    def start_model(
        self,
        model_id_or_name: str,
        runner_id: str | None = None,
        profile_name: str | None = None,
        port: int | None = None,
        gpu_layers: int | None = None,
        context_size: int | None = None,
        extra_args: list[str] | None = None,
        owner: str = "agent",
        purpose: str = "",
        priority: int = 50,
        pinned: bool = False,
        idle_ttl_sec: int | None = None,
        strategy: str = "check",  # check | evict | offload | queue | force
        wait_ready_sec: float = 12.0,
    ) -> dict[str, Any]:
        """Start a local model with collaborative VRAM preflight, lease attachment, and health verification."""
        with self._lock:
            profile = self.db.get_profile(profile_name) if profile_name else None
            target_model_ref = model_id_or_name or (profile.get("model_id") if profile else "")
            model = self.db.get_model(target_model_ref)
            if not model:
                return {"status": "error", "error": f"Model '{target_model_ref}' not found. Run scan_system_models or pull it first."}

            # Check if already running -> reuse & attach collaborative lease!
            for inst in self.db.list_instances(active_only=True):
                if inst["model_id"] == model["model_id"] and (not runner_id or inst["runner_id"] == runner_id):
                    lease = self.db.create_lease(
                        owner=owner,
                        instance_id=inst["instance_id"],
                        model_id=model["model_id"],
                        purpose=purpose or "reused_running_instance",
                        priority=priority,
                        pinned=pinned,
                        ttl_sec=idle_ttl_sec or self.cfg.default_idle_ttl_sec,
                    )
                    self.db.touch_instance(inst["instance_id"])
                    return {
                        "status": "already_running",
                        "instance": inst,
                        "lease": lease,
                        "message": f"Reusing already-running '{model['display_name']}' at {inst.get('endpoint_url')}.",
                    }

            chosen_runner = runner_id or (profile.get("runner_id") if profile else None) or model.get("preferred_runner")
            if not chosen_runner:
                compat = model.get("compatible_runners") or []
                chosen_runner = compat[0] if compat else "llama.cpp"

            adapter = self.registry.get(chosen_runner)
            if not adapter:
                return {"status": "error", "error": f"Runner '{chosen_runner}' not found."}

            det = adapter.detect()
            self.db.upsert_runner(det)
            if not det.get("installed"):
                return {
                    "status": "missing_runner",
                    "runner_id": chosen_runner,
                    "model": model,
                    "recommended_action": f"manage_runners(action='install', runner_id='{chosen_runner}', dry_run=True)",
                }

            # Collaborative VRAM preflight
            telemetry = self.refresh_telemetry()
            effective_gpu_layers = gpu_layers if gpu_layers is not None else (profile.get("gpu_layers") if profile else None)
            plan = build_memory_plan(self.cfg, self.db, telemetry, model)

            if not plan["fits_now"] and strategy != "force":
                if strategy == "queue":
                    q_item = self.db.enqueue_vram_request(
                        requester=owner,
                        required_vram_mb=plan["required_vram_mb"],
                        task=model["modality"],
                        model_id=model["model_id"],
                        runner_id=chosen_runner,
                        priority=priority,
                        notes=purpose,
                    )
                    self.db.add_event(
                        "vram_queued",
                        f"Queued '{model['display_name']}' for {owner} (needs {plan['required_vram_mb']} MiB).",
                        {"queue_id": q_item["queue_id"]},
                        actor=owner,
                    )
                    return {"status": "queued", "queue_item": q_item, "memory_plan": plan}

                if strategy == "offload":
                    off_opt = next((o for o in plan["options"] if o.get("strategy") == "offload"), None)
                    if off_opt:
                        effective_gpu_layers = int(off_opt.get("suggested_gpu_layers", 0))
                    else:
                        return {"status": "insufficient_vram", "memory_plan": plan}

                elif strategy == "evict":
                    ev_opt = next((o for o in plan["options"] if o.get("strategy") == "evict"), None)
                    if not ev_opt or not ev_opt.get("feasible"):
                        return {
                            "status": "insufficient_vram",
                            "message": "Cannot free enough VRAM from unpinned managed instances alone.",
                            "memory_plan": plan,
                        }
                    evicted: list[str] = []
                    for item in ev_opt["instances_to_evict"]:
                        self.stop_model(item["instance_id"], reason=f"evicted_for_{model['display_name']}")
                        evicted.append(item["instance_id"])
                    self.db.add_event(
                        "vram_evicted",
                        f"Evicted {len(evicted)} managed instance(s) to make room for {model['display_name']}.",
                        {"evicted": evicted},
                        actor=owner,
                    )
                else:
                    return {"status": "insufficient_vram", "memory_plan": plan}

            # Allocate port & build launch command
            active_ports = {int(i["port"]) for i in self.db.list_instances(active_only=True) if i.get("port")}
            desired_port = port or (profile.get("port") if profile else None) or adapter.default_port
            chosen_port = find_free_port(desired_port, reserved=active_ports) if adapter.runner_id != "ollama" else desired_port

            merged_args = [*(profile.get("args", []) if profile else []), *(extra_args or [])]
            merged_env = dict(profile.get("env", {}) if profile else {})
            eff_ctx = context_size or (profile.get("context_size") if profile else None)
            eff_ttl = idle_ttl_sec if idle_ttl_sec is not None else (profile.get("idle_ttl_sec") if profile else self.cfg.default_idle_ttl_sec)
            eff_pinned = pinned or bool(profile.get("pinned") if profile else False)

            spec = adapter.build_launch_spec(
                model=model,
                port=chosen_port,
                gpu_layers=effective_gpu_layers,
                context_size=eff_ctx,
                extra_args=merged_args,
                extra_env=merged_env,
            )

            instance_id = f"inst-{uuid.uuid4().hex[:8]}"
            log_path = self.cfg.logs_dir / f"{instance_id}.log"

            if spec.mode == "cli_oneshot":
                return {
                    "status": "cli_oneshot_ready",
                    "runner_id": chosen_runner,
                    "model": model,
                    "command": spec.command,
                    "notes": spec.notes,
                }

            if spec.mode == "ollama_api":
                return self._start_ollama_model(
                    instance_id=instance_id,
                    model=model,
                    spec=spec,
                    owner=owner,
                    purpose=purpose,
                    priority=priority,
                    pinned=eff_pinned,
                    idle_ttl_sec=eff_ttl,
                )

            # Spawn supervised detached process
            proc_env = dict(os.environ)
            proc_env.update(spec.env)
            log_file = log_path.open("ab")
            creationflags = 0
            if os.name == "nt":
                creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            proc = subprocess.Popen(
                spec.command,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                cwd=spec.cwd,
                env=proc_env,
                creationflags=creationflags,
                start_new_session=(os.name != "nt"),
            )
            log_file.close()
            self._procs[instance_id] = proc

            inst = self.db.upsert_instance(
                {
                    "instance_id": instance_id,
                    "model_id": model["model_id"],
                    "runner_id": chosen_runner,
                    "profile_name": profile_name,
                    "pid": proc.pid,
                    "endpoint_url": spec.endpoint_url,
                    "port": spec.port,
                    "status": "starting",
                    "gpu_index": 0 if telemetry.get("gpu_count", 0) > 0 else None,
                    "estimated_vram_mb": plan["required_vram_mb"],
                    "pinned": eff_pinned,
                    "idle_ttl_sec": eff_ttl,
                    "log_path": str(log_path),
                    "command": spec.command,
                    "metadata": {"mode": spec.mode, "notes": spec.notes, "gpu_layers": effective_gpu_layers},
                }
            )

            # Wait briefly for health endpoint or early crash
            healthy = False
            health_detail = "starting"
            deadline = time.time() + max(1.0, wait_ready_sec)
            while time.time() < deadline:
                if proc.poll() is not None:
                    self.db.mark_instance_stopped(instance_id, status="failed")
                    return {
                        "status": "failed_to_start",
                        "exit_code": proc.returncode,
                        "instance": self.db.get_instance(instance_id),
                        "recent_logs": self.get_logs(instance_id, lines=40).get("logs", ""),
                    }
                ok, detail = adapter.health_check(spec.health_url, timeout=1.5)
                if ok:
                    healthy = True
                    health_detail = detail
                    break
                time.sleep(0.5)

            final_status = "running" if healthy else "starting"
            self.db.touch_instance(instance_id, measured_vram_mb=plan["required_vram_mb"], status=final_status)
            inst = self.db.get_instance(instance_id) or inst

            lease = self.db.create_lease(
                owner=owner,
                instance_id=instance_id,
                model_id=model["model_id"],
                purpose=purpose or f"started_{model['modality']}",
                priority=priority,
                pinned=eff_pinned,
                ttl_sec=eff_ttl,
            )
            self.db.add_event(
                "model_started",
                f"Started '{model['display_name']}' via {chosen_runner} on {spec.endpoint_url} (owner={owner}).",
                {"instance_id": instance_id, "model_id": model["model_id"], "runner_id": chosen_runner},
                actor=owner,
            )
            return {
                "status": final_status,
                "health": health_detail,
                "instance": inst,
                "lease": lease,
                "notes": spec.notes,
            }

    def _start_ollama_model(
        self,
        instance_id: str,
        model: dict[str, Any],
        spec: Any,
        owner: str,
        purpose: str,
        priority: int,
        pinned: bool,
        idle_ttl_sec: int | None,
    ) -> dict[str, Any]:
        ollama_name = (model.get("metadata") or {}).get("ollama_name") or model["display_name"]
        base_url = spec.endpoint_url or "http://127.0.0.1:11434"
        try:
            keep = f"{idle_ttl_sec}s" if (idle_ttl_sec and idle_ttl_sec > 0) else "-1"
            with httpx.Client(trust_env=False, timeout=60.0) as hc:
                r = hc.post(
                    f"{base_url}/api/generate",
                    json={"model": ollama_name, "prompt": "", "keep_alive": keep},
                )
            r.raise_for_status()
        except Exception as exc:
            return {"status": "error", "error": f"Ollama preload failed for '{ollama_name}': {exc}"}

        inst = self.db.upsert_instance(
            {
                "instance_id": instance_id,
                "model_id": model["model_id"],
                "runner_id": "ollama",
                "endpoint_url": base_url,
                "port": 11434,
                "status": "running",
                "estimated_vram_mb": model.get("estimated_vram_mb", 0),
                "measured_vram_mb": model.get("estimated_vram_mb", 0),
                "pinned": pinned,
                "idle_ttl_sec": idle_ttl_sec,
                "command": ["ollama", "run", ollama_name],
                "metadata": {"mode": "ollama_api", "ollama_name": ollama_name},
            }
        )
        lease = self.db.create_lease(
            owner=owner,
            instance_id=instance_id,
            model_id=model["model_id"],
            purpose=purpose or "ollama_preload",
            priority=priority,
            pinned=pinned,
            ttl_sec=idle_ttl_sec,
        )
        self.db.add_event("model_started", f"Preloaded Ollama model '{ollama_name}' (owner={owner}).", {"instance_id": instance_id}, actor=owner)
        return {"status": "running", "instance": inst, "lease": lease}

    def stop_model(self, instance_id: str, reason: str = "user_requested", force: bool = False) -> dict[str, Any]:
        with self._lock:
            inst = self.db.get_instance(instance_id)
            if not inst:
                # Allow stopping by model_id if only one active instance matches
                for cand in self.db.list_instances(active_only=True):
                    if cand["model_id"] == instance_id:
                        inst = cand
                        instance_id = cand["instance_id"]
                        break
            if not inst:
                return {"status": "error", "error": f"Instance '{instance_id}' not found."}

            mode = (inst.get("metadata") or {}).get("mode", "process")
            if mode == "ollama_api":
                ollama_name = (inst.get("metadata") or {}).get("ollama_name")
                if ollama_name:
                    try:
                        with httpx.Client(trust_env=False, timeout=10.0) as hc:
                            hc.post(
                                f"{inst.get('endpoint_url') or 'http://127.0.0.1:11434'}/api/generate",
                                json={"model": ollama_name, "prompt": "", "keep_alive": 0},
                            )
                    except Exception:
                        pass
                self.db.mark_instance_stopped(instance_id, status="stopped")
                self.db.add_event("model_stopped", f"Unloaded Ollama instance {instance_id} ({reason}).", {"instance_id": instance_id})
                return {"status": "stopped", "instance_id": instance_id, "reason": reason}

            pid = inst.get("pid")
            if pid and psutil.pid_exists(int(pid)):
                try:
                    p = psutil.Process(int(pid))
                    for child in p.children(recursive=True):
                        child.terminate()
                    if force:
                        p.kill()
                    else:
                        p.terminate()
                        try:
                            p.wait(timeout=6.0)
                        except psutil.TimeoutExpired:
                            p.kill()
                except psutil.Error:
                    pass
            self._procs.pop(instance_id, None)
            self.db.mark_instance_stopped(instance_id, status="stopped")
            self.db.add_event("model_stopped", f"Stopped managed instance {instance_id} ({reason}).", {"instance_id": instance_id})
            return {"status": "stopped", "instance_id": instance_id, "reason": reason}

    def ensure_task_model(
        self,
        task: str,
        owner: str = "agent",
        purpose: str = "",
        preferred_runner: str | None = None,
        max_vram_mb: int | None = None,
        auto_start: bool = True,
        strategy: str = "check",
        priority: int = 50,
        pinned: bool = False,
    ) -> dict[str, Any]:
        """Collaborative one-call flow: check if task model is running -> reuse; else start best installed or propose plan."""
        telemetry = self.refresh_telemetry()
        lookup = find_models_for_task(
            self.db,
            task=task,
            vram_total_mb=telemetry.get("vram_total_mb", 0),
            vram_free_mb=telemetry.get("vram_free_mb", 0),
            preferred_runner=preferred_runner,
            max_vram_mb=max_vram_mb,
        )

        # 1. Already running managed model -> attach lease & return
        if lookup["running_managed_models"]:
            top = lookup["running_managed_models"][0]
            inst = top["running_instance"]
            lease = self.db.create_lease(
                owner=owner,
                instance_id=inst["instance_id"],
                model_id=top["model_id"],
                purpose=purpose or f"task:{task}",
                priority=priority,
                pinned=pinned,
                ttl_sec=self.cfg.default_idle_ttl_sec,
            )
            return {
                "status": "running",
                "reused": True,
                "task": task,
                "resolved_modality": lookup["resolved_modality"],
                "model": top,
                "instance": inst,
                "lease": lease,
            }

        # 2. Installed on disk -> start best candidate (or return candidates if auto_start=False)
        if lookup["installed_candidates"]:
            best = lookup["installed_candidates"][0]
            if not auto_start:
                return {
                    "status": "installed_ready_to_start",
                    "task": task,
                    "best_candidate": best,
                    "all_candidates": lookup["installed_candidates"],
                }
            res = self.start_model(
                model_id_or_name=best["model_id"],
                runner_id=preferred_runner or best.get("preferred_runner"),
                owner=owner,
                purpose=purpose or f"task:{task}",
                priority=priority,
                pinned=pinned,
                strategy=strategy,
            )
            return {
                "task": task,
                "resolved_modality": lookup["resolved_modality"],
                "selected_model": best,
                **res,
            }

        # 3. Running external service covers the task
        if lookup["running_external_matches"]:
            return {
                "status": "external_service_available",
                "task": task,
                "resolved_modality": lookup["resolved_modality"],
                "external_services": lookup["running_external_matches"],
                "recommended_to_install": lookup["recommended_to_install"],
            }

        # 4. Nothing installed -> return hardware-matched curated recommendations
        return {
            "status": "not_installed",
            "task": task,
            "resolved_modality": lookup["resolved_modality"],
            "recommended_to_install": lookup["recommended_to_install"],
            "next_step": "Pick a recommended model and call manage_models(action='pull', source_uri=..., dry_run=True).",
        }

    def register_external_model(
        self,
        owner: str,
        model_name: str,
        modality: str = "llm",
        pid: int | None = None,
        endpoint_url: str | None = None,
        vram_mb: int = 0,
        ram_mb: int = 0,
    ) -> dict[str, Any]:
        reg_id = f"ext-{uuid.uuid4().hex[:8]}"
        entry = {
            "registration_id": reg_id,
            "owner": owner,
            "model_name": model_name,
            "modality": modality,
            "pid": pid,
            "endpoint_url": endpoint_url,
            "vram_mb": int(vram_mb),
            "ram_mb": int(ram_mb),
            "registered_at": utc_ts(),
        }
        self._external_registered[reg_id] = entry
        self.db.add_event(
            "external_registered",
            f"Sibling service '{owner}' registered active model '{model_name}' ({vram_mb} MiB VRAM).",
            entry,
            actor=owner,
        )
        return entry

    def approve_external_stop(self, pid: int, dry_run: bool = True, actor: str = "user") -> dict[str, Any]:
        """Explicitly stop an unmanaged external GPU/model process ONLY when dry_run=False."""
        if not psutil.pid_exists(pid):
            return {"status": "not_found", "pid": pid}
        try:
            p = psutil.Process(pid)
            info = {"pid": pid, "name": p.name(), "cmdline": " ".join(p.cmdline())[:400]}
        except psutil.Error as exc:
            return {"status": "error", "error": str(exc)}
        if dry_run:
            return {
                "status": "dry_run",
                "process": info,
                "warning": "This is an UNMANAGED external process. Confirm with the user before calling with dry_run=False.",
            }
        try:
            p.terminate()
            try:
                p.wait(timeout=5.0)
            except psutil.TimeoutExpired:
                p.kill()
            self.db.add_event("external_stopped", f"Terminated external process PID {pid} ({info['name']}).", info, actor=actor)
            return {"status": "stopped", "process": info}
        except psutil.Error as exc:
            return {"status": "error", "error": str(exc)}

    def get_logs(self, instance_id: str, lines: int = 80) -> dict[str, Any]:
        inst = self.db.get_instance(instance_id)
        if not inst or not inst.get("log_path"):
            return {"status": "error", "error": f"No log file found for instance '{instance_id}'."}
        lp = Path(inst["log_path"])
        if not lp.exists():
            return {"status": "ok", "instance_id": instance_id, "logs": ""}
        content = lp.read_text(encoding="utf-8", errors="replace").splitlines()
        return {
            "status": "ok",
            "instance_id": instance_id,
            "log_path": str(lp),
            "lines_returned": min(len(content), lines),
            "logs": "\n".join(content[-lines:]),
        }
