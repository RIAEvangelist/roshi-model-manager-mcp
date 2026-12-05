"""Hardware, GPU VRAM, RAM, disk, toolchain, and external GPU/model process discovery."""

from __future__ import annotations

import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import psutil


def _run_quiet(cmd: list[str], timeout: float = 5.0) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return proc.returncode, (proc.stdout or "").strip()
    except Exception:
        return 1, ""


def detect_nvidia_gpus() -> list[dict[str, Any]]:
    if not shutil.which("nvidia-smi"):
        return []
    rc, out = _run_quiet(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu,driver_version,compute_cap",
            "--format=csv,noheader,nounits",
        ]
    )
    if rc != 0 or not out:
        return []
    gpus: list[dict[str, Any]] = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        try:
            idx = int(parts[0])
            total_mb = int(float(parts[2]))
            used_mb = int(float(parts[3]))
            free_mb = int(float(parts[4]))
        except ValueError:
            continue
        util = _safe_int(parts[5]) if len(parts) > 5 else None
        temp = _safe_int(parts[6]) if len(parts) > 6 else None
        driver = parts[7] if len(parts) > 7 else None
        compute_cap = parts[8] if len(parts) > 8 else None
        sm_arch = None
        if compute_cap and "." in compute_cap:
            sm_arch = "sm_" + compute_cap.replace(".", "")
        gpus.append(
            {
                "index": idx,
                "vendor": "nvidia",
                "name": parts[1],
                "vram_total_mb": total_mb,
                "vram_used_mb": used_mb,
                "vram_free_mb": free_mb,
                "utilization_pct": util,
                "temperature_c": temp,
                "driver_version": driver,
                "compute_capability": compute_cap,
                "cuda_arch": sm_arch,
            }
        )
    return gpus


def detect_apple_silicon_gpu() -> list[dict[str, Any]]:
    if sys.platform != "darwin" or platform.machine().lower() not in ("arm64", "aarch64"):
        return []
    vm = psutil.virtual_memory()
    # Unified memory on Apple Silicon: ~75% typically available to Metal
    total_mb = int((vm.total / (1024 * 1024)) * 0.75)
    free_mb = int((vm.available / (1024 * 1024)) * 0.75)
    return [
        {
            "index": 0,
            "vendor": "apple",
            "name": f"Apple Silicon Unified GPU ({platform.processor() or 'arm64'})",
            "vram_total_mb": total_mb,
            "vram_used_mb": max(0, total_mb - free_mb),
            "vram_free_mb": free_mb,
            "utilization_pct": None,
            "temperature_c": None,
            "driver_version": platform.mac_ver()[0],
            "compute_capability": "metal",
            "cuda_arch": None,
        }
    ]


def detect_rocm_gpus() -> list[dict[str, Any]]:
    if not shutil.which("rocm-smi"):
        return []
    rc, out = _run_quiet(["rocm-smi", "--showmeminfo", "vram", "--csv"])
    if rc != 0 or not out:
        return []
    gpus: list[dict[str, Any]] = []
    lines = [ln.strip() for ln in out.splitlines() if ln.strip() and not ln.lower().startswith("device")]
    for i, ln in enumerate(lines):
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) >= 3:
            total_b = _safe_int(parts[1]) or 0
            used_b = _safe_int(parts[2]) or 0
            total_mb = total_b // (1024 * 1024)
            used_mb = used_b // (1024 * 1024)
            gpus.append(
                {
                    "index": i,
                    "vendor": "amd",
                    "name": f"AMD ROCm GPU {i}",
                    "vram_total_mb": total_mb,
                    "vram_used_mb": used_mb,
                    "vram_free_mb": max(0, total_mb - used_mb),
                    "utilization_pct": None,
                    "temperature_c": None,
                    "driver_version": None,
                    "compute_capability": "rocm",
                    "cuda_arch": None,
                }
            )
    return gpus


def _detect_windows_dxgi_gpus() -> list[dict[str, Any]]:
    """Fast pure-Python DXGI enumeration on Windows (discovers NVIDIA, Intel, and AMD hardware GPUs)."""
    if sys.platform != "win32":
        return []
    try:
        import ctypes
        import ctypes.wintypes as wt

        class LUID(ctypes.Structure):
            _fields_ = [("LowPart", wt.DWORD), ("HighPart", wt.LONG)]

        class DXGI_ADAPTER_DESC1(ctypes.Structure):
            _fields_ = [
                ("Description", ctypes.c_wchar * 128),
                ("VendorId", wt.UINT),
                ("DeviceId", wt.UINT),
                ("SubSysId", wt.UINT),
                ("Revision", wt.UINT),
                ("DedicatedVideoMemory", ctypes.c_size_t),
                ("DedicatedSystemMemory", ctypes.c_size_t),
                ("SharedSystemMemory", ctypes.c_size_t),
                ("AdapterLuid", LUID),
                ("Flags", wt.UINT),
            ]

        class DXGI_QUERY_VIDEO_MEMORY_INFO(ctypes.Structure):
            _fields_ = [
                ("Budget", ctypes.c_uint64),
                ("CurrentUsage", ctypes.c_uint64),
                ("AvailableForReservation", ctypes.c_uint64),
                ("CurrentReservation", ctypes.c_uint64),
            ]

        class GUID(ctypes.Structure):
            _fields_ = [
                ("Data1", wt.DWORD),
                ("Data2", wt.WORD),
                ("Data3", wt.WORD),
                ("Data4", ctypes.c_ubyte * 8),
            ]

        IID_IDXGIFactory1 = GUID(
            0x770AAE78, 0xF26F, 0x4DBA, (ctypes.c_ubyte * 8)(0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87)
        )
        IID_IDXGIAdapter3 = GUID(
            0x645967A4, 0x1392, 0x4310, (ctypes.c_ubyte * 8)(0xA7, 0x98, 0x80, 0x53, 0xCE, 0x3E, 0x93, 0xFD)
        )
        vendor_map = {0x10DE: "nvidia", 0x8086: "intel", 0x1002: "amd", 0x1022: "amd", 0x5143: "qualcomm"}

        dxgi = ctypes.windll.dxgi
        factory = ctypes.c_void_p()
        if dxgi.CreateDXGIFactory1(ctypes.byref(IID_IDXGIFactory1), ctypes.byref(factory)) != 0:
            return []

        vtbl = ctypes.cast(ctypes.cast(factory, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
        enum_fn = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, wt.UINT, ctypes.POINTER(ctypes.c_void_p))(vtbl[12])
        rel_f = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(vtbl[2])

        vm_avail_mb = int(psutil.virtual_memory().available // (1024 * 1024))
        found: list[dict[str, Any]] = []
        i = 0
        try:
            while True:
                adapter = ctypes.c_void_p()
                if enum_fn(factory, i, ctypes.byref(adapter)) != 0:
                    break
                i += 1
                avtbl = ctypes.cast(
                    ctypes.cast(adapter, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p)
                )
                qi_a = ctypes.WINFUNCTYPE(
                    ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p)
                )(avtbl[0])
                get_desc = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(DXGI_ADAPTER_DESC1))(
                    avtbl[10]
                )
                rel_a = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(avtbl[2])
                try:
                    desc = DXGI_ADAPTER_DESC1()
                    if get_desc(adapter, ctypes.byref(desc)) != 0:
                        continue
                    # Skip software renderers (DXGI_ADAPTER_FLAG_SOFTWARE = 2)
                    if desc.Flags & 2:
                        continue
                    name = desc.Description.strip()
                    vendor = vendor_map.get(desc.VendorId, "other")
                    ded_mb = int(desc.DedicatedVideoMemory // (1024 * 1024))
                    shared_mb = int(desc.SharedSystemMemory // (1024 * 1024))
                    is_integrated = ded_mb < 1024 and shared_mb > 0

                    # Query live usage via IDXGIAdapter3::QueryVideoMemoryInfo (vtable index 14)
                    used_mb = 0
                    budget_mb = shared_mb if is_integrated else ded_mb
                    adapter3 = ctypes.c_void_p()
                    if qi_a(adapter, ctypes.byref(IID_IDXGIAdapter3), ctypes.byref(adapter3)) == 0 and adapter3.value:
                        a3vtbl = ctypes.cast(
                            ctypes.cast(adapter3, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p)
                        )
                        rel_a3 = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(a3vtbl[2])
                        qmem = ctypes.WINFUNCTYPE(
                            ctypes.c_long,
                            ctypes.c_void_p,
                            wt.UINT,
                            wt.UINT,
                            ctypes.POINTER(DXGI_QUERY_VIDEO_MEMORY_INFO),
                        )(a3vtbl[14])
                        try:
                            # Segment 0 = LOCAL (dedicated), Segment 1 = NON_LOCAL (shared)
                            info_loc = DXGI_QUERY_VIDEO_MEMORY_INFO()
                            info_non = DXGI_QUERY_VIDEO_MEMORY_INFO()
                            qmem(adapter3, 0, 0, ctypes.byref(info_loc))
                            qmem(adapter3, 0, 1, ctypes.byref(info_non))
                            if is_integrated:
                                used_mb = int((info_loc.CurrentUsage + info_non.CurrentUsage) // (1024 * 1024))
                                b_loc = int(info_loc.Budget // (1024 * 1024))
                                b_non = int(info_non.Budget // (1024 * 1024))
                                if b_loc + b_non > 0:
                                    budget_mb = max(b_loc + b_non, min(shared_mb, vm_avail_mb + used_mb))
                            else:
                                used_mb = int(info_loc.CurrentUsage // (1024 * 1024))
                                if info_loc.Budget > 0:
                                    budget_mb = max(ded_mb, int(info_loc.Budget // (1024 * 1024)))
                        finally:
                            rel_a3(adapter3)

                    total_eff = budget_mb if is_integrated else ded_mb
                    free_eff = max(0, min(total_eff - used_mb, vm_avail_mb)) if is_integrated else max(0, total_eff - used_mb)
                    backends = (
                        ["vulkan", "directml", "openvino", "onnxruntime-dml"]
                        if vendor == "intel"
                        else (["cuda", "vulkan", "directml"] if vendor == "nvidia" else ["vulkan", "directml", "rocm"])
                    )
                    found.append(
                        {
                            "index": len(found),
                            "vendor": vendor,
                            "name": name,
                            "gpu_type": "integrated" if is_integrated else "discrete",
                            "vram_total_mb": total_eff,
                            "vram_used_mb": used_mb,
                            "vram_free_mb": free_eff,
                            "dedicated_vram_mb": ded_mb,
                            "shared_vram_mb": shared_mb,
                            "utilization_pct": None,
                            "temperature_c": None,
                            "driver_version": None,
                            "compute_capability": "vulkan/directml" if vendor != "nvidia" else None,
                            "cuda_arch": None,
                            "supported_backends": backends,
                        }
                    )
                finally:
                    rel_a(adapter)
        finally:
            rel_f(factory)
        return found
    except Exception:
        return []


def detect_gpus() -> list[dict[str, Any]]:
    """Detect all hardware GPUs (discrete + integrated) without dropping secondary adapters."""
    nv_gpus = detect_nvidia_gpus()
    for g in nv_gpus:
        g.setdefault("gpu_type", "discrete")
        g.setdefault("dedicated_vram_mb", g["vram_total_mb"])
        g.setdefault("shared_vram_mb", 0)
        g.setdefault("supported_backends", ["cuda", "vulkan", "directml"])

    if sys.platform == "win32":
        dxgi_gpus = _detect_windows_dxgi_gpus()
        if dxgi_gpus:
            merged: list[dict[str, Any]] = []
            nv_by_name = {g["name"].lower(): g for g in nv_gpus}
            used_nv: set[str] = set()
            for dg in dxgi_gpus:
                key = dg["name"].lower()
                if dg["vendor"] == "nvidia" and key in nv_by_name:
                    nv = dict(nv_by_name[key])
                    nv["shared_vram_mb"] = dg.get("shared_vram_mb", 0)
                    merged.append(nv)
                    used_nv.add(key)
                else:
                    merged.append(dg)
            for key, nv in nv_by_name.items():
                if key not in used_nv:
                    merged.append(nv)
            # Sort discrete GPUs first, then integrated, and assign sequential display indices
            merged.sort(key=lambda g: (0 if g.get("gpu_type") == "discrete" else 1, -g.get("dedicated_vram_mb", 0)))
            for idx, g in enumerate(merged):
                g["index"] = idx
            return merged

    if nv_gpus:
        return nv_gpus
    rocm = detect_rocm_gpus()
    if rocm:
        return rocm
    return detect_apple_silicon_gpu()


def _safe_int(val: str) -> int | None:
    try:
        return int(float(val))
    except Exception:
        return None


def _classify_process(name: str, cmdline: str) -> tuple[str, str | None, str | None]:
    """Identify known local model runners and sibling Roshi MCPs from process info."""
    nl = (name or "").lower()
    cl = (cmdline or "").lower()
    combined = f"{nl} {cl}"

    if nl in ("dwm.exe", "explorer.exe", "chrome.exe", "msedge.exe", "firefox.exe", "code.exe", "shellexperiencehost.exe"):
        return ("desktop_gpu_process", None, "desktop")
    if "ollama" in combined:
        return ("ollama", "http://127.0.0.1:11434", "ollama")
    if "llama-server" in combined or "llama_server" in combined or "llama.cpp" in combined:
        return ("llama.cpp", _extract_port_url(cmdline, 8080), "llama.cpp")
    if "nemo-speech" in combined or "diarization_mcp" in combined:
        return ("nemo-speech.cpp", None, "roshi-transcription-mcp")
    if "speech_mcp" in combined or "roshi-speech-mcp" in combined or "qwen3-tts" in combined:
        return ("roshi-speech-mcp", "https://roshi.speech.local", "roshi-speech-mcp")
    if "whisper-server" in combined or "whisper-cli" in combined or "whisper.cpp" in combined:
        return ("whisper.cpp", _extract_port_url(cmdline, 8081), "whisper.cpp")
    if "comfyui" in combined or "main.py" in cl and "comfy" in cl:
        return ("comfyui", _extract_port_url(cmdline, 8188), "comfyui")
    if "sd-server" in combined or "stable-diffusion.cpp" in combined:
        return ("stable-diffusion.cpp", _extract_port_url(cmdline, 8082), "stable-diffusion.cpp")
    if "vllm" in combined:
        return ("vllm", _extract_port_url(cmdline, 8000), "vllm")
    if "sglang" in combined:
        return ("sglang", _extract_port_url(cmdline, 30000), "sglang")
    if "lm studio" in combined or "lmstudio" in combined or "lms" in nl:
        return ("lmstudio", "http://127.0.0.1:1234", "lmstudio")
    if "onnx" in combined or "transformers" in combined or "diffusers" in combined:
        return ("python_ml_worker", None, "external_python")
    if "python" in nl:
        return ("python_gpu_process", None, "external_python")
    return ("external_gpu_process", None, "external")


def _extract_port_url(cmdline: str, default_port: int) -> str | None:
    tokens = (cmdline or "").split()
    for i, tok in enumerate(tokens):
        if tok in ("--port", "-p") and i + 1 < len(tokens):
            p = _safe_int(tokens[i + 1])
            if p and 1 <= p <= 65535:
                return f"http://127.0.0.1:{p}"
        if tok.startswith("--port="):
            p = _safe_int(tok.split("=", 1)[1])
            if p and 1 <= p <= 65535:
                return f"http://127.0.0.1:{p}"
    return f"http://127.0.0.1:{default_port}"


def detect_gpu_and_model_processes(managed_pids: set[int] | None = None) -> list[dict[str, Any]]:
    """Detect active GPU compute processes (via nvidia-smi) + known model runners via psutil."""
    managed = managed_pids or set()
    by_pid: dict[int, dict[str, Any]] = {}

    # 1. NVIDIA compute apps (exact VRAM per PID when exposed by driver)
    if shutil.which("nvidia-smi"):
        rc, out = _run_quiet(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ]
        )
        if rc == 0 and out:
            for line in out.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 3:
                    continue
                pid = _safe_int(parts[0])
                if not pid or pid in managed:
                    continue
                vram_mb = _safe_int(parts[2]) or 0
                by_pid[pid] = {
                    "pid": pid,
                    "process_name": Path(parts[1]).name if parts[1] else "unknown",
                    "vram_mb": vram_mb,
                    "ram_mb": 0,
                    "gpu_index": 0,
                    "cmdline": "",
                    "detected_kind": "external_gpu_process",
                    "endpoint_url": None,
                    "owner_hint": None,
                    "metadata": {"source": "nvidia-smi"},
                }

    # 2. Enrich known PIDs and also discover known model server processes even on CPU/Windows WDDM
    known_markers = (
        "ollama",
        "llama-server",
        "llama_server",
        "nemo-speech",
        "whisper-server",
        "sd-server",
        "comfyui",
        "vllm",
        "sglang",
        "lm studio",
        "speech_mcp",
    )
    for proc in psutil.process_iter(["pid", "name", "cmdline", "memory_info"]):
        try:
            pid = proc.info["pid"]
            if pid in managed:
                continue
            name = proc.info.get("name") or ""
            cmdline_list = proc.info.get("cmdline") or []
            cmdline = " ".join(cmdline_list)
            mem_info = proc.info.get("memory_info")
            ram_mb = int(mem_info.rss // (1024 * 1024)) if mem_info else 0

            if pid in by_pid:
                kind, url, owner = _classify_process(name, cmdline)
                by_pid[pid]["process_name"] = name or by_pid[pid]["process_name"]
                by_pid[pid]["cmdline"] = cmdline[:500]
                by_pid[pid]["ram_mb"] = ram_mb
                by_pid[pid]["detected_kind"] = kind
                by_pid[pid]["endpoint_url"] = url
                by_pid[pid]["owner_hint"] = owner
                continue

            combined = f"{name} {cmdline}".lower()
            if any(m in combined for m in known_markers):
                # Ignore ourselves
                if "model_manager_mcp" in combined:
                    continue
                kind, url, owner = _classify_process(name, cmdline)
                by_pid[pid] = {
                    "pid": pid,
                    "process_name": name,
                    "vram_mb": 0,
                    "ram_mb": ram_mb,
                    "gpu_index": None,
                    "cmdline": cmdline[:500],
                    "detected_kind": kind,
                    "endpoint_url": url,
                    "owner_hint": owner,
                    "metadata": {"source": "psutil"},
                }
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue

    results = list(by_pid.values())
    results.sort(key=lambda x: (-x["vram_mb"], -x["ram_mb"], x["pid"]))
    return results


def get_system_telemetry(vault_dir: Path | None = None, managed_pids: set[int] | None = None) -> dict[str, Any]:
    """Return complete live hardware + memory + toolchain + external GPU snapshot."""
    gpus = detect_gpus()
    vm = psutil.virtual_memory()
    disk_target = vault_dir if (vault_dir and vault_dir.exists()) else Path.home()
    du = shutil.disk_usage(disk_target)

    discrete_gpus = [g for g in gpus if g.get("gpu_type", "discrete") == "discrete"]
    primary_pool = discrete_gpus if discrete_gpus else gpus
    total_vram_mb = sum(g["vram_total_mb"] for g in primary_pool)
    used_vram_mb = sum(g["vram_used_mb"] for g in primary_pool)
    free_vram_mb = sum(g["vram_free_mb"] for g in primary_pool)

    external = detect_gpu_and_model_processes(managed_pids=managed_pids)

    toolchains = {
        "python": sys.executable,
        "python_version": platform.python_version(),
        "uv": shutil.which("uv"),
        "git": shutil.which("git"),
        "cmake": shutil.which("cmake"),
        "nvcc": shutil.which("nvcc"),
        "ninja": shutil.which("ninja"),
        "ffmpeg": shutil.which("ffmpeg"),
        "winget": shutil.which("winget") if sys.platform == "win32" else None,
        "nvidia_smi": shutil.which("nvidia-smi"),
    }

    return {
        "os": platform.system(),
        "os_version": platform.version(),
        "arch": platform.machine(),
        "cpu_cores_logical": psutil.cpu_count(logical=True),
        "cpu_cores_physical": psutil.cpu_count(logical=False),
        "ram_total_mb": int(vm.total // (1024 * 1024)),
        "ram_used_mb": int(vm.used // (1024 * 1024)),
        "ram_free_mb": int(vm.available // (1024 * 1024)),
        "ram_used_pct": round(vm.percent, 1),
        "disk_path": str(disk_target),
        "disk_total_gb": round(du.total / (1024**3), 2),
        "disk_free_gb": round(du.free / (1024**3), 2),
        "gpu_count": len(gpus),
        "gpus": gpus,
        "vram_total_mb": total_vram_mb,
        "vram_used_mb": used_vram_mb,
        "vram_free_mb": free_vram_mb,
        "external_processes": external,
        "toolchains": toolchains,
    }
