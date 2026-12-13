"""Hardware, GPU VRAM, RAM, disk, toolchain, and external GPU/model process discovery."""

from __future__ import annotations

import platform
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import psutil

# ------------------------------------------------------------------
# Fast pure-Python Windows PDH collector (~2 ms) matching Task Manager
# ------------------------------------------------------------------
_PDH_LOCK = threading.Lock()
_PDH_STATE: dict[str, Any] = {"initialized": False, "ok": False}
_NPU_CACHE: list[dict[str, Any]] | None = None
_CPU_NAME_CACHE: str | None = None
_TOOLCHAINS_CACHE: tuple[float, dict[str, Any]] | None = None
_NVIDIA_GPU_CACHE: tuple[float, list[dict[str, Any]]] | None = None
_NVIDIA_APPS_CACHE: tuple[float, list[dict[str, Any]]] | None = None
_CACHE_LOCK = threading.Lock()


def invalidate_hardware_caches() -> None:
    """Clear short-lived GPU/process caches immediately after stopping processes or unloading VRAM."""
    global _NVIDIA_GPU_CACHE, _NVIDIA_APPS_CACHE
    with _CACHE_LOCK:
        _NVIDIA_GPU_CACHE = None
        _NVIDIA_APPS_CACHE = None
psutil.cpu_percent(interval=None)  # prime CPU counter at import so first reading is live


def _detect_cpu_name() -> str:
    global _CPU_NAME_CACHE
    if _CPU_NAME_CACHE is not None:
        return _CPU_NAME_CACHE
    name = platform.processor() or ""
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                val, _ = winreg.QueryValueEx(k, "ProcessorNameString")
                if isinstance(val, str) and val.strip():
                    name = val.strip()
        except Exception:
            pass
    _CPU_NAME_CACHE = name or f"{platform.machine()} Processor"
    return _CPU_NAME_CACHE


def _read_windows_pdh_gpu_metrics() -> dict[str, Any]:
    """Read live system-wide GPU dedicated/shared memory, utilization %, and per-PID VRAM via Windows PDH."""
    if sys.platform != "win32":
        return {"ded_mb": {}, "shr_mb": {}, "util_pct": {}, "pid_vram_mb": {}}
    with _PDH_LOCK:
        try:
            import ctypes
            import ctypes.wintypes as wt

            PDH_FMT_DOUBLE = 0x00000200
            PDH_MORE_DATA = 0x800007D2

            class PDH_FMT_COUNTERVALUE(ctypes.Structure):
                _fields_ = [("CStatus", wt.DWORD), ("doubleValue", ctypes.c_double)]

            class PDH_FMT_COUNTERVALUE_ITEM_W(ctypes.Structure):
                _fields_ = [("szName", wt.LPWSTR), ("FmtValue", PDH_FMT_COUNTERVALUE)]

            pdh = ctypes.windll.pdh
            if not _PDH_STATE["initialized"]:
                _PDH_STATE["initialized"] = True
                hq = wt.HANDLE()
                if pdh.PdhOpenQueryW(None, 0, ctypes.byref(hq)) != 0:
                    return {"ded_mb": {}, "shr_mb": {}, "util_pct": {}, "pid_vram_mb": {}}
                c_ded, c_shr, c_eng, c_pded, c_pshr = (
                    wt.HANDLE(),
                    wt.HANDLE(),
                    wt.HANDLE(),
                    wt.HANDLE(),
                    wt.HANDLE(),
                )
                pdh.PdhAddEnglishCounterW(hq, r"\GPU Adapter Memory(*)\Dedicated Usage", 0, ctypes.byref(c_ded))
                pdh.PdhAddEnglishCounterW(hq, r"\GPU Adapter Memory(*)\Shared Usage", 0, ctypes.byref(c_shr))
                pdh.PdhAddEnglishCounterW(hq, r"\GPU Engine(*)\Utilization Percentage", 0, ctypes.byref(c_eng))
                pdh.PdhAddEnglishCounterW(hq, r"\GPU Process Memory(*)\Dedicated Usage", 0, ctypes.byref(c_pded))
                pdh.PdhAddEnglishCounterW(hq, r"\GPU Process Memory(*)\Shared Usage", 0, ctypes.byref(c_pshr))
                pdh.PdhCollectQueryData(hq)
                time.sleep(0.15)
                _PDH_STATE.update(
                    {
                        "ok": True,
                        "hq": hq,
                        "c_ded": c_ded,
                        "c_shr": c_shr,
                        "c_eng": c_eng,
                        "c_pded": c_pded,
                        "c_pshr": c_pshr,
                    }
                )

            if not _PDH_STATE.get("ok"):
                return {
                    "ded_mb": {},
                    "shr_mb": {},
                    "util_pct": {},
                    "pid_vram_mb": {},
                    "pid_shared_mb": {},
                    "pid_util_pct": {},
                    "pid_gpu_luid": {},
                }

            hq = _PDH_STATE["hq"]
            pdh.PdhCollectQueryData(hq)

            def read_arr(hc: Any) -> list[tuple[str, float]]:
                buf_size = wt.DWORD(0)
                item_cnt = wt.DWORD(0)
                st = pdh.PdhGetFormattedCounterArrayW(
                    hc, PDH_FMT_DOUBLE, ctypes.byref(buf_size), ctypes.byref(item_cnt), None
                )
                if (st & 0xFFFFFFFF) != PDH_MORE_DATA or buf_size.value == 0:
                    return []
                buf = ctypes.create_string_buffer(buf_size.value)
                st = pdh.PdhGetFormattedCounterArrayW(
                    hc, PDH_FMT_DOUBLE, ctypes.byref(buf_size), ctypes.byref(item_cnt), buf
                )
                if st != 0:
                    return []
                arr = ctypes.cast(buf, ctypes.POINTER(PDH_FMT_COUNTERVALUE_ITEM_W))
                return [(arr[i].szName or "", float(arr[i].FmtValue.doubleValue)) for i in range(item_cnt.value)]

            ded_mb: dict[str, int] = {}
            for name, val in read_arr(_PDH_STATE["c_ded"]):
                if val >= 0:
                    ded_mb[name.lower()] = int(round(val / (1024 * 1024)))

            shr_mb: dict[str, int] = {}
            for name, val in read_arr(_PDH_STATE["c_shr"]):
                if val >= 0:
                    shr_mb[name.lower()] = int(round(val / (1024 * 1024)))

            # Task Manager calculates adapter GPU utilization as the max across engine types (3D, Compute, Copy, Decode, Encode)
            eng_sum: dict[tuple[str, str], float] = {}
            pid_eng_sum: dict[tuple[int, str], float] = {}
            pid_luid_weight: dict[tuple[int, str], float] = {}
            for name, val in read_arr(_PDH_STATE["c_eng"]):
                if val <= 0:
                    continue
                ml = re.search(r"(luid_0x[0-9a-f]+_0x[0-9a-f]+_phys_\d+)", name, re.I)
                me = re.search(r"engtype_(.+)$", name, re.I)
                mp = re.search(r"pid_(\d+)_", name, re.I)
                if ml and me:
                    luid = ml.group(1).lower()
                    etype = me.group(1).lower()
                    key = (luid, etype)
                    eng_sum[key] = eng_sum.get(key, 0.0) + val
                    if mp:
                        pid = int(mp.group(1))
                        pid_eng_sum[(pid, etype)] = pid_eng_sum.get((pid, etype), 0.0) + val
                        pid_luid_weight[(pid, luid)] = pid_luid_weight.get((pid, luid), 0.0) + val * 100.0
            util_pct: dict[str, int] = {}
            for (luid, _et), val in eng_sum.items():
                util_pct[luid] = max(util_pct.get(luid, 0), int(round(min(100.0, val))))
            pid_util_pct: dict[int, float] = {}
            for (pid, _et), val in pid_eng_sum.items():
                pid_util_pct[pid] = round(max(pid_util_pct.get(pid, 0.0), min(100.0, val)), 1)

            pid_vram_mb: dict[int, int] = {}
            for name, val in read_arr(_PDH_STATE["c_pded"]):
                if val <= 0:
                    continue
                mp = re.search(r"pid_(\d+)_", name, re.I)
                ml = re.search(r"(luid_0x[0-9a-f]+_0x[0-9a-f]+_phys_\d+)", name, re.I)
                if mp:
                    pid = int(mp.group(1))
                    mb = int(round(val / (1024 * 1024)))
                    pid_vram_mb[pid] = pid_vram_mb.get(pid, 0) + mb
                    if ml and mb > 0:
                        luid = ml.group(1).lower()
                        pid_luid_weight[(pid, luid)] = pid_luid_weight.get((pid, luid), 0.0) + mb * 10.0

            pid_shared_mb: dict[int, int] = {}
            for name, val in read_arr(_PDH_STATE["c_pshr"]):
                if val <= 0:
                    continue
                mp = re.search(r"pid_(\d+)_", name, re.I)
                ml = re.search(r"(luid_0x[0-9a-f]+_0x[0-9a-f]+_phys_\d+)", name, re.I)
                if mp:
                    pid = int(mp.group(1))
                    mb = int(round(val / (1024 * 1024)))
                    pid_shared_mb[pid] = pid_shared_mb.get(pid, 0) + mb
                    if ml and mb > 0:
                        luid = ml.group(1).lower()
                        pid_luid_weight[(pid, luid)] = pid_luid_weight.get((pid, luid), 0.0) + mb

            pid_gpu_luid: dict[int, str] = {}
            best_w: dict[int, float] = {}
            for (pid, luid), w in pid_luid_weight.items():
                if w > best_w.get(pid, -1.0):
                    best_w[pid] = w
                    pid_gpu_luid[pid] = luid

            return {
                "ded_mb": ded_mb,
                "shr_mb": shr_mb,
                "util_pct": util_pct,
                "pid_vram_mb": pid_vram_mb,
                "pid_shared_mb": pid_shared_mb,
                "pid_util_pct": pid_util_pct,
                "pid_gpu_luid": pid_gpu_luid,
            }
        except Exception:
            return {
                "ded_mb": {},
                "shr_mb": {},
                "util_pct": {},
                "pid_vram_mb": {},
                "pid_shared_mb": {},
                "pid_util_pct": {},
                "pid_gpu_luid": {},
            }


_NPU_PROBE_STARTED = False


def _probe_npus_background() -> None:
    global _NPU_CACHE
    found: list[dict[str, Any]] = []
    if sys.platform == "win32":
        rc, out = _run_quiet(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "Get-CimInstance Win32_PnPEntity -Filter \"Name LIKE '%AI Boost%' OR Name LIKE '%Neural Processing%' OR Name LIKE '%NPU Compute%' OR Name LIKE '%AMD IPU%'\" -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Name",
            ],
            timeout=6.0,
        )
        if rc == 0 and out:
            for idx, line in enumerate(ln.strip() for ln in out.splitlines() if ln.strip()):
                found.append(
                    {
                        "index": idx,
                        "name": line,
                        "vendor": "intel" if "intel" in line.lower() else ("amd" if "amd" in line.lower() else "other"),
                        "supported_backends": ["openvino", "onnxruntime-openvino", "directml"],
                    }
                )
    _NPU_CACHE = found


def detect_npus() -> list[dict[str, Any]]:
    """Detect local AI NPUs (Intel AI Boost, AMD XDNA/IPU, Qualcomm Hexagon) — cached asynchronously."""
    global _NPU_PROBE_STARTED
    if _NPU_CACHE is not None:
        return list(_NPU_CACHE)
    if sys.platform == "win32":
        with _CACHE_LOCK:
            if not _NPU_PROBE_STARTED:
                _NPU_PROBE_STARTED = True
                threading.Thread(target=_probe_npus_background, daemon=True, name="mm-npu-probe").start()
        return []
    return []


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


def detect_nvidia_gpus(ttl_sec: float = 10.0) -> list[dict[str, Any]]:
    global _NVIDIA_GPU_CACHE
    now = time.monotonic()
    with _CACHE_LOCK:
        if _NVIDIA_GPU_CACHE is not None and (now - _NVIDIA_GPU_CACHE[0]) < ttl_sec:
            return [dict(g) for g in _NVIDIA_GPU_CACHE[1]]
    if not shutil.which("nvidia-smi"):
        with _CACHE_LOCK:
            _NVIDIA_GPU_CACHE = (now, [])
        return []
    rc, out = _run_quiet(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu,driver_version,compute_cap",
            "--format=csv,noheader,nounits",
        ]
    )
    if rc != 0 or not out:
        with _CACHE_LOCK:
            _NVIDIA_GPU_CACHE = (now, [])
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
    with _CACHE_LOCK:
        _NVIDIA_GPU_CACHE = (now, [dict(g) for g in gpus])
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


def _detect_windows_dxgi_gpus(pdh_metrics: dict[str, Any] | None = None) -> list[dict[str, Any]]:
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
        pdh_metrics = pdh_metrics if pdh_metrics is not None else _read_windows_pdh_gpu_metrics()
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

                    # Exact LUID key matching Windows PDH & Task Manager
                    hi = desc.AdapterLuid.HighPart & 0xFFFFFFFF
                    lo = desc.AdapterLuid.LowPart & 0xFFFFFFFF
                    luid_key = f"luid_0x{hi:08x}_0x{lo:08x}_phys_0"

                    pdh_ded_used = pdh_metrics["ded_mb"].get(luid_key, 0)
                    pdh_shr_used = pdh_metrics["shr_mb"].get(luid_key, 0)
                    pdh_util = pdh_metrics["util_pct"].get(luid_key, 0)

                    total_eff = shared_mb if is_integrated else ded_mb
                    used_eff = (pdh_shr_used + pdh_ded_used) if is_integrated else pdh_ded_used
                    free_eff = (
                        max(0, min(total_eff - used_eff, vm_avail_mb))
                        if is_integrated
                        else max(0, total_eff - used_eff)
                    )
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
                            "luid": luid_key,
                            "gpu_type": "integrated" if is_integrated else "discrete",
                            "vram_total_mb": total_eff,
                            "vram_used_mb": used_eff,
                            "vram_free_mb": free_eff,
                            "dedicated_vram_mb": ded_mb,
                            "dedicated_used_mb": pdh_ded_used,
                            "shared_vram_mb": shared_mb,
                            "shared_used_mb": pdh_shr_used,
                            "utilization_pct": pdh_util,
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


def detect_gpus(pdh_metrics: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Detect all hardware GPUs (discrete + integrated) without dropping secondary adapters."""
    nv_gpus = detect_nvidia_gpus()
    for g in nv_gpus:
        g.setdefault("gpu_type", "discrete")
        g.setdefault("dedicated_vram_mb", g["vram_total_mb"])
        g.setdefault("shared_vram_mb", 0)
        g.setdefault("supported_backends", ["cuda", "vulkan", "directml"])

    if sys.platform == "win32":
        dxgi_gpus = _detect_windows_dxgi_gpus(pdh_metrics=pdh_metrics)
        if dxgi_gpus:
            merged: list[dict[str, Any]] = []
            nv_by_name = {g["name"].lower(): g for g in nv_gpus}
            used_nv: set[str] = set()
            for dg in dxgi_gpus:
                key = dg["name"].lower()
                if dg["vendor"] == "nvidia" and key in nv_by_name:
                    nv = dict(nv_by_name[key])
                    nv["luid"] = dg.get("luid")
                    nv["shared_vram_mb"] = dg.get("shared_vram_mb", 0)
                    nv["shared_used_mb"] = dg.get("shared_used_mb", 0)
                    nv["dedicated_used_mb"] = dg.get("dedicated_used_mb") or nv["vram_used_mb"]
                    # Prefer Task Manager PDH utilization when available so it matches Windows Task Manager
                    if dg.get("utilization_pct") is not None:
                        nv["utilization_pct"] = max(int(nv.get("utilization_pct") or 0), int(dg["utilization_pct"]))
                    merged.append(nv)
                    used_nv.add(key)
                else:
                    merged.append(dg)
            for key, nv in nv_by_name.items():
                if key not in used_nv:
                    merged.append(nv)
            # Keep Windows DXGI / Task Manager order (GPU 0, GPU 1, ...) so indices match Task Manager 1:1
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
        return ("roshi-speech-mcp", "http://127.0.0.1:8765", "roshi-speech-mcp")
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


def _query_nvidia_compute_apps(ttl_sec: float = 8.0) -> list[dict[str, Any]]:
    global _NVIDIA_APPS_CACHE
    now = time.monotonic()
    with _CACHE_LOCK:
        if _NVIDIA_APPS_CACHE is not None and (now - _NVIDIA_APPS_CACHE[0]) < ttl_sec:
            return [dict(a) for a in _NVIDIA_APPS_CACHE[1]]
    rows: list[dict[str, Any]] = []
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
                if not pid:
                    continue
                rows.append(
                    {
                        "pid": pid,
                        "process_name": Path(parts[1]).name if parts[1] else "unknown",
                        "vram_mb": _safe_int(parts[2]) or 0,
                    }
                )
    with _CACHE_LOCK:
        _NVIDIA_APPS_CACHE = (now, [dict(a) for a in rows])
    return rows


def detect_gpu_and_model_processes(
    managed_pids: set[int] | None = None,
    gpus: list[dict[str, Any]] | None = None,
    pdh_data: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Detect active GPU compute processes (via nvidia-smi + Windows PDH) + known model runners via psutil."""
    managed = managed_pids or set()
    by_pid: dict[int, dict[str, Any]] = {}
    gpu_by_luid = {str(g.get("luid", "")).lower(): g for g in (gpus or []) if g.get("luid")}

    # 1. NVIDIA compute apps (cached briefly; Windows PDH provides ~2ms real-time VRAM & util)
    for app in _query_nvidia_compute_apps():
        pid = int(app["pid"])
        if pid in managed or not psutil.pid_exists(pid):
            continue
        by_pid[pid] = {
            "pid": pid,
            "process_name": app["process_name"],
            "vram_mb": int(app["vram_mb"]),
            "shared_gpu_mb": 0,
            "gpu_util_pct": 0.0,
            "ram_mb": 0,
            "gpu_index": None,
            "gpu_name": None,
            "cmdline": "",
            "detected_kind": "external_gpu_process",
            "endpoint_url": None,
            "owner_hint": None,
            "metadata": {"source": "nvidia-smi"},
        }

    # 2. Enrich with Windows PDH per-process dedicated/shared VRAM, live GPU util %, and exact GPU assignment
    if pdh_data is None:
        pdh_data = _read_windows_pdh_gpu_metrics() if sys.platform == "win32" else {}
    pdh_pid_vram = pdh_data.get("pid_vram_mb", {})
    pdh_pid_shared = pdh_data.get("pid_shared_mb", {})
    pdh_pid_util = pdh_data.get("pid_util_pct", {})
    pdh_pid_luid = pdh_data.get("pid_gpu_luid", {})

    all_pdh_pids = set(pdh_pid_vram.keys()) | set(pdh_pid_util.keys()) | {p for p, mb in pdh_pid_shared.items() if mb >= 32}
    for pid in all_pdh_pids:
        if pid in managed:
            continue
        vmb = int(pdh_pid_vram.get(pid, 0))
        smb = int(pdh_pid_shared.get(pid, 0))
        upct = float(pdh_pid_util.get(pid, 0.0))
        luid = pdh_pid_luid.get(pid, "")
        gpu_info = gpu_by_luid.get(luid)
        g_idx = gpu_info["index"] if gpu_info else None
        g_name = gpu_info["name"] if gpu_info else None

        if pid in by_pid:
            if int(by_pid[pid].get("vram_mb") or 0) == 0:
                by_pid[pid]["vram_mb"] = vmb
            by_pid[pid]["shared_gpu_mb"] = smb
            by_pid[pid]["gpu_util_pct"] = upct
            if g_idx is not None:
                by_pid[pid]["gpu_index"] = g_idx
                by_pid[pid]["gpu_name"] = g_name
        elif vmb > 0 or upct >= 0.5 or smb >= 64:
            by_pid[pid] = {
                "pid": pid,
                "process_name": "unknown",
                "vram_mb": vmb,
                "shared_gpu_mb": smb,
                "gpu_util_pct": upct,
                "ram_mb": 0,
                "gpu_index": g_idx,
                "gpu_name": g_name,
                "cmdline": "",
                "detected_kind": "external_gpu_process",
                "endpoint_url": None,
                "owner_hint": None,
                "metadata": {"source": "windows-pdh"},
            }

    # 3. Enrich known GPU PIDs and discover local model servers WITHOUT reading cmdline of every OS process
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
    cmdline_probe_names = (
        "python",
        "ollama",
        "llama",
        "whisper",
        "sd-server",
        "comfy",
        "vllm",
        "sglang",
        "lm studio",
        "lmstudio",
        "nemo",
        "arcane",
        "kobold",
        "speech",
    )
    for proc in psutil.process_iter(["pid", "name"]):
        try:
            pid = proc.info["pid"]
            if pid in managed:
                continue
            name = proc.info.get("name") or ""
            name_low = name.lower()
            in_gpu = pid in by_pid
            should_probe_cmd = in_gpu or any(tok in name_low for tok in cmdline_probe_names)
            if not should_probe_cmd:
                continue

            try:
                cmdline_list = proc.cmdline() or []
            except (psutil.AccessDenied, psutil.NoSuchProcess, psutil.ZombieProcess):
                cmdline_list = []
            cmdline = " ".join(cmdline_list)
            try:
                mem_info = proc.memory_info()
                ram_mb = int(mem_info.rss // (1024 * 1024)) if mem_info else 0
            except (psutil.AccessDenied, psutil.NoSuchProcess, psutil.ZombieProcess):
                ram_mb = 0

            if in_gpu:
                kind, url, owner = _classify_process(name, cmdline)
                by_pid[pid]["process_name"] = name or by_pid[pid]["process_name"]
                by_pid[pid]["cmdline"] = cmdline[:500]
                by_pid[pid]["ram_mb"] = ram_mb
                by_pid[pid]["detected_kind"] = kind
                by_pid[pid]["endpoint_url"] = url
                by_pid[pid]["owner_hint"] = owner
                by_pid[pid]["is_ai_model_process"] = kind not in ("desktop_gpu_process", "external_gpu_process")
                continue

            combined = f"{name} {cmdline}".lower()
            if any(m in combined for m in known_markers):
                if "model_manager_mcp" in combined:
                    continue
                kind, url, owner = _classify_process(name, cmdline)
                by_pid[pid] = {
                    "pid": pid,
                    "process_name": name,
                    "vram_mb": int(pdh_pid_vram.get(pid, 0)),
                    "shared_gpu_mb": int(pdh_pid_shared.get(pid, 0)),
                    "gpu_util_pct": float(pdh_pid_util.get(pid, 0.0)),
                    "ram_mb": ram_mb,
                    "gpu_index": None,
                    "gpu_name": None,
                    "cmdline": cmdline[:500],
                    "detected_kind": kind,
                    "endpoint_url": url,
                    "owner_hint": owner,
                    "is_ai_model_process": True,
                    "metadata": {"source": "psutil"},
                }
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue

    # Ensure every entry has clean defaults
    for item in by_pid.values():
        item.setdefault("shared_gpu_mb", 0)
        item.setdefault("gpu_util_pct", 0.0)
        item.setdefault("gpu_name", None)
        item.setdefault("is_ai_model_process", item.get("detected_kind") not in ("desktop_gpu_process", "external_gpu_process"))

    results = list(by_pid.values())
    results.sort(key=lambda x: (-float(x["gpu_util_pct"]), -int(x["vram_mb"]), -int(x["shared_gpu_mb"]), -int(x["ram_mb"]), x["pid"]))
    return results


def discover_live_external_models(external_processes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Probe live local model runtimes (Ollama /api/ps, LM Studio, standalone llama/whisper/python workers) for loaded models."""
    import httpx

    loaded: list[dict[str, Any]] = []
    seen: set[str] = set()

    # 1. Ollama /api/ps — only probe if an ollama process was detected (avoids 1-2s closed-port TCP stall on Windows)
    has_ollama = any(
        (p.get("detected_kind") == "ollama") or ("ollama" in str(p.get("process_name") or "").lower())
        for p in external_processes
    )
    if has_ollama:
        try:
            with httpx.Client(trust_env=False, timeout=0.6) as hc:
                r = hc.get("http://127.0.0.1:11434/api/ps")
                if r.status_code == 200:
                    for m in r.json().get("models", []):
                        name = str(m.get("name") or m.get("model") or "")
                        if not name:
                            continue
                        size_vram = int(m.get("size_vram") or 0)
                        size_tot = int(m.get("size") or 0)
                        vram_mb = size_vram // (1024 * 1024)
                        ram_mb = max(0, (size_tot - size_vram) // (1024 * 1024))
                        gpu_pct = int(round((size_vram / size_tot) * 100)) if size_tot > 0 else 0
                        details = m.get("details") or {}
                        loaded.append(
                            {
                                "model_name": name,
                                "runner_id": "ollama",
                                "source": "ollama_live_ps",
                                "endpoint_url": "http://127.0.0.1:11434",
                                "vram_mb": vram_mb,
                                "ram_mb": ram_mb,
                                "processor": f"{gpu_pct}% GPU" if gpu_pct > 0 else "CPU",
                                "quantization": details.get("quantization_level"),
                                "parameter_size": details.get("parameter_size"),
                                "expires_at": m.get("expires_at"),
                                "status": "loaded (external)",
                            }
                        )
                        seen.add(f"ollama:{name.lower()}")
        except Exception:
            pass

    # 2. Extract model arguments from running standalone local AI processes (llama-server, whisper, python CUDA workers, etc.)
    for p in external_processes:
        kind = p.get("detected_kind", "")
        if kind in ("desktop_gpu_process", "external_gpu_process", "ollama"):
            continue
        cmd = p.get("cmdline") or ""
        model_label = None
        m_flag = re.search(r"(?:--model|-m)\s+([^\s]+)", cmd)
        if m_flag:
            model_label = Path(m_flag.group(1).strip("\"'")).name
        elif "whisper.load_model" in cmd.lower():
            model_label = "Whisper CUDA (Python)"
        elif "qwen3-tts" in cmd.lower() or "speech_mcp" in cmd.lower():
            model_label = "Roshi Speech Engine (Kokoro / Qwen3-TTS)"
        elif "comfyui" in kind:
            model_label = "ComfyUI Active Server"
        if model_label:
            key = f"{kind}:{model_label.lower()}:{p.get('pid')}"
            if key not in seen:
                seen.add(key)
                loaded.append(
                    {
                        "model_name": model_label,
                        "runner_id": kind,
                        "source": "process_cmdline",
                        "pid": p.get("pid"),
                        "endpoint_url": p.get("endpoint_url"),
                        "vram_mb": int(p.get("vram_mb") or 0),
                        "ram_mb": int(p.get("ram_mb") or 0),
                        "gpu_util_pct": float(p.get("gpu_util_pct") or 0.0),
                        "gpu_name": p.get("gpu_name"),
                        "processor": p.get("gpu_name") or ("GPU" if int(p.get("vram_mb") or 0) > 0 else "CPU/Idle"),
                        "status": "running (external)",
                    }
                )
    return loaded


def _detect_toolchains(ttl_sec: float = 300.0) -> dict[str, Any]:
    global _TOOLCHAINS_CACHE
    now = time.monotonic()
    with _CACHE_LOCK:
        if _TOOLCHAINS_CACHE is not None and (now - _TOOLCHAINS_CACHE[0]) < ttl_sec:
            return dict(_TOOLCHAINS_CACHE[1])
    tc = {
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
    with _CACHE_LOCK:
        _TOOLCHAINS_CACHE = (now, dict(tc))
    return tc


def get_system_telemetry(vault_dir: Path | None = None, managed_pids: set[int] | None = None) -> dict[str, Any]:
    """Return complete live hardware + memory + toolchain + external GPU snapshot."""
    cpu_pct = round(float(psutil.cpu_percent(interval=None)), 1)
    freq = psutil.cpu_freq()
    cpu_ghz = round(freq.current / 1000.0, 2) if (freq and freq.current) else None

    # Single Windows PDH collect shared by both GPU cards and per-PID process telemetry
    pdh_metrics = _read_windows_pdh_gpu_metrics() if sys.platform == "win32" else None
    gpus = detect_gpus(pdh_metrics=pdh_metrics)
    npus = detect_npus()
    vm = psutil.virtual_memory()
    disk_target = vault_dir if (vault_dir and vault_dir.exists()) else Path.home()
    du = shutil.disk_usage(disk_target)
    disk_used_gb = round((du.total - du.free) / (1024**3), 2)
    disk_total_gb = round(du.total / (1024**3), 2)
    disk_used_pct = round(((du.total - du.free) / max(1, du.total)) * 100.0, 1)

    discrete_gpus = [g for g in gpus if g.get("gpu_type", "discrete") == "discrete"]
    primary_pool = discrete_gpus if discrete_gpus else gpus
    total_vram_mb = sum(g["vram_total_mb"] for g in primary_pool)
    used_vram_mb = sum(g["vram_used_mb"] for g in primary_pool)
    free_vram_mb = sum(g["vram_free_mb"] for g in primary_pool)

    external = detect_gpu_and_model_processes(managed_pids=managed_pids, gpus=gpus, pdh_data=pdh_metrics)
    live_external_models = discover_live_external_models(external)

    toolchains = _detect_toolchains()

    return {
        "os": platform.system(),
        "os_version": platform.version(),
        "arch": platform.machine(),
        "cpu_name": _detect_cpu_name(),
        "cpu_cores_logical": psutil.cpu_count(logical=True),
        "cpu_cores_physical": psutil.cpu_count(logical=False),
        "cpu_used_pct": cpu_pct,
        "cpu_ghz": cpu_ghz,
        "ram_total_mb": int(vm.total // (1024 * 1024)),
        "ram_used_mb": int(vm.used // (1024 * 1024)),
        "ram_free_mb": int(vm.available // (1024 * 1024)),
        "ram_used_pct": round(vm.percent, 1),
        "disk_path": str(disk_target),
        "disk_total_gb": disk_total_gb,
        "disk_used_gb": disk_used_gb,
        "disk_free_gb": round(du.free / (1024**3), 2),
        "disk_used_pct": disk_used_pct,
        "gpu_count": len(gpus),
        "gpus": gpus,
        "npus": npus,
        "vram_total_mb": total_vram_mb,
        "vram_used_mb": used_vram_mb,
        "vram_free_mb": free_vram_mb,
        "external_processes": external,
        "live_external_models": live_external_models,
        "toolchains": toolchains,
    }
