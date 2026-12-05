"""Runner installer (prebuilt GPU binaries, isolated venvs, opt-in cmake source builds), model puller, and local quantizer."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
import tarfile
import venv
import zipfile
from pathlib import Path
from typing import Any

import httpx

from .catalog import (
    compute_fast_fingerprint,
    compute_sha256,
    estimate_vram_mb,
    infer_modality_and_tags,
    infer_quantization,
)
from .config import ManagerConfig, get_civitai_token, get_hf_token
from .db import ModelManagerDB
from .hardware import detect_gpus
from .runners.registry import RunnerRegistry


def _select_github_release_asset(
    assets: list[dict[str, Any]],
    has_nvidia: bool,
    os_name: str,
    arch: str,
) -> dict[str, Any] | None:
    """Pick the best matching prebuilt binary archive from GitHub release assets."""
    os_low = os_name.lower()
    arch_low = arch.lower()
    scored: list[tuple[int, dict[str, Any]]] = []
    for asset in assets:
        name = str(asset.get("name", "")).lower()
        if not (name.endswith(".zip") or name.endswith(".tar.gz") or name.endswith(".tgz")):
            continue
        if "cudart" in name:
            continue
        score = 0
        if os_low == "windows" and ("win" in name or "windows" in name):
            score += 50
        elif os_low == "linux" and ("ubuntu" in name or "linux" in name):
            score += 50
        elif os_low == "darwin" and ("macos" in name or "darwin" in name):
            score += 50
        else:
            continue

        if arch_low in ("amd64", "x86_64") and ("x64" in name or "x86_64" in name or "amd64" in name):
            score += 20
        elif arch_low in ("arm64", "aarch64") and ("arm64" in name or "aarch64" in name):
            score += 20

        if has_nvidia and ("cuda" in name or "cu12" in name or "cu13" in name):
            score += 40
        elif "vulkan" in name:
            score += 25 if has_nvidia else 35
        elif "metal" in name and os_low == "darwin":
            score += 40
        elif "cpu" in name or "openblas" in name:
            score += 10
        scored.append((score, asset))

    if not scored:
        return None
    scored.sort(key=lambda x: -x[0])
    return scored[0][1]


def _extract_archive(archive_path: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    name = archive_path.name.lower()
    if name.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(dest_dir)
    elif name.endswith(".tar.gz") or name.endswith(".tgz"):
        with tarfile.open(archive_path, "r:gz") as tf:
            tf.extractall(dest_dir)


def _create_isolated_venv(venv_dir: Path) -> Path:
    py = venv_dir / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    if py.exists():
        return py
    venv_dir.parent.mkdir(parents=True, exist_ok=True)
    uv = shutil.which("uv")
    if uv:
        subprocess.run([uv, "venv", str(venv_dir)], check=True)
    else:
        venv.create(venv_dir, with_pip=True)
    return py


def _pip_install(venv_py: Path, packages: list[str], extra_index_url: str | None = None) -> None:
    uv = shutil.which("uv")
    if uv:
        cmd = [uv, "pip", "install", "--python", str(venv_py), *packages]
    else:
        cmd = [str(venv_py), "-m", "pip", "install", "--upgrade", *packages]
    if extra_index_url:
        cmd.extend(["--extra-index-url", extra_index_url])
    subprocess.run(cmd, check=True)


def install_runner(
    cfg: ManagerConfig,
    db: ModelManagerDB,
    registry: RunnerRegistry,
    runner_id: str,
    dry_run: bool = True,
    build_from_source: bool = False,
    cuda_arch: str | None = None,
) -> dict[str, Any]:
    """Install or preview installation of a runner via prebuilt binary, isolated venv, or source build."""
    adapter = registry.get(runner_id)
    if not adapter:
        return {"status": "error", "error": f"Unknown runner '{runner_id}'. Available: {registry.ids()}"}

    gpus = detect_gpus()
    has_nvidia = any(g["vendor"] == "nvidia" for g in gpus)
    detected_arch = cuda_arch or next((g.get("cuda_arch") for g in gpus if g.get("cuda_arch")), None)
    os_name = platform.system()
    arch = platform.machine()

    plan: dict[str, Any] = {
        "runner_id": runner_id,
        "display_name": adapter.display_name,
        "install_strategy": "source_build" if build_from_source else adapter.install_strategy,
        "hardware": {"os": os_name, "arch": arch, "has_nvidia": has_nvidia, "cuda_arch": detected_arch},
        "target_dir": str(adapter.managed_venv_dir if adapter.install_strategy == "isolated_venv" else adapter.managed_bin_dir),
        "dry_run": dry_run,
    }

    # --- Strategy 1: Opt-in CMake source build ---
    if build_from_source:
        if not adapter.supports_source_build or not adapter.github_repo:
            return {"status": "error", "error": f"Runner '{runner_id}' does not support CMake source builds."}
        src_dir = adapter.managed_bin_dir / "src"
        build_dir = adapter.managed_bin_dir / "build"
        cmake_flags = ["-DGGML_CUDA=ON"] if has_nvidia else []
        if detected_arch and detected_arch.startswith("sm_"):
            cmake_flags.append(f"-DCMAKE_CUDA_ARCHITECTURES={detected_arch[3:]}")
        cmds = [
            f"git clone --depth 1 https://github.com/{adapter.github_repo}.git {src_dir}",
            f"cmake -S {src_dir} -B {build_dir} {' '.join(cmake_flags)}",
            f"cmake --build {build_dir} --config Release -j",
        ]
        plan["commands"] = cmds
        if dry_run:
            return {"status": "dry_run", "plan": plan}
        if not shutil.which("git") or not shutil.which("cmake"):
            return {"status": "missing_dependencies", "missing": ["git", "cmake"], "plan": plan}
        adapter.managed_bin_dir.mkdir(parents=True, exist_ok=True)
        if not src_dir.exists():
            subprocess.run(["git", "clone", "--depth", "1", f"https://github.com/{adapter.github_repo}.git", str(src_dir)], check=True)
        subprocess.run(["cmake", "-S", str(src_dir), "-B", str(build_dir), *cmake_flags], check=True)
        subprocess.run(["cmake", "--build", str(build_dir), "--config", "Release", "-j"], check=True)
        info = adapter.detect()
        db.upsert_runner(info)
        db.add_event("runner_installed", f"Built {runner_id} from source.", {"runner_id": runner_id})
        return {"status": "installed", "runner": info, "plan": plan}

    # --- Strategy 2: Isolated Python venv ---
    if adapter.install_strategy == "isolated_venv":
        pkgs = list(adapter.pip_packages)
        extra_idx = "https://download.pytorch.org/whl/cu128" if (has_nvidia and "torch" in pkgs) else None
        plan["packages"] = pkgs
        plan["extra_index_url"] = extra_idx
        if runner_id == "comfyui":
            plan["repo_url"] = f"https://github.com/{adapter.github_repo}.git"
            plan["wires_extra_model_paths_yaml"] = True
        if dry_run:
            return {"status": "dry_run", "plan": plan}

        venv_py = _create_isolated_venv(adapter.managed_venv_dir)
        if runner_id == "comfyui":
            comfy_dir = adapter.managed_bin_dir
            if not (comfy_dir / "main.py").exists():
                if not shutil.which("git"):
                    return {"status": "missing_dependencies", "missing": ["git"], "plan": plan}
                subprocess.run(
                    ["git", "clone", "--depth", "1", f"https://github.com/{adapter.github_repo}.git", str(comfy_dir)],
                    check=True,
                )
            _pip_install(venv_py, ["torch", "torchvision", "torchaudio"], extra_index_url=extra_idx)
            req = comfy_dir / "requirements.txt"
            if req.exists():
                _pip_install(venv_py, ["-r", str(req)])
            write_comfyui_model_paths(comfy_dir, cfg.vault_dir)
        else:
            if pkgs:
                _pip_install(venv_py, pkgs, extra_index_url=extra_idx)
        info = adapter.detect()
        db.upsert_runner(info)
        db.add_event("runner_installed", f"Installed isolated venv runner {runner_id}.", {"runner_id": runner_id})
        return {"status": "installed", "runner": info, "plan": plan}

    # --- Strategy 3: Prebuilt GitHub binary release ---
    if adapter.install_strategy == "prebuilt_binary" and adapter.github_repo:
        release_url = f"https://api.github.com/repos/{adapter.github_repo}/releases/latest"
        try:
            r = httpx.get(release_url, timeout=10.0, headers={"Accept": "application/vnd.github+json"})
            r.raise_for_status()
            rel = r.json()
            asset = _select_github_release_asset(rel.get("assets", []), has_nvidia, os_name, arch)
            plan["release_tag"] = rel.get("tag_name")
            if asset:
                plan["asset_name"] = asset.get("name")
                plan["asset_size_mb"] = round(int(asset.get("size", 0)) / (1024 * 1024), 1)
                plan["download_url"] = asset.get("browser_download_url")
            else:
                plan["note"] = "No matching prebuilt archive found in latest release; pass build_from_source=True to compile locally."
        except Exception as exc:
            plan["release_lookup_error"] = str(exc)

        if dry_run:
            return {"status": "dry_run", "plan": plan}
        if not plan.get("download_url"):
            return {"status": "error", "error": "Could not resolve prebuilt download URL.", "plan": plan}

        adapter.managed_bin_dir.mkdir(parents=True, exist_ok=True)
        archive_path = adapter.managed_bin_dir / str(plan["asset_name"])
        with httpx.stream("GET", str(plan["download_url"]), follow_redirects=True, timeout=300.0) as resp:
            resp.raise_for_status()
            with archive_path.open("wb") as f:
                for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                    f.write(chunk)
        _extract_archive(archive_path, adapter.managed_bin_dir)
        archive_path.unlink(missing_ok=True)
        info = adapter.detect()
        db.upsert_runner(info)
        db.add_event("runner_installed", f"Installed prebuilt binary runner {runner_id} ({plan.get('release_tag')}).", {"runner_id": runner_id})
        return {"status": "installed", "runner": info, "plan": plan}

    # --- Strategy 4: External app guidance (Ollama / LM Studio) ---
    if runner_id == "ollama":
        plan["manual_commands"] = (
            ["winget install Ollama.Ollama"] if sys.platform == "win32" else ["curl -fsSL https://ollama.com/install.sh | sh"]
        )
    elif runner_id == "lmstudio":
        plan["manual_commands"] = ["Download LM Studio from https://lmstudio.ai and enable the 'lms' CLI."]
    return {"status": "dry_run" if dry_run else "manual_install_required", "plan": plan}


def uninstall_runner(cfg: ManagerConfig, db: ModelManagerDB, registry: RunnerRegistry, runner_id: str, dry_run: bool = True) -> dict[str, Any]:
    adapter = registry.get(runner_id)
    if not adapter:
        return {"status": "error", "error": f"Unknown runner '{runner_id}'."}
    targets = [p for p in (adapter.managed_bin_dir, adapter.managed_venv_dir) if p.exists()]
    if dry_run:
        return {
            "status": "dry_run",
            "runner_id": runner_id,
            "paths_to_remove": [str(p) for p in targets],
            "note": "Only Model Manager managed directories under ~/.cache/roshi-model-manager-mcp/ are removed; system binaries are untouched.",
        }
    removed: list[str] = []
    for p in targets:
        shutil.rmtree(p, ignore_errors=True)
        removed.append(str(p))
    info = adapter.detect()
    db.upsert_runner(info)
    db.add_event("runner_uninstalled", f"Removed managed runner files for {runner_id}.", {"removed": removed})
    return {"status": "uninstalled", "runner_id": runner_id, "removed": removed, "runner": info}


def write_comfyui_model_paths(comfy_dir: Path, vault_dir: Path) -> Path:
    """Wire ComfyUI extra_model_paths.yaml to ~/RoshiModels/ so image/video models aren't duplicated."""
    yaml_path = comfy_dir / "extra_model_paths.yaml"
    content = (
        "roshi_models:\n"
        f"    base_path: {vault_dir.as_posix()}\n"
        "    checkpoints: image\n"
        "    diffusion_models: video\n"
        "    unet: image\n"
        "    loras: image/loras\n"
        "    vae: image/vae\n"
        "    audio_encoders: music\n"
    )
    yaml_path.write_text(content, encoding="utf-8")
    return yaml_path


def pull_model(
    cfg: ManagerConfig,
    db: ModelManagerDB,
    source_uri: str,
    modality: str | None = None,
    filename: str | None = None,
    dry_run: bool = True,
    account: str | None = None,
) -> dict[str, Any]:
    """Pull a local model from ollama://, hf://org/repo[:file], or direct https:// URL into ~/RoshiModels/."""
    uri = source_uri.strip()
    if uri.startswith("ollama://"):
        model_name = uri[len("ollama://") :]
        plan = {"source": "ollama", "model_name": model_name, "command": ["ollama", "pull", model_name]}
        if dry_run:
            return {"status": "dry_run", "plan": plan}
        if not shutil.which("ollama"):
            return {"status": "missing_dependencies", "missing": ["ollama"], "plan": plan}
        subprocess.run(["ollama", "pull", model_name], check=True)
        db.add_event("model_pulled", f"Pulled Ollama model {model_name}.", plan)
        return {"status": "pulled", "plan": plan}

    if uri.startswith("hf://"):
        spec = uri[len("hf://") :]
        if ":" in spec and not filename:
            repo_id, filename = spec.split(":", 1)
        else:
            repo_id = spec
        inferred_mod, tags, runners = infer_modality_and_tags(f"{repo_id}/{filename or ''}", "gguf" if (filename or "").endswith(".gguf") else "safetensors", "")
        mod = modality or inferred_mod
        dest_dir = cfg.vault_dir / mod / repo_id.replace("/", "__")

        if not filename:
            # Query HF repo files so user/AI can choose exact GGUF/ONNX file or full repo
            headers = {"Authorization": f"Bearer {tok}"} if (tok := get_hf_token(account=account, state_dir=cfg.state_dir)) else {}
            try:
                r = httpx.get(f"https://huggingface.co/api/models/{repo_id}", headers=headers, timeout=10.0)
                r.raise_for_status()
                siblings = [s.get("rfilename", "") for s in r.json().get("siblings", [])]
                ggufs = [s for s in siblings if s.lower().endswith(".gguf")]
                onnxs = [s for s in siblings if s.lower().endswith(".onnx")]
                recommended_file = next((s for s in ggufs if "q4_k_m" in s.lower()), None) or (ggufs[0] if ggufs else (onnxs[0] if onnxs else None))
                return {
                    "status": "select_file_or_confirm" if dry_run else "error",
                    "repo_id": repo_id,
                    "suggested_filename": recommended_file,
                    "available_gguf_files": ggufs[:25],
                    "available_onnx_files": onnxs[:25],
                    "dest_dir": str(dest_dir),
                    "hint": "Pass filename='<file>' (or source_uri='hf://org/repo:<file>') with dry_run=False to download into ~/RoshiModels/.",
                }
            except Exception as exc:
                return {"status": "error", "error": f"HF API lookup failed for {repo_id}: {exc}"}

        download_url = f"https://huggingface.co/{repo_id}/resolve/main/{filename}"
        dest_file = dest_dir / Path(filename).name
        plan = {
            "source": "huggingface",
            "repo_id": repo_id,
            "filename": filename,
            "download_url": download_url,
            "dest_path": str(dest_file),
            "modality": mod,
            "auth_header_used": bool(get_hf_token(account=account, state_dir=cfg.state_dir)),
        }
        if dry_run:
            return {"status": "dry_run", "plan": plan}
        return _download_direct_file(
            cfg,
            db,
            download_url,
            dest_file,
            mod,
            source="vault",
            extra_meta={"hf_repo": repo_id},
            account=account,
        )

    if uri.startswith("http://") or uri.startswith("https://"):
        fname = filename or Path(uri.split("?")[0]).name or "model.bin"
        inferred_mod, _, _ = infer_modality_and_tags(fname, Path(fname).suffix.lstrip(".").lower() or "gguf", "")
        mod = modality or inferred_mod
        dest_file = cfg.vault_dir / mod / fname
        plan = {"source": "url", "download_url": uri, "dest_path": str(dest_file), "modality": mod}
        if dry_run:
            return {"status": "dry_run", "plan": plan}
        return _download_direct_file(cfg, db, uri, dest_file, mod, source="vault", account=account)

    return {"status": "error", "error": "Unsupported source_uri. Use 'hf://org/repo:file', 'ollama://model:tag', or 'https://...'."}


def _download_direct_file(
    cfg: ManagerConfig,
    db: ModelManagerDB,
    url: str,
    dest_file: Path,
    modality: str,
    source: str = "vault",
    extra_meta: dict[str, Any] | None = None,
    account: str | None = None,
) -> dict[str, Any]:
    dest_file.parent.mkdir(parents=True, exist_ok=True)
    headers: dict[str, str] = {}
    if "huggingface.co" in url and (tok := get_hf_token(account=account, state_dir=cfg.state_dir)):
        headers["Authorization"] = f"Bearer {tok}"
    elif "civitai.com" in url and (ctok := get_civitai_token()):
        headers["Authorization"] = f"Bearer {ctok}"

    tmp = dest_file.with_suffix(dest_file.suffix + ".part")
    with httpx.stream("GET", url, headers=headers, follow_redirects=True, timeout=600.0) as resp:
        resp.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in resp.iter_bytes(chunk_size=2 * 1024 * 1024):
                f.write(chunk)
    tmp.replace(dest_file)

    ext = dest_file.suffix.lower().lstrip(".") or "bin"
    fmt = ext if ext in ("gguf", "ggml", "onnx", "nemo", "safetensors", "ckpt") else "pytorch"
    _, tags, runners = infer_modality_and_tags(dest_file.name, fmt, modality)
    sz = dest_file.stat().st_size
    rec = db.upsert_model(
        {
            "display_name": dest_file.stem,
            "modality": modality,
            "task_tags": list(dict.fromkeys([modality, *tags])),
            "format": fmt,
            "compatible_runners": runners,
            "preferred_runner": runners[0],
            "file_path": str(dest_file),
            "size_bytes": sz,
            "fast_fingerprint": compute_fast_fingerprint(dest_file),
            "sha256": compute_sha256(dest_file),
            "quantization": infer_quantization(dest_file.name),
            "estimated_vram_mb": estimate_vram_mb(sz, modality, fmt),
            "source": source,
            "metadata": {**(extra_meta or {}), "download_url": url},
        }
    )
    db.add_event("model_pulled", f"Downloaded {rec['display_name']} ({rec['size_gb']} GB) into vault.", {"model_id": rec["model_id"]})
    return {"status": "pulled", "model": rec}


def quantize_local_model(
    cfg: ManagerConfig,
    db: ModelManagerDB,
    registry: RunnerRegistry,
    model_id: str,
    target_quant: str = "Q4_K_M",
    dry_run: bool = True,
) -> dict[str, Any]:
    """Quantize an existing local GGUF (via llama-quantize) or ONNX (via onnxruntime INT8) model into ~/RoshiModels/."""
    model = db.get_model(model_id)
    if not model:
        return {"status": "error", "error": f"Model '{model_id}' not found."}

    src_path = Path(model["file_path"])
    if not src_path.exists() or not src_path.is_file():
        return {"status": "error", "error": f"Source file does not exist: {src_path}"}

    fmt = model["format"]
    quant_upper = target_quant.strip().upper()
    out_dir = cfg.vault_dir / model["modality"] / "quantized"
    out_path = out_dir / f"{src_path.stem}-{quant_upper}{src_path.suffix}"

    if fmt == "gguf":
        llama = registry.get("llama.cpp")
        det = llama.detect() if llama else {}
        qbin = (det.get("capabilities") or {}).get("quantize_binary")
        plan = {
            "method": "llama-quantize",
            "source_path": str(src_path),
            "output_path": str(out_path),
            "target_quant": quant_upper,
            "quantize_binary": qbin,
            "command": [str(qbin or "llama-quantize"), str(src_path), str(out_path), quant_upper],
        }
        if dry_run:
            return {"status": "dry_run", "plan": plan}
        if not qbin:
            return {"status": "missing_dependencies", "missing": ["llama-quantize (install llama.cpp runner)"], "plan": plan}
        out_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run([str(qbin), str(src_path), str(out_path), quant_upper], check=True)
    elif fmt == "onnx":
        ort = registry.get("onnxruntime")
        py = ort.venv_python() if ort else None
        plan = {
            "method": "onnxruntime.quantization.quantize_dynamic",
            "source_path": str(src_path),
            "output_path": str(out_path),
            "target_quant": quant_upper,
            "venv_python": str(py) if py else None,
        }
        if dry_run:
            return {"status": "dry_run", "plan": plan}
        if not py or not py.exists():
            return {"status": "missing_dependencies", "missing": ["onnxruntime isolated venv"], "plan": plan}
        out_dir.mkdir(parents=True, exist_ok=True)
        code = (
            "from onnxruntime.quantization import quantize_dynamic, QuantType; "
            f"quantize_dynamic({str(src_path)!r}, {str(out_path)!r}, weight_type=QuantType.QInt8)"
        )
        subprocess.run([str(py), "-c", code], check=True)
    else:
        return {
            "status": "unsupported_format",
            "error": f"Local quantization currently supports GGUF (llama-quantize) and ONNX (INT8). Model format is '{fmt}'.",
        }

    sz = out_path.stat().st_size
    new_rec = db.upsert_model(
        {
            "display_name": f"{model['display_name']} ({quant_upper})",
            "modality": model["modality"],
            "task_tags": model["task_tags"],
            "format": fmt,
            "compatible_runners": model["compatible_runners"],
            "preferred_runner": model["preferred_runner"],
            "file_path": str(out_path),
            "size_bytes": sz,
            "fast_fingerprint": compute_fast_fingerprint(out_path),
            "sha256": compute_sha256(out_path),
            "quantization": quant_upper,
            "estimated_vram_mb": estimate_vram_mb(sz, model["modality"], fmt),
            "source": "vault",
            "metadata": {"quantized_from": model["model_id"], "target_quant": quant_upper},
        }
    )
    db.add_event(
        "model_quantized",
        f"Quantized {model['display_name']} -> {quant_upper} ({new_rec['size_gb']} GB).",
        {"source_model_id": model["model_id"], "new_model_id": new_rec["model_id"]},
    )
    return {"status": "quantized", "model": new_rec}
