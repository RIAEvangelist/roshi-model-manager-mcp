"""Built-in pluggable runner adapters covering all top local AI runtimes & modalities."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx

from ..config import ManagerConfig
from .base import LaunchSpec, RunnerAdapter


class LlamaCppAdapter(RunnerAdapter):
    runner_id = "llama.cpp"
    display_name = "llama.cpp (llama-server / llama-quantize)"
    modalities = ("llm", "vlm", "decision", "embedding", "reranker")
    formats = ("gguf",)
    default_port = 8080
    install_strategy = "prebuilt_binary"
    github_repo = "ggml-org/llama.cpp"
    supports_source_build = True
    supports_quantize = True

    def detect(self) -> dict[str, Any]:
        server = self._find_binary(("llama-server", "llama_server", "server"))
        quant = self._find_binary(("llama-quantize", "quantize"))
        cli = self._find_binary(("llama-cli",))
        primary = server or cli
        version = self._probe_version(primary) if primary else None
        return self.status_dict(
            installed=bool(primary),
            binary_path=str(primary) if primary else None,
            version=version,
            extra_caps={
                "has_server": bool(server),
                "has_quantize": bool(quant),
                "quantize_binary": str(quant) if quant else None,
                "supports_logprob_decisions": True,
            },
        )

    def build_launch_spec(
        self,
        model: dict[str, Any],
        port: int | None = None,
        gpu_layers: int | None = None,
        context_size: int | None = None,
        extra_args: list[str] | None = None,
        extra_env: dict[str, str] | None = None,
    ) -> LaunchSpec:
        server = self._find_binary(("llama-server", "llama_server"))
        if not server:
            raise RuntimeError("llama-server not installed. Run manage_runners(action='install', runner_id='llama.cpp').")
        use_port = port or self.default_port
        ngl = 99 if gpu_layers is None else int(gpu_layers)
        ctx = 8192 if context_size is None else int(context_size)
        cmd = [
            str(server),
            "-m",
            str(model["file_path"]),
            "--host",
            "127.0.0.1",
            "--port",
            str(use_port),
            "-ngl",
            str(ngl),
            "-c",
            str(ctx),
        ]
        if model.get("modality") == "embedding":
            cmd.append("--embeddings")
        elif model.get("modality") == "reranker":
            cmd.append("--reranking")
        if extra_args:
            cmd.extend(extra_args)
        return LaunchSpec(
            runner_id=self.runner_id,
            command=cmd,
            endpoint_url=f"http://127.0.0.1:{use_port}",
            health_url=f"http://127.0.0.1:{use_port}/health",
            port=use_port,
            env=dict(extra_env or {}),
            notes="OpenAI-compatible /v1/chat/completions (supports logprobs for calibrated local decisions), /v1/embeddings, /v1/rerank.",
        )


class OllamaAdapter(RunnerAdapter):
    runner_id = "ollama"
    display_name = "Ollama Local Model Server"
    modalities = ("llm", "vlm", "decision", "embedding")
    formats = ("ollama_blob", "gguf")
    default_port = 11434
    install_strategy = "external_app"
    github_repo = "ollama/ollama"

    def detect(self) -> dict[str, Any]:
        binary = self._find_binary(("ollama",))
        version = self._probe_version(binary, ["--version"]) if binary else None
        daemon_up = False
        try:
            with httpx.Client(trust_env=False, timeout=1.0) as hc:
                r = hc.get("http://127.0.0.1:11434/api/version")
            if r.status_code == 200:
                daemon_up = True
                version = version or f"ollama {r.json().get('version', '')}".strip()
        except Exception:
            pass
        return self.status_dict(
            installed=bool(binary or daemon_up),
            binary_path=str(binary) if binary else None,
            version=version,
            extra_caps={"daemon_reachable": daemon_up},
        )

    def build_launch_spec(
        self,
        model: dict[str, Any],
        port: int | None = None,
        gpu_layers: int | None = None,
        context_size: int | None = None,
        extra_args: list[str] | None = None,
        extra_env: dict[str, str] | None = None,
    ) -> LaunchSpec:
        use_port = port or self.default_port
        ollama_name = (model.get("metadata") or {}).get("ollama_name") or model["display_name"]
        binary = self._find_binary(("ollama",))
        cmd = [str(binary), "serve"] if binary else ["ollama", "serve"]
        return LaunchSpec(
            runner_id=self.runner_id,
            command=cmd,
            endpoint_url=f"http://127.0.0.1:{use_port}",
            health_url=f"http://127.0.0.1:{use_port}/api/version",
            port=use_port,
            env=dict(extra_env or {}),
            mode="ollama_api",
            notes=f"Preloads Ollama model '{ollama_name}' via local Ollama API.",
        )


class OnnxRuntimeAdapter(RunnerAdapter):
    runner_id = "onnxruntime"
    display_name = "ONNX Runtime & ONNX Runtime GenAI (GPU/CPU)"
    modalities = ("decision", "embedding", "reranker", "tts", "llm")
    formats = ("onnx",)
    default_port = 8085
    install_strategy = "isolated_venv"
    pip_packages = ("onnxruntime-gpu", "onnxruntime-genai", "optimum[onnxruntime]", "transformers", "numpy")
    supports_quantize = True

    def detect(self) -> dict[str, Any]:
        py = self.venv_python()
        installed = False
        version = None
        providers: list[str] = []
        if py.exists():
            try:
                proc = subprocess.run(
                    [
                        str(py),
                        "-c",
                        "import onnxruntime as ort, json; print(json.dumps({'v': ort.__version__, 'p': ort.get_available_providers()}))",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=5.0,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                if proc.returncode == 0 and proc.stdout.strip():
                    info = json.loads(proc.stdout.strip().splitlines()[-1])
                    installed = True
                    version = f"onnxruntime {info.get('v')}"
                    providers = info.get("p", [])
            except Exception:
                pass
        return self.status_dict(
            installed=installed,
            binary_path=str(py) if installed else None,
            venv_path=str(self.managed_venv_dir) if self.managed_venv_dir.exists() else None,
            version=version,
            extra_caps={"providers": providers, "supports_onnx_quantize": True},
        )

    def build_launch_spec(
        self,
        model: dict[str, Any],
        port: int | None = None,
        gpu_layers: int | None = None,
        context_size: int | None = None,
        extra_args: list[str] | None = None,
        extra_env: dict[str, str] | None = None,
    ) -> LaunchSpec:
        py = self.venv_python()
        if not py.exists():
            raise RuntimeError("ONNX Runtime venv not installed. Run manage_runners(action='install', runner_id='onnxruntime').")
        use_port = port or self.default_port
        worker_mod = "model_manager_mcp.runners.py_worker"
        cmd = [
            str(py),
            "-m",
            worker_mod,
            "--backend",
            "onnxruntime",
            "--model",
            str(model["file_path"]),
            "--modality",
            str(model.get("modality", "decision")),
            "--port",
            str(use_port),
        ]
        if extra_args:
            cmd.extend(extra_args)
        return LaunchSpec(
            runner_id=self.runner_id,
            command=cmd,
            endpoint_url=f"http://127.0.0.1:{use_port}",
            health_url=f"http://127.0.0.1:{use_port}/health",
            port=use_port,
            env=dict(extra_env or {}),
            notes="Runs ONNX Runtime worker (DeBERTa/Luna decision models, embeddings, rerankers, Kokoro TTS).",
        )


class TransformersAdapter(RunnerAdapter):
    runner_id = "transformers"
    display_name = "HuggingFace Transformers (Decision/Eval, LLM, TTS, Audio)"
    modalities = ("decision", "llm", "vlm", "embedding", "reranker", "tts", "music", "sound")
    formats = ("safetensors", "pytorch")
    default_port = 8086
    install_strategy = "isolated_venv"
    pip_packages = ("torch", "transformers", "accelerate", "safetensors", "sentencepiece")
    supports_quantize = True

    def _candidate_pythons(self) -> list[Path]:
        suffix = Path("Scripts/python.exe") if sys.platform == "win32" else Path("bin/python")
        cands = [self.venv_python()]
        home = Path.home()
        for rel in (
            home / ".cache" / "roshi-speech-mcp" / "venv-quality" / suffix,
            home / ".cache" / "roshi-transcription-mcp" / "venv" / suffix,
            home / ".cache" / "roshi-diarization-mcp" / "venv" / suffix,
        ):
            if rel not in cands:
                cands.append(rel)
        return cands

    def detect(self) -> dict[str, Any]:
        installed = False
        version = None
        cuda_ok = False
        found_py: Path | None = None
        for py in self._candidate_pythons():
            if not py.exists():
                continue
            try:
                proc = subprocess.run(
                    [
                        str(py),
                        "-c",
                        "import importlib.metadata as m, json; t=m.version('transformers'); th=m.version('torch'); print(json.dumps({'t': t, 'torch': th, 'cuda': '+cu' in th}))",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=5.0,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                if proc.returncode == 0 and proc.stdout.strip():
                    info = json.loads(proc.stdout.strip().splitlines()[-1])
                    installed = True
                    found_py = py
                    version = f"transformers {info.get('t')} / torch {info.get('torch')}"
                    cuda_ok = bool(info.get("cuda"))
                    break
            except Exception:
                continue
        return self.status_dict(
            installed=installed,
            binary_path=str(found_py) if installed and found_py else None,
            venv_path=str(found_py.parent.parent) if installed and found_py else (str(self.managed_venv_dir) if self.managed_venv_dir.exists() else None),
            version=version,
            extra_caps={"cuda_available": cuda_ok},
        )

    def build_launch_spec(
        self,
        model: dict[str, Any],
        port: int | None = None,
        gpu_layers: int | None = None,
        context_size: int | None = None,
        extra_args: list[str] | None = None,
        extra_env: dict[str, str] | None = None,
    ) -> LaunchSpec:
        py = self.venv_python()
        if not py.exists():
            raise RuntimeError("Transformers venv not installed. Run manage_runners(action='install', runner_id='transformers').")
        use_port = port or self.default_port
        cmd = [
            str(py),
            "-m",
            "model_manager_mcp.runners.py_worker",
            "--backend",
            "transformers",
            "--model",
            str(model["file_path"]),
            "--modality",
            str(model.get("modality", "decision")),
            "--port",
            str(use_port),
        ]
        if extra_args:
            cmd.extend(extra_args)
        return LaunchSpec(
            runner_id=self.runner_id,
            command=cmd,
            endpoint_url=f"http://127.0.0.1:{use_port}",
            health_url=f"http://127.0.0.1:{use_port}/health",
            port=use_port,
            env=dict(extra_env or {}),
            notes="Runs local Transformers worker (calibrated DeBERTa/Luna decision & eval models, rerankers, embeddings, PyTorch models).",
        )


class NemoSpeechAdapter(RunnerAdapter):
    runner_id = "nemo-speech.cpp"
    display_name = "NeMo-Speech.cpp (Parakeet / Nemotron ASR, Diarization & Magpie TTS)"
    modalities = ("asr", "diarization", "tts")
    formats = ("nemo", "gguf")
    default_port = 8083
    install_strategy = "prebuilt_binary"
    github_repo = "NVIDIA/NeMo-Speech.cpp"
    supports_source_build = True

    def _find_nemo_binary(self) -> Path | None:
        env_bin = os.environ.get("ROSHI_NEMO_SPEECH_BIN") or os.environ.get("NEMO_SPEECH_BIN")
        if env_bin and Path(env_bin).exists():
            return Path(env_bin)
        found = self._find_binary(("nemo-speech", "nemo_speech"))
        if found:
            return found
        local_app = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
        for cand in (
            local_app / "Programs" / "NeMoSpeech" / "bin" / "nemo-speech.exe",
            local_app / "Programs" / "NeMoSpeech" / "bin" / "nemo-speech",
            Path("/usr/local/bin/nemo-speech"),
            Path.home() / ".local" / "bin" / "nemo-speech",
        ):
            if cand.exists():
                return cand
        return None

    def detect(self) -> dict[str, Any]:
        binary = self._find_nemo_binary()
        version = self._probe_version(binary, ["--version"]) if binary else None
        if binary and not version:
            version = self._probe_version(binary, ["--help"])
        return self.status_dict(
            installed=bool(binary),
            binary_path=str(binary) if binary else None,
            version=version,
            extra_caps={"shared_with": "roshi-transcription-mcp"},
        )

    def build_launch_spec(
        self,
        model: dict[str, Any],
        port: int | None = None,
        gpu_layers: int | None = None,
        context_size: int | None = None,
        extra_args: list[str] | None = None,
        extra_env: dict[str, str] | None = None,
    ) -> LaunchSpec:
        binary = self._find_nemo_binary()
        if not binary:
            raise RuntimeError("nemo-speech not installed. Run manage_runners(action='install', runner_id='nemo-speech.cpp').")
        cmd = [str(binary), "--model", str(model["file_path"]), *(extra_args or [])]
        return LaunchSpec(
            runner_id=self.runner_id,
            command=cmd,
            mode="cli_oneshot",
            env=dict(extra_env or {}),
            notes="NeMo-Speech.cpp runs on-demand per audio job (also used by Roshi's Transcription MCP).",
        )


class WhisperCppAdapter(RunnerAdapter):
    runner_id = "whisper.cpp"
    display_name = "whisper.cpp (whisper-server / whisper-cli)"
    modalities = ("asr",)
    formats = ("ggml", "gguf")
    default_port = 8081
    install_strategy = "prebuilt_binary"
    github_repo = "ggml-org/whisper.cpp"
    supports_source_build = True

    def detect(self) -> dict[str, Any]:
        names = ("whisper-server", "whisper-cli") if sys.platform == "win32" else ("whisper-server", "whisper-cli", "main")
        server = self._find_binary(names)
        version = self._probe_version(server, ["--help"]) if server else None
        return self.status_dict(
            installed=bool(server),
            binary_path=str(server) if server else None,
            version=version,
        )

    def build_launch_spec(
        self,
        model: dict[str, Any],
        port: int | None = None,
        gpu_layers: int | None = None,
        context_size: int | None = None,
        extra_args: list[str] | None = None,
        extra_env: dict[str, str] | None = None,
    ) -> LaunchSpec:
        server = self._find_binary(("whisper-server",))
        if not server:
            raise RuntimeError("whisper-server not installed. Run manage_runners(action='install', runner_id='whisper.cpp').")
        use_port = port or self.default_port
        cmd = [str(server), "-m", str(model["file_path"]), "--host", "127.0.0.1", "--port", str(use_port), *(extra_args or [])]
        return LaunchSpec(
            runner_id=self.runner_id,
            command=cmd,
            endpoint_url=f"http://127.0.0.1:{use_port}",
            health_url=f"http://127.0.0.1:{use_port}/",
            port=use_port,
            env=dict(extra_env or {}),
        )


class StableDiffusionCppAdapter(RunnerAdapter):
    runner_id = "stable-diffusion.cpp"
    display_name = "stable-diffusion.cpp (Flux / SDXL / SD3.5)"
    modalities = ("image",)
    formats = ("gguf", "safetensors", "ckpt")
    default_port = 8082
    install_strategy = "prebuilt_binary"
    github_repo = "leejet/stable-diffusion.cpp"
    supports_source_build = True
    supports_quantize = True

    def detect(self) -> dict[str, Any]:
        binary = self._find_binary(("sd-server", "sd"))
        version = self._probe_version(binary, ["--help"]) if binary else None
        return self.status_dict(
            installed=bool(binary),
            binary_path=str(binary) if binary else None,
            version=version,
        )

    def build_launch_spec(
        self,
        model: dict[str, Any],
        port: int | None = None,
        gpu_layers: int | None = None,
        context_size: int | None = None,
        extra_args: list[str] | None = None,
        extra_env: dict[str, str] | None = None,
    ) -> LaunchSpec:
        binary = self._find_binary(("sd-server", "sd"))
        if not binary:
            raise RuntimeError("stable-diffusion.cpp not installed. Run manage_runners(action='install', runner_id='stable-diffusion.cpp').")
        use_port = port or self.default_port
        is_server = "server" in binary.name.lower()
        model_path = Path(str(model["file_path"]))
        low_name = model_path.name.lower()
        is_flux = "flux" in low_name or "schnell" in low_name
        if is_flux:
            cmd = [str(binary), "--diffusion-model", str(model_path)]
            # Auto-discover shared FLUX companions (ae.safetensors, clip_l, t5xxl)
            search_dirs = [
                model_path.parent,
                model_path.parent.parent / "flux-companions",
                Path.home() / "RoshiModels" / "image" / "flux-companions",
            ]
            def _find_comp(*patterns: str) -> Path | None:
                for d in search_dirs:
                    if not d.exists():
                        continue
                    for pat in patterns:
                        hits = sorted(d.glob(pat))
                        if hits:
                            return hits[0]
                return None
            vae = _find_comp("ae.safetensors", "*vae*.safetensors", "*ae*.safetensors")
            clip_l = _find_comp("clip_l.safetensors", "*clip_l*.safetensors")
            t5xxl = _find_comp("t5xxl*.safetensors", "t5xxl*.gguf", "*t5*.safetensors", "*t5*.gguf")
            if vae:
                cmd.extend(["--vae", str(vae)])
            if clip_l:
                cmd.extend(["--clip_l", str(clip_l)])
            if t5xxl:
                cmd.extend(["--t5xxl", str(t5xxl)])
            cmd.extend(["--diffusion-fa"])
            if "schnell" in low_name:
                cmd.extend(["--cfg-scale", "1.0", "--steps", "4"])
        else:
            cmd = [str(binary), "-m", str(model_path)]
        if is_server:
            cmd.extend(["--listen-ip", "127.0.0.1", "--listen-port", str(use_port)])
        if extra_args:
            cmd.extend(extra_args)
        return LaunchSpec(
            runner_id=self.runner_id,
            command=cmd,
            endpoint_url=f"http://127.0.0.1:{use_port}" if is_server else None,
            health_url=f"http://127.0.0.1:{use_port}/" if is_server else None,
            port=use_port if is_server else None,
            mode="process" if is_server else "cli_oneshot",
            env=dict(extra_env or {}),
        )


class ComfyUIAdapter(RunnerAdapter):
    runner_id = "comfyui"
    display_name = "ComfyUI (Image, Video, Music & Sound Workflows)"
    modalities = ("image", "video", "music", "sound")
    formats = ("safetensors", "gguf", "ckpt")
    default_port = 8188
    install_strategy = "isolated_venv"
    github_repo = "comfyanonymous/ComfyUI"

    def _find_comfy_root(self) -> Path | None:
        for cand in (
            self.managed_bin_dir,
            Path.home() / "ComfyUI",
            Path("C:/ComfyUI"),
        ):
            if (cand / "main.py").exists():
                return cand
        return None

    def detect(self) -> dict[str, Any]:
        root = self._find_comfy_root()
        py = self.venv_python() if self.venv_python().exists() else Path(sys.executable)
        return self.status_dict(
            installed=bool(root),
            binary_path=str(root / "main.py") if root else None,
            venv_path=str(self.managed_venv_dir) if self.managed_venv_dir.exists() else None,
            version="detected" if root else None,
            extra_caps={"comfyui_root": str(root) if root else None, "python": str(py)},
        )

    def build_launch_spec(
        self,
        model: dict[str, Any],
        port: int | None = None,
        gpu_layers: int | None = None,
        context_size: int | None = None,
        extra_args: list[str] | None = None,
        extra_env: dict[str, str] | None = None,
    ) -> LaunchSpec:
        root = self._find_comfy_root()
        if not root:
            raise RuntimeError("ComfyUI not installed. Run manage_runners(action='install', runner_id='comfyui').")
        use_port = port or self.default_port
        py = self.venv_python() if self.venv_python().exists() else Path(sys.executable)
        cmd = [str(py), str(root / "main.py"), "--listen", "127.0.0.1", "--port", str(use_port), *(extra_args or [])]
        return LaunchSpec(
            runner_id=self.runner_id,
            command=cmd,
            endpoint_url=f"http://127.0.0.1:{use_port}",
            health_url=f"http://127.0.0.1:{use_port}/system_stats",
            port=use_port,
            cwd=str(root),
            env=dict(extra_env or {}),
            notes="ComfyUI server supporting Flux/SDXL images, Wan/LTX/Hunyuan video, and audio/music pipelines.",
        )


class DiffusersAdapter(RunnerAdapter):
    runner_id = "diffusers"
    display_name = "HuggingFace Diffusers & Audio/Music Pipelines"
    modalities = ("image", "video", "music", "sound")
    formats = ("diffusers", "safetensors")
    default_port = 8087
    install_strategy = "isolated_venv"
    pip_packages = ("torch", "diffusers", "transformers", "accelerate", "safetensors", "soundfile")

    def detect(self) -> dict[str, Any]:
        py = self.venv_python()
        installed = False
        version = None
        if py.exists():
            try:
                proc = subprocess.run(
                    [str(py), "-c", "import diffusers; print(diffusers.__version__)"],
                    capture_output=True,
                    text=True,
                    timeout=6.0,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                if proc.returncode == 0 and proc.stdout.strip():
                    installed = True
                    version = f"diffusers {proc.stdout.strip()}"
            except Exception:
                pass
        return self.status_dict(
            installed=installed,
            binary_path=str(py) if installed else None,
            venv_path=str(self.managed_venv_dir) if self.managed_venv_dir.exists() else None,
            version=version,
        )

    def build_launch_spec(
        self,
        model: dict[str, Any],
        port: int | None = None,
        gpu_layers: int | None = None,
        context_size: int | None = None,
        extra_args: list[str] | None = None,
        extra_env: dict[str, str] | None = None,
    ) -> LaunchSpec:
        py = self.venv_python()
        if not py.exists():
            raise RuntimeError("Diffusers venv not installed. Run manage_runners(action='install', runner_id='diffusers').")
        use_port = port or self.default_port
        cmd = [
            str(py),
            "-m",
            "model_manager_mcp.runners.py_worker",
            "--backend",
            "diffusers",
            "--model",
            str(model["file_path"]),
            "--modality",
            str(model.get("modality", "image")),
            "--port",
            str(use_port),
            *(extra_args or []),
        ]
        return LaunchSpec(
            runner_id=self.runner_id,
            command=cmd,
            endpoint_url=f"http://127.0.0.1:{use_port}",
            health_url=f"http://127.0.0.1:{use_port}/health",
            port=use_port,
            env=dict(extra_env or {}),
        )


class VllmAdapter(RunnerAdapter):
    runner_id = "vllm"
    display_name = "vLLM High-Throughput GPU Server (Linux / WSL2)"
    modalities = ("llm", "vlm", "decision", "embedding", "reranker")
    formats = ("safetensors", "gguf")
    default_port = 8000
    install_strategy = "isolated_venv"
    pip_packages = ("vllm",)

    def detect(self) -> dict[str, Any]:
        binary = self._find_binary(("vllm",))
        version = self._probe_version(binary, ["--version"]) if binary else None
        return self.status_dict(
            installed=bool(binary),
            binary_path=str(binary) if binary else None,
            version=version,
            extra_caps={"platform_note": "Native Linux/WSL2 recommended on Windows."},
        )

    def build_launch_spec(
        self,
        model: dict[str, Any],
        port: int | None = None,
        gpu_layers: int | None = None,
        context_size: int | None = None,
        extra_args: list[str] | None = None,
        extra_env: dict[str, str] | None = None,
    ) -> LaunchSpec:
        binary = self._find_binary(("vllm",))
        if not binary:
            raise RuntimeError("vLLM not installed on PATH.")
        use_port = port or self.default_port
        cmd = [str(binary), "serve", str(model["file_path"]), "--host", "127.0.0.1", "--port", str(use_port)]
        if context_size:
            cmd.extend(["--max-model-len", str(context_size)])
        if extra_args:
            cmd.extend(extra_args)
        return LaunchSpec(
            runner_id=self.runner_id,
            command=cmd,
            endpoint_url=f"http://127.0.0.1:{use_port}",
            health_url=f"http://127.0.0.1:{use_port}/health",
            port=use_port,
            env=dict(extra_env or {}),
        )


class LmStudioAdapter(RunnerAdapter):
    runner_id = "lmstudio"
    display_name = "LM Studio (lms CLI & Local Server)"
    modalities = ("llm", "vlm", "embedding")
    formats = ("gguf",)
    default_port = 1234
    install_strategy = "external_app"

    def detect(self) -> dict[str, Any]:
        binary = self._find_binary(("lms",))
        server_up = False
        try:
            with httpx.Client(trust_env=False, timeout=1.0) as hc:
                r = hc.get("http://127.0.0.1:1234/v1/models")
            server_up = r.status_code == 200
        except Exception:
            pass
        return self.status_dict(
            installed=bool(binary or server_up),
            binary_path=str(binary) if binary else None,
            version="server_running" if server_up else ("cli_detected" if binary else None),
            extra_caps={"server_reachable": server_up},
        )

    def build_launch_spec(
        self,
        model: dict[str, Any],
        port: int | None = None,
        gpu_layers: int | None = None,
        context_size: int | None = None,
        extra_args: list[str] | None = None,
        extra_env: dict[str, str] | None = None,
    ) -> LaunchSpec:
        binary = self._find_binary(("lms",))
        if not binary:
            raise RuntimeError("LM Studio 'lms' CLI not found.")
        use_port = port or self.default_port
        cmd = [str(binary), "server", "start", "--port", str(use_port), *(extra_args or [])]
        return LaunchSpec(
            runner_id=self.runner_id,
            command=cmd,
            endpoint_url=f"http://127.0.0.1:{use_port}",
            health_url=f"http://127.0.0.1:{use_port}/v1/models",
            port=use_port,
            env=dict(extra_env or {}),
        )


class CustomJsonRunnerAdapter(RunnerAdapter):
    """Declarative runner loaded from ~/.roshi-model-manager-mcp/custom_runners/*.json."""

    install_strategy = "custom"

    def __init__(self, cfg: ManagerConfig, spec: dict[str, Any]) -> None:
        super().__init__(cfg)
        self.spec = spec
        self.runner_id = str(spec["runner_id"])
        self.display_name = str(spec.get("display_name", self.runner_id))
        self.modalities = tuple(spec.get("modalities", ["llm"]))
        self.formats = tuple(spec.get("formats", ["custom"]))
        self.default_port = int(spec.get("default_port", 8090))

    def detect(self) -> dict[str, Any]:
        exe = str(self.spec.get("executable", ""))
        found = self._find_binary((exe,)) if exe else None
        exists = bool(found) or (Path(exe).exists() if exe else False)
        return self.status_dict(
            installed=exists,
            binary_path=str(found or exe) if exists else None,
            version="custom",
            extra_caps={"custom_spec": True},
        )

    def build_launch_spec(
        self,
        model: dict[str, Any],
        port: int | None = None,
        gpu_layers: int | None = None,
        context_size: int | None = None,
        extra_args: list[str] | None = None,
        extra_env: dict[str, str] | None = None,
    ) -> LaunchSpec:
        use_port = port or self.default_port
        template = self.spec.get("command_template") or [self.spec.get("executable", ""), "{model_path}"]
        mapping = {
            "model_path": str(model["file_path"]),
            "model_name": str(model["display_name"]),
            "port": str(use_port),
            "gpu_layers": str(99 if gpu_layers is None else gpu_layers),
            "context_size": str(context_size or 8192),
        }
        cmd = [str(part).format(**mapping) for part in template]
        if extra_args:
            cmd.extend(extra_args)
        health_path = str(self.spec.get("health_path", "/health"))
        return LaunchSpec(
            runner_id=self.runner_id,
            command=cmd,
            endpoint_url=f"http://127.0.0.1:{use_port}",
            health_url=f"http://127.0.0.1:{use_port}{health_path}",
            port=use_port,
            env={**(self.spec.get("env") or {}), **(extra_env or {})},
        )


BUILTIN_ADAPTER_CLASSES: tuple[type[RunnerAdapter], ...] = (
    LlamaCppAdapter,
    OllamaAdapter,
    OnnxRuntimeAdapter,
    TransformersAdapter,
    NemoSpeechAdapter,
    WhisperCppAdapter,
    StableDiffusionCppAdapter,
    ComfyUIAdapter,
    DiffusersAdapter,
    VllmAdapter,
    LmStudioAdapter,
)
