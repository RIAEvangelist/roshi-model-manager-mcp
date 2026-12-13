"""Multi-cache model discovery, SHA-256 deduplication, curated catalog, and task resolution."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

import httpx

from .config import ManagerConfig, normalize_task
from .db import ModelManagerDB

MODEL_EXTENSIONS: dict[str, str] = {
    ".gguf": "gguf",
    ".ggml": "ggml",
    ".onnx": "onnx",
    ".nemo": "nemo",
    ".safetensors": "safetensors",
    ".ckpt": "ckpt",
    ".pt": "pytorch",
    ".pth": "pytorch",
    ".bin": "pytorch",
}

QUANT_PATTERN = re.compile(
    r"(Q[2-8]_[01K](?:_[SML]|_XL)?|IQ[1-4]_(?:XXS|XS|S|M|NL)|FP16|BF16|FP8|F16|F32|INT8|INT4|AWQ|GPTQ|EXL2)",
    re.IGNORECASE,
)

SOURCE_PRIORITY: dict[str, int] = {
    "vault": 100,
    "ollama": 85,
    "huggingface": 80,
    "roshi_speech": 75,
    "roshi_transcription": 75,
    "comfyui": 70,
    "lmstudio": 65,
    "local": 50,
}

# Curated best-in-class local models across every modality for hardware-matched recommendations
CURATED_CATALOG: list[dict[str, Any]] = [
    # --- Decision & Eval Models (Jev / Luna / Google Decisions style, 100% local) ---
    {
        "curated_id": "modernbert-base-nli-onnx",
        "display_name": "ModernBERT-base NLI & Wake-Gate Decision Model (ONNX INT8, 8K ctx)",
        "modality": "decision",
        "task_tags": ["decision", "eval", "nli", "classify", "routing", "guardrail", "wake-gate", "cpu", "modernbert"],
        "format": "onnx",
        "compatible_runners": ["onnxruntime", "transformers"],
        "preferred_runner": "onnxruntime",
        "source_uri": "hf://onnx-community/ModernBERT-base-nli-ONNX:onnx/model_int8.onnx",
        "estimated_vram_mb": 320,
        "disk_gb": 0.14,
        "quality_tier": "high",
        "notes": "2025/2026 ModernBERT encoder pre-exported to ONNX INT8 (144 MB, 8,192-token context vs DeBERTa's 512 limit, 0 MiB GPU VRAM on CPU) for inline message routing, wake-gating, and zero-shot triage.",
    },
    {
        "curated_id": "deberta-v3-small-nli-onnx",
        "display_name": "DeBERTa-v3-small NLI & Wake-Gate Decision Model (ONNX INT8)",
        "modality": "decision",
        "task_tags": ["decision", "eval", "nli", "classify", "routing", "guardrail", "wake-gate", "cpu", "deberta"],
        "format": "onnx",
        "compatible_runners": ["onnxruntime", "transformers"],
        "preferred_runner": "onnxruntime",
        "source_uri": "hf://Xenova/nli-deberta-v3-small:onnx/model_int8.onnx",
        "estimated_vram_mb": 320,
        "disk_gb": 0.15,
        "quality_tier": "fast",
        "notes": "Classic DeBERTa-v3-small NLI pre-exported to ONNX INT8 (154 MB, 512-token context, 8-20ms CPU, 0 MiB GPU VRAM) for entailment, routing, and zero-shot triage.",
    },
    {
        "curated_id": "deberta-v3-large-nli-eval",
        "display_name": "DeBERTa-v3-large NLI & Zero-Shot Decision Model",
        "modality": "decision",
        "task_tags": ["decision", "eval", "nli", "classify", "hallucination", "luna", "routing", "guardrail"],
        "format": "onnx",
        "compatible_runners": ["onnxruntime", "transformers"],
        "preferred_runner": "onnxruntime",
        "source_uri": "hf://MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
        "estimated_vram_mb": 1200,
        "disk_gb": 0.9,
        "quality_tier": "high",
        "notes": "Galileo Luna-style DeBERTa encoder for millisecond local yes/no, entailment, routing & hallucination evals (CPU or GPU).",
    },
    {
        "curated_id": "hhem-v2-hallucination-eval",
        "display_name": "Vectara HHEM v2.1 Hallucination & Faithfulness Eval",
        "modality": "decision",
        "task_tags": ["decision", "eval", "hallucination", "rag", "luna", "judge"],
        "format": "safetensors",
        "compatible_runners": ["transformers", "onnxruntime"],
        "preferred_runner": "transformers",
        "source_uri": "hf://vectara/hallucination_evaluation_model",
        "estimated_vram_mb": 900,
        "disk_gb": 0.6,
        "quality_tier": "high",
        "notes": "Fast calibrated local RAG faithfulness / hallucination scoring model.",
    },
    {
        "curated_id": "qwen35-4b-decision-gguf",
        "display_name": "Qwen 3.5 4B (Q4_K_M — Fast Local Logprob Decision & Triage)",
        "modality": "decision",
        "task_tags": ["decision", "eval", "triage", "routing", "rubric", "calibrated", "jev", "llm", "json"],
        "format": "gguf",
        "compatible_runners": ["llama.cpp", "ollama"],
        "preferred_runner": "llama.cpp",
        "source_uri": "hf://unsloth/Qwen3.5-4B-GGUF",
        "estimated_vram_mb": 3200,
        "disk_gb": 2.7,
        "quality_tier": "high",
        "notes": "2026 256K-context small decision/JSON LLM ideal for single-pass calibrated logprob decisions and structured triage via llama.cpp.",
    },
    {
        "curated_id": "qwen3-reranker-4b-gguf",
        "display_name": "Qwen3 Reranker 4B (Q4_K_M — High-Precision Cross-Encoder & Faithfulness Judge)",
        "modality": "reranker",
        "task_tags": ["reranker", "rerank", "cross-encoder", "decision", "eval", "judge", "rag"],
        "format": "gguf",
        "compatible_runners": ["llama.cpp", "transformers"],
        "preferred_runner": "llama.cpp",
        "source_uri": "hf://mradermacher/Qwen3-Reranker-4B-GGUF",
        "estimated_vram_mb": 3000,
        "disk_gb": 2.5,
        "quality_tier": "flagship",
        "notes": "32K-context cross-encoder reranker & listwise faithfulness verifier for complex multi-message RAG and agent board routing.",
    },
    # --- LLMs & VLMs ---
    {
        "curated_id": "qwen35-9b-instruct-gguf",
        "display_name": "Qwen 3.5 9B (Q4_K_M — High-Reliability Local Synthesis & JSON LLM)",
        "modality": "llm",
        "task_tags": ["llm", "chat", "json", "reasoning", "instruct", "decision", "distillation"],
        "format": "gguf",
        "compatible_runners": ["llama.cpp", "ollama"],
        "preferred_runner": "llama.cpp",
        "source_uri": "hf://unsloth/Qwen3.5-9B-GGUF",
        "estimated_vram_mb": 6400,
        "disk_gb": 5.6,
        "quality_tier": "flagship",
        "notes": "Top-tier 2026 9B local LLM (256K context, strong IFEval & strict JSON/tool reliability) fitting comfortably alongside heavy workloads on 16-24 GB GPUs.",
    },
    {
        "curated_id": "gemma-4-12b-it-gguf",
        "display_name": "Gemma 4 12B Unified IT (Official Google QAT Q4_0 — Apache 2.0)",
        "modality": "llm",
        "task_tags": ["llm", "vlm", "chat", "json", "reasoning", "instruct", "decision"],
        "format": "gguf",
        "compatible_runners": ["llama.cpp", "ollama"],
        "preferred_runner": "llama.cpp",
        "source_uri": "hf://google/gemma-4-12B-it-qat-q4_0-gguf:gemma-4-12b-it-qat-q4_0.gguf",
        "estimated_vram_mb": 8200,
        "disk_gb": 6.5,
        "quality_tier": "flagship",
        "notes": "Official Google Quantization-Aware Trained (QAT) Gemma 4 12B (6.5 GB, Apache 2.0, 256K context, strong multi-step logic & schema formatting).",
    },
    {
        "curated_id": "gemma-4-e4b-it-gguf",
        "display_name": "Gemma 4 E4B IT (Official Google QAT Q4_0 — Fast Compact)",
        "modality": "decision",
        "task_tags": ["decision", "eval", "triage", "routing", "llm", "json", "calibrated"],
        "format": "gguf",
        "compatible_runners": ["llama.cpp", "ollama"],
        "preferred_runner": "llama.cpp",
        "source_uri": "hf://google/gemma-4-E4B-it-qat-q4_0-gguf:gemma-4-E4B_q4_0-it.gguf",
        "estimated_vram_mb": 5800,
        "disk_gb": 4.8,
        "quality_tier": "high",
        "notes": "Official Google QAT Gemma 4 E4B (4.8 GB, 128K ctx) — compact, fast local decision & synthesis model.",
    },
    {
        "curated_id": "gemma-4-26b-a4b-it-gguf",
        "display_name": "Gemma 4 26B-A4B MoE IT (MXFP4_MOE — 4.2B Active Params High-Speed MoE)",
        "modality": "llm",
        "task_tags": ["llm", "vlm", "chat", "reasoning", "coding", "decision"],
        "format": "gguf",
        "compatible_runners": ["llama.cpp", "ollama"],
        "preferred_runner": "llama.cpp",
        "source_uri": "hf://unsloth/gemma-4-26B-A4B-it-GGUF:gemma-4-26B-A4B-it-MXFP4_MOE.gguf",
        "estimated_vram_mb": 16800,
        "disk_gb": 15.4,
        "quality_tier": "flagship",
        "notes": "26B MoE with only 4.2B active parameters per token (native Blackwell MXFP4) — flagship 256K reasoning at small-model latency on 24 GB GPUs.",
    },
    {
        "curated_id": "qwen25-14b-instruct-gguf",
        "display_name": "Qwen 2.5 14B Instruct (Q4_K_M)",
        "modality": "llm",
        "task_tags": ["llm", "chat", "coding", "reasoning", "instruct"],
        "format": "gguf",
        "compatible_runners": ["llama.cpp", "ollama"],
        "preferred_runner": "llama.cpp",
        "source_uri": "hf://bartowski/Qwen2.5-14B-Instruct-GGUF",
        "estimated_vram_mb": 10500,
        "disk_gb": 9.0,
        "quality_tier": "high",
        "notes": "Balanced local general & coding LLM fitting comfortably in 12-24 GB VRAM.",
    },
    {
        "curated_id": "qwen25-coder-32b-q4",
        "display_name": "Qwen 2.5 Coder 32B Instruct (Q4_K_M)",
        "modality": "llm",
        "task_tags": ["llm", "coding", "code", "reasoning"],
        "format": "gguf",
        "compatible_runners": ["llama.cpp", "ollama"],
        "preferred_runner": "llama.cpp",
        "source_uri": "hf://bartowski/Qwen2.5-Coder-32B-Instruct-GGUF",
        "estimated_vram_mb": 21500,
        "disk_gb": 19.8,
        "quality_tier": "flagship",
        "notes": "Flagship local coding model sized for 24 GB GPUs (RTX 5090 / 4090 / 3090).",
    },
    {
        "curated_id": "qwen25-vl-7b-gguf",
        "display_name": "Qwen 2.5 VL 7B Instruct (GGUF)",
        "modality": "vlm",
        "task_tags": ["vlm", "vision", "ocr", "image-to-text"],
        "format": "gguf",
        "compatible_runners": ["llama.cpp", "ollama"],
        "preferred_runner": "llama.cpp",
        "source_uri": "hf://bartowski/Qwen_Qwen2.5-VL-7B-Instruct-GGUF",
        "estimated_vram_mb": 6500,
        "disk_gb": 5.4,
        "quality_tier": "high",
        "notes": "Local vision-language model for screenshot understanding, OCR, and document analysis.",
    },
    # --- Embeddings & Rerankers ---
    {
        "curated_id": "nomic-embed-text-v15",
        "display_name": "Nomic Embed Text v1.5 (GGUF / ONNX)",
        "modality": "embedding",
        "task_tags": ["embedding", "embed", "vector", "retrieval"],
        "format": "gguf",
        "compatible_runners": ["llama.cpp", "ollama", "onnxruntime"],
        "preferred_runner": "llama.cpp",
        "source_uri": "hf://nomic-ai/nomic-embed-text-v1.5-GGUF",
        "estimated_vram_mb": 350,
        "disk_gb": 0.14,
        "quality_tier": "fast",
        "notes": "Tiny, fast local embedding model ideal to keep pinned in memory.",
    },
    {
        "curated_id": "bge-reranker-v2-m3",
        "display_name": "BGE Reranker v2 M3",
        "modality": "reranker",
        "task_tags": ["reranker", "rerank", "cross-encoder", "decision"],
        "format": "gguf",
        "compatible_runners": ["llama.cpp", "onnxruntime", "transformers"],
        "preferred_runner": "llama.cpp",
        "source_uri": "hf://gpustack/bge-reranker-v2-m3-GGUF",
        "estimated_vram_mb": 900,
        "disk_gb": 0.6,
        "quality_tier": "high",
        "notes": "Multilingual cross-encoder reranker via llama-server --reranking or ONNX Runtime.",
    },
    # --- Speech: ASR, Diarization, TTS ---
    {
        "curated_id": "parakeet-tdt-v3",
        "display_name": "NVIDIA Parakeet TDT v3 (NeMo-Speech.cpp)",
        "modality": "asr",
        "task_tags": ["asr", "transcription", "stt", "parakeet", "nemo"],
        "format": "nemo",
        "compatible_runners": ["nemo-speech.cpp"],
        "preferred_runner": "nemo-speech.cpp",
        "source_uri": "nemo://parakeet-tdt",
        "estimated_vram_mb": 2200,
        "disk_gb": 1.2,
        "quality_tier": "flagship",
        "notes": "Ultra-fast, top-accuracy local GPU ASR via NeMo-Speech.cpp (shared with Roshi's Transcription MCP).",
    },
    {
        "curated_id": "whisper-large-v3-turbo",
        "display_name": "Whisper Large v3 Turbo (GGML/GGUF)",
        "modality": "asr",
        "task_tags": ["asr", "transcription", "stt", "whisper"],
        "format": "ggml",
        "compatible_runners": ["whisper.cpp"],
        "preferred_runner": "whisper.cpp",
        "source_uri": "hf://ggerganov/whisper.cpp",
        "estimated_vram_mb": 2400,
        "disk_gb": 1.6,
        "quality_tier": "high",
        "notes": "Multilingual fast local transcription via whisper.cpp.",
    },
    {
        "curated_id": "nemotron-sortformer-diarization",
        "display_name": "NVIDIA Nemotron-3 Diarization (Sortformer)",
        "modality": "diarization",
        "task_tags": ["diarization", "diarize", "speaker-id", "sortformer"],
        "format": "nemo",
        "compatible_runners": ["nemo-speech.cpp"],
        "preferred_runner": "nemo-speech.cpp",
        "source_uri": "nemo://sortformer",
        "estimated_vram_mb": 1600,
        "disk_gb": 0.5,
        "quality_tier": "flagship",
        "notes": "High-accuracy local speaker diarization via NeMo-Speech.cpp.",
    },
    {
        "curated_id": "kokoro-82m-onnx",
        "display_name": "Kokoro-82M Neural TTS (ONNX)",
        "modality": "tts",
        "task_tags": ["tts", "speech", "voice", "narration", "kokoro"],
        "format": "onnx",
        "compatible_runners": ["onnxruntime"],
        "preferred_runner": "onnxruntime",
        "source_uri": "hf://hexgrad/Kokoro-82M",
        "estimated_vram_mb": 350,
        "disk_gb": 0.35,
        "quality_tier": "fast",
        "notes": "Ultra-fast local ONNX TTS (~80-250ms warm; shared with Roshi's Speech MCP).",
    },
    {
        "curated_id": "qwen3-tts-17b",
        "display_name": "Qwen3-TTS 1.7B CustomVoice / Clone",
        "modality": "tts",
        "task_tags": ["tts", "speech", "voice-clone", "narration", "qwen3-tts"],
        "format": "safetensors",
        "compatible_runners": ["transformers"],
        "preferred_runner": "transformers",
        "source_uri": "hf://Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        "estimated_vram_mb": 5200,
        "disk_gb": 3.8,
        "quality_tier": "flagship",
        "notes": "Expressive studio-grade local GPU TTS with voice design & 3-second cloning.",
    },
    # --- Image Generation ---
    {
        "curated_id": "flux1-schnell-gguf",
        "display_name": "FLUX.1 Schnell (Q4_K / Q8_0 GGUF)",
        "modality": "image",
        "task_tags": ["image", "txt2img", "diffusion", "flux"],
        "format": "gguf",
        "compatible_runners": ["stable-diffusion.cpp", "comfyui", "diffusers"],
        "preferred_runner": "stable-diffusion.cpp",
        "source_uri": "hf://city96/FLUX.1-schnell-gguf",
        "estimated_vram_mb": 10500,
        "disk_gb": 7.5,
        "quality_tier": "high",
        "notes": "4-step fast photorealistic local image generation via stable-diffusion.cpp or ComfyUI.",
    },
    {
        "curated_id": "flux1-dev-gguf",
        "display_name": "FLUX.1 Dev (Q8_0 GGUF / FP8)",
        "modality": "image",
        "task_tags": ["image", "txt2img", "diffusion", "flux"],
        "format": "gguf",
        "compatible_runners": ["comfyui", "stable-diffusion.cpp", "diffusers"],
        "preferred_runner": "comfyui",
        "source_uri": "hf://city96/FLUX.1-dev-gguf",
        "estimated_vram_mb": 16500,
        "disk_gb": 12.7,
        "quality_tier": "flagship",
        "notes": "Flagship open-weight local image generator ideal for 24 GB VRAM.",
    },
    # --- Video Generation ---
    {
        "curated_id": "ltx-video-2b",
        "display_name": "LTX-Video 0.9.5 (Fast Local Video Generation)",
        "modality": "video",
        "task_tags": ["video", "txt2vid", "img2vid", "ltx"],
        "format": "safetensors",
        "compatible_runners": ["comfyui", "diffusers"],
        "preferred_runner": "comfyui",
        "source_uri": "hf://Lightricks/LTX-Video",
        "estimated_vram_mb": 11000,
        "disk_gb": 5.5,
        "quality_tier": "fast",
        "notes": "Real-time-class local text/image-to-video generation on 12-24 GB GPUs.",
    },
    {
        "curated_id": "wan21-t2v-14b-gguf",
        "display_name": "Wan 2.1 T2V 14B (Q4_K_M / FP8)",
        "modality": "video",
        "task_tags": ["video", "txt2vid", "img2vid", "wan"],
        "format": "gguf",
        "compatible_runners": ["comfyui", "diffusers"],
        "preferred_runner": "comfyui",
        "source_uri": "hf://city96/Wan2.1-T2V-14B-gguf",
        "estimated_vram_mb": 18500,
        "disk_gb": 10.5,
        "quality_tier": "flagship",
        "notes": "High-quality local video generation sized for 24 GB GPUs via ComfyUI.",
    },
    # --- Music & Sound Generation ---
    {
        "curated_id": "ace-step-v1-music",
        "display_name": "ACE-Step v1 (Full-Song Local Music Generation)",
        "modality": "music",
        "task_tags": ["music", "song", "melody", "ace-step", "audio-gen"],
        "format": "safetensors",
        "compatible_runners": ["diffusers", "comfyui"],
        "preferred_runner": "diffusers",
        "source_uri": "hf://ACE-Step/ACE-Step-v1-3.5B",
        "estimated_vram_mb": 9500,
        "disk_gb": 7.2,
        "quality_tier": "flagship",
        "notes": "Fast local vocal + instrumental music generation up to 4 minutes.",
    },
    {
        "curated_id": "stable-audio-open-1",
        "display_name": "Stable Audio Open 1.0 (Sound Effects & Audio)",
        "modality": "sound",
        "task_tags": ["sound", "sfx", "foley", "audio-gen", "music", "stable-audio"],
        "format": "safetensors",
        "compatible_runners": ["diffusers", "comfyui"],
        "preferred_runner": "diffusers",
        "source_uri": "hf://stabilityai/stable-audio-open-1.0",
        "estimated_vram_mb": 5500,
        "disk_gb": 4.8,
        "quality_tier": "high",
        "notes": "High-quality local stereo SFX, ambience, and short musical loops.",
    },
]


def compute_fast_fingerprint(path: Path, sample_bytes: int = 131072) -> str | None:
    """Hash file size + first 128 KB + last 128 KB for rapid duplicate screening."""
    try:
        st = path.stat()
        size = st.st_size
        h = hashlib.sha256()
        h.update(str(size).encode("ascii"))
        with path.open("rb") as f:
            h.update(f.read(sample_bytes))
            if size > sample_bytes:
                f.seek(max(0, size - sample_bytes))
                h.update(f.read(sample_bytes))
        return h.hexdigest()[:32]
    except OSError:
        return None


def compute_sha256(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str | None:
    try:
        h = hashlib.sha256()
        with path.open("rb") as f:
            while True:
                buf = f.read(chunk_size)
                if not buf:
                    break
                h.update(buf)
        return h.hexdigest()
    except OSError:
        return None


def infer_quantization(name: str) -> str | None:
    m = QUANT_PATTERN.search(name or "")
    return m.group(1).upper() if m else None


def infer_modality_and_tags(name: str, fmt: str, rel_hint: str = "") -> tuple[str, list[str], list[str]]:
    """Infer (modality, task_tags, compatible_runners) from filename, path, and format."""
    hay = f"{name} {rel_hint}".lower()

    if any(k in hay for k in ("sortformer", "diariz", "pyannote")):
        return ("diarization", ["diarization", "diarize", "speaker-id"], ["nemo-speech.cpp", "transformers"])
    if any(k in hay for k in ("parakeet", "nemotron-3.5", "whisper", "faster-whisper", "canary")):
        runners = ["nemo-speech.cpp"] if fmt == "nemo" or "parakeet" in hay or "nemotron" in hay else ["whisper.cpp", "transformers"]
        return ("asr", ["asr", "transcription", "stt"], runners)
    if any(k in hay for k in ("kokoro", "qwen3-tts", "piper", "f5-tts", "bark", "chatterbox", "xtts", "tts")):
        runners = ["onnxruntime"] if fmt == "onnx" or "kokoro" in hay else ["transformers"]
        return ("tts", ["tts", "speech", "voice", "narration"], runners)
    if any(k in hay for k in ("deberta", "luna", "hhem", "hallucination", "prometheus", "flow-judge", "nli", "decision", "jev", "guard", "classifier")):
        runners = ["onnxruntime", "transformers"] if fmt == "onnx" else (["llama.cpp", "ollama"] if fmt == "gguf" else ["transformers", "onnxruntime"])
        return ("decision", ["decision", "eval", "classify", "judge", "nli"], runners)
    if any(k in hay for k in ("rerank", "bge-reranker", "jina-reranker", "cross-encoder")):
        runners = ["llama.cpp", "onnxruntime", "transformers"] if fmt == "gguf" else ["onnxruntime", "transformers"]
        return ("reranker", ["reranker", "rerank", "cross-encoder", "decision"], runners)
    if any(k in hay for k in ("embed", "bge-", "e5-", "nomic-embed", "snowflake-arctic-embed", "mxbai-embed")):
        runners = ["llama.cpp", "ollama", "onnxruntime"] if fmt == "gguf" else ["onnxruntime", "transformers"]
        return ("embedding", ["embedding", "embed", "vector", "retrieval"], runners)
    if any(k in hay for k in ("wan2", "wan-", "ltx-video", "hunyuanvideo", "cogvideo", "mochi", "video")):
        runners = ["comfyui", "diffusers"]
        return ("video", ["video", "txt2vid", "img2vid"], runners)
    if any(k in hay for k in ("ace-step", "musicgen", "yue", "audiocraft", "music")):
        return ("music", ["music", "song", "audio-gen"], ["diffusers", "comfyui", "transformers"])
    if any(k in hay for k in ("stable-audio", "audioldm", "sfx", "sound-effect", "foley")):
        return ("sound", ["sound", "sfx", "audio-gen"], ["diffusers", "comfyui"])
    if any(k in hay for k in ("flux", "sdxl", "sd3", "stable-diffusion", "checkpoint", "unet", "lora", "vae", "z-image", "illustrious", "pony")):
        runners = ["stable-diffusion.cpp", "comfyui", "diffusers"] if fmt == "gguf" else ["comfyui", "diffusers", "stable-diffusion.cpp"]
        return ("image", ["image", "txt2img", "diffusion"], runners)
    if any(k in hay for k in ("-vl", "vision", "llava", "pixtral", "moondream", "minicpm-v", "internvl", "ocr")):
        runners = ["llama.cpp", "ollama", "lmstudio"] if fmt == "gguf" else ["transformers", "vllm"]
        return ("vlm", ["vlm", "vision", "ocr", "llm"], runners)

    # Fallback by format
    if fmt == "nemo":
        return ("asr", ["asr", "nemo"], ["nemo-speech.cpp"])
    if fmt == "ggml":
        return ("asr", ["asr", "whisper"], ["whisper.cpp"])
    if fmt == "onnx":
        return ("decision", ["onnx", "decision", "embedding"], ["onnxruntime"])
    if fmt in ("gguf", "ollama_blob"):
        tags = ["llm", "chat"]
        if any(k in hay for k in ("coder", "code", "starcoder", "codellama")):
            tags.append("coding")
        if any(k in hay for k in ("gemma", "qwen", "llama", "phi", "mistral")):
            tags.append("decision")
        return ("llm", tags, ["llama.cpp", "ollama", "lmstudio"])
    return ("llm", ["llm"], ["transformers", "vllm"])


def estimate_vram_mb(size_bytes: int, modality: str, fmt: str) -> int:
    """Estimate runtime GPU VRAM footprint in MiB from file size + KV/activation overhead."""
    if size_bytes <= 0:
        return 1024
    base_mb = max(128, int(size_bytes / (1024 * 1024)))
    if modality in ("embedding", "reranker", "tts", "diarization", "asr"):
        return int(base_mb * 1.25 + 256)
    if modality == "decision":
        return int(base_mb * 1.2 + 384)
    if modality in ("image", "video", "music", "sound"):
        return int(base_mb * 1.35 + 1024)
    if fmt in ("gguf", "ollama_blob"):
        # Weights + KV cache + compute buffer
        return int(base_mb * 1.22 + 768)
    return int(base_mb * 1.3 + 1024)


def _discover_scan_roots(cfg: ManagerConfig) -> list[tuple[str, Path]]:
    home = Path.home()
    local_app = Path(os.environ.get("LOCALAPPDATA") or (home / "AppData" / "Local"))
    candidates: list[tuple[str, Path]] = [
        ("vault", cfg.vault_dir),
        ("local", home / "models"),
        ("roshi_speech", home / ".cache" / "roshi-speech-mcp"),
        ("roshi_transcription", local_app / "NeMoSpeech" / "models"),
        ("roshi_transcription", home / ".cache" / "nemo-speech"),
        ("lmstudio", home / ".lmstudio" / "models"),
        ("lmstudio", home / ".cache" / "lm-studio" / "models"),
        ("comfyui", home / "ComfyUI" / "models"),
        ("comfyui", Path("C:/ComfyUI/models")),
    ]
    for extra in cfg.extra_scan_dirs:
        p = Path(extra).expanduser()
        candidates.append(("local", p))

    seen: set[str] = set()
    roots: list[tuple[str, Path]] = []
    for source, path in candidates:
        try:
            key = str(path.resolve()).lower()
        except Exception:
            key = str(path).lower()
        if key not in seen and path.exists() and path.is_dir():
            seen.add(key)
            roots.append((source, path))
    return roots


def _scan_ollama_models(db: ModelManagerDB) -> list[dict[str, Any]]:
    """Index Ollama models from ~/.ollama/models manifests + live Ollama API if running."""
    found: list[dict[str, Any]] = []
    ollama_root = Path(os.environ.get("OLLAMA_MODELS") or (Path.home() / ".ollama" / "models"))
    manifests_root = ollama_root / "manifests"
    blobs_root = ollama_root / "blobs"

    seen_names: set[str] = set()
    if manifests_root.exists():
        for mfile in manifests_root.rglob("*"):
            if not mfile.is_file():
                continue
            try:
                data = json.loads(mfile.read_text(encoding="utf-8"))
            except Exception:
                continue
            layers = data.get("layers") or []
            model_layer = None
            for layer in layers:
                if "model" in str(layer.get("mediaType", "")):
                    model_layer = layer
                    break
            if not model_layer:
                continue
            digest = str(model_layer.get("digest", ""))
            size_bytes = int(model_layer.get("size", 0))
            blob_name = digest.replace(":", "-")
            blob_path = blobs_root / blob_name
            rel_parts = mfile.relative_to(manifests_root).parts
            # registry / library / model / tag
            if len(rel_parts) >= 2:
                model_name = f"{rel_parts[-2]}:{rel_parts[-1]}"
                if len(rel_parts) >= 3 and rel_parts[-3] != "library":
                    model_name = f"{rel_parts[-3]}/{model_name}"
            else:
                model_name = mfile.name
            seen_names.add(model_name)

            sha256_hex = digest.split("sha256:", 1)[1] if digest.startswith("sha256:") else None
            modality, tags, runners = infer_modality_and_tags(model_name, "ollama_blob", "ollama")
            if "ollama" not in runners:
                runners.insert(0, "ollama")
            else:
                runners = ["ollama", *[r for r in runners if r != "ollama"]]
            file_path = blob_path if blob_path.exists() else mfile
            fp = compute_fast_fingerprint(file_path) if file_path.exists() else None
            rec = db.upsert_model(
                {
                    "display_name": model_name,
                    "modality": modality,
                    "task_tags": tags,
                    "format": "ollama_blob",
                    "compatible_runners": runners,
                    "preferred_runner": "ollama",
                    "file_path": str(file_path),
                    "size_bytes": size_bytes or (file_path.stat().st_size if file_path.exists() else 0),
                    "fast_fingerprint": fp,
                    "sha256": sha256_hex,
                    "quantization": infer_quantization(model_name),
                    "estimated_vram_mb": estimate_vram_mb(size_bytes, modality, "ollama_blob"),
                    "source": "ollama",
                    "metadata": {"ollama_name": model_name, "manifest_path": str(mfile)},
                }
            )
            found.append(rec)

    # Also query live Ollama API in case OLLAMA_MODELS is elsewhere
    try:
        with httpx.Client(trust_env=False, timeout=1.5) as hc:
            resp = hc.get("http://127.0.0.1:11434/api/tags")
        if resp.status_code == 200:
            for item in resp.json().get("models", []):
                name = str(item.get("name", ""))
                if not name or name in seen_names:
                    continue
                size_bytes = int(item.get("size", 0))
                details = item.get("details") or {}
                quant = details.get("quantization_level") or infer_quantization(name)
                modality, tags, runners = infer_modality_and_tags(name, "ollama_blob", "ollama")
                rec = db.upsert_model(
                    {
                        "display_name": name,
                        "modality": modality,
                        "task_tags": tags,
                        "format": "ollama_blob",
                        "compatible_runners": ["ollama", *[r for r in runners if r != "ollama"]],
                        "preferred_runner": "ollama",
                        "file_path": f"ollama://{name}",
                        "size_bytes": size_bytes,
                        "sha256": item.get("digest"),
                        "quantization": quant,
                        "estimated_vram_mb": estimate_vram_mb(size_bytes, modality, "ollama_blob"),
                        "source": "ollama_api",
                        "metadata": {"ollama_name": name, "details": details},
                    }
                )
                found.append(rec)
    except Exception:
        pass

    return found


def _scan_huggingface_cache(db: ModelManagerDB) -> list[dict[str, Any]]:
    """Index Hugging Face hub cached repositories cleanly without scanning thousands of tiny tokenizer files."""
    found: list[dict[str, Any]] = []
    hf_home = Path(os.environ.get("HF_HOME") or (Path.home() / ".cache" / "huggingface"))
    hub_dir = hf_home / "hub"
    if not hub_dir.exists():
        return found

    for repo_dir in hub_dir.iterdir():
        if not repo_dir.is_dir() or not repo_dir.name.startswith("models--"):
            continue
        repo_id = repo_dir.name[len("models--") :].replace("--", "/")
        snapshots_dir = repo_dir / "snapshots"
        if not snapshots_dir.exists():
            continue
        snaps = sorted([p for p in snapshots_dir.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime, reverse=True)
        if not snaps:
            continue
        latest = snaps[0]

        # Look for GGUF/ONNX single files first, otherwise index the snapshot directory as a whole model
        single_files: list[Path] = []
        total_weight_bytes = 0
        has_safetensors = False
        has_diffusers = (latest / "model_index.json").exists()
        for f in latest.rglob("*"):
            if not f.is_file():
                continue
            ext = f.suffix.lower()
            try:
                sz = f.stat().st_size
            except OSError:
                continue
            if ext in (".gguf", ".onnx", ".nemo") and sz >= 5 * 1024 * 1024:
                single_files.append(f)
            elif ext in (".safetensors", ".bin", ".pt", ".pth"):
                total_weight_bytes += sz
                if ext == ".safetensors":
                    has_safetensors = True

        if single_files:
            for sf in single_files:
                ext = sf.suffix.lower()
                fmt = MODEL_EXTENSIONS[ext]
                sz = sf.stat().st_size
                modality, tags, runners = infer_modality_and_tags(f"{repo_id}/{sf.name}", fmt, "huggingface")
                rec = db.upsert_model(
                    {
                        "display_name": f"{repo_id} ({sf.name})",
                        "modality": modality,
                        "task_tags": tags,
                        "format": fmt,
                        "compatible_runners": runners,
                        "preferred_runner": runners[0],
                        "file_path": str(sf.resolve()),
                        "size_bytes": sz,
                        "fast_fingerprint": compute_fast_fingerprint(sf),
                        "quantization": infer_quantization(sf.name) or infer_quantization(repo_id),
                        "estimated_vram_mb": estimate_vram_mb(sz, modality, fmt),
                        "source": "huggingface",
                        "metadata": {"hf_repo": repo_id, "snapshot": latest.name},
                    }
                )
                found.append(rec)
        elif total_weight_bytes >= 10 * 1024 * 1024:
            fmt = "diffusers" if has_diffusers else ("safetensors" if has_safetensors else "pytorch")
            modality, tags, runners = infer_modality_and_tags(repo_id, fmt, "huggingface")
            if has_diffusers and "diffusers" not in runners:
                runners.insert(0, "diffusers")
            rec = db.upsert_model(
                {
                    "display_name": repo_id,
                    "modality": modality,
                    "task_tags": tags,
                    "format": fmt,
                    "compatible_runners": runners,
                    "preferred_runner": runners[0],
                    "file_path": str(latest),
                    "size_bytes": total_weight_bytes,
                    "quantization": infer_quantization(repo_id),
                    "estimated_vram_mb": estimate_vram_mb(total_weight_bytes, modality, fmt),
                    "source": "huggingface",
                    "metadata": {"hf_repo": repo_id, "snapshot": latest.name, "is_directory": True},
                }
            )
            found.append(rec)
    return found


def scan_system_models(
    cfg: ManagerConfig,
    db: ModelManagerDB,
    extra_dirs: list[str] | None = None,
    compute_full_sha256: bool = False,
    prune_missing: bool = True,
) -> dict[str, Any]:
    """Scan all known local caches and vault directories non-destructively."""
    discovered: list[dict[str, Any]] = []
    scanned_roots: list[str] = []

    if prune_missing:
        pruned = db.prune_missing_files()
    else:
        pruned = 0

    # 1. Ollama & Hugging Face specialized scanners
    ollama_models = _scan_ollama_models(db)
    discovered.extend(ollama_models)
    hf_models = _scan_huggingface_cache(db)
    discovered.extend(hf_models)

    # 2. General filesystem roots (vault, ~/models, ComfyUI, LM Studio, Roshi caches, custom dirs)
    roots = _discover_scan_roots(cfg)
    if extra_dirs:
        for d in extra_dirs:
            p = Path(d).expanduser()
            if p.exists() and p.is_dir():
                roots.append(("local", p))

    skip_dir_names = {".git", "__pycache__", "node_modules", "venv", ".venv", "venv-quality", "site-packages"}
    min_size_bytes = 5 * 1024 * 1024  # ignore tiny config/test files < 5 MB

    for source, root in roots:
        scanned_roots.append(str(root))
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in skip_dir_names and not d.startswith("venv")]
            for fname in filenames:
                fpath = Path(dirpath) / fname
                ext = fpath.suffix.lower()
                if ext not in MODEL_EXTENSIONS:
                    continue
                try:
                    st = fpath.stat()
                except OSError:
                    continue
                if st.st_size < min_size_bytes:
                    continue
                fmt = MODEL_EXTENSIONS[ext]
                rel = str(fpath.relative_to(root))
                modality, tags, runners = infer_modality_and_tags(fname, fmt, f"{source} {rel}")
                fp = compute_fast_fingerprint(fpath)
                sha = compute_sha256(fpath) if compute_full_sha256 else None
                rec = db.upsert_model(
                    {
                        "display_name": fpath.stem,
                        "modality": modality,
                        "task_tags": tags,
                        "format": fmt,
                        "compatible_runners": runners,
                        "preferred_runner": runners[0],
                        "file_path": str(fpath),
                        "size_bytes": st.st_size,
                        "fast_fingerprint": fp,
                        "sha256": sha,
                        "quantization": infer_quantization(fname),
                        "estimated_vram_mb": estimate_vram_mb(st.st_size, modality, fmt),
                        "source": source,
                        "metadata": {"relative_path": rel, "scan_root": str(root)},
                    }
                )
                discovered.append(rec)

    # 3. Verify potential duplicates via SHA-256
    dup_groups = find_duplicate_models(db, verify_sha256=True)
    all_models = db.list_models(limit=1000)

    by_modality: dict[str, int] = {}
    total_bytes = 0
    for m in all_models:
        by_modality[m["modality"]] = by_modality.get(m["modality"], 0) + 1
        total_bytes += int(m["size_bytes"] or 0)

    db.add_event(
        "scan_completed",
        f"Indexed {len(all_models)} local models ({round(total_bytes / (1024**3), 2)} GB), {len(dup_groups)} duplicate groups.",
        {"count": len(all_models), "duplicates": len(dup_groups)},
    )
    return {
        "status": "ok",
        "total_models_indexed": len(all_models),
        "discovered_this_scan": len(discovered),
        "pruned_missing": pruned,
        "total_disk_gb": round(total_bytes / (1024**3), 2),
        "by_modality": by_modality,
        "scanned_roots": scanned_roots,
        "duplicate_groups_count": len(dup_groups),
        "duplicate_reclaimable_gb": round(
            sum(g["reclaimable_bytes"] for g in dup_groups) / (1024**3), 3
        ),
    }


def find_duplicate_models(db: ModelManagerDB, verify_sha256: bool = True) -> list[dict[str, Any]]:
    """Find exact duplicate model files across caches (ignoring already hardlinked inodes)."""
    models = db.list_models(limit=2000)
    buckets: dict[tuple[int, str], list[dict[str, Any]]] = {}
    for m in models:
        p = Path(m["file_path"])
        if not p.exists() or not p.is_file():
            continue
        sz = int(m["size_bytes"] or 0)
        fp = m.get("fast_fingerprint")
        if sz <= 0 or not fp:
            continue
        buckets.setdefault((sz, fp), []).append(m)

    dup_groups: list[dict[str, Any]] = []
    for (sz, fp), group in buckets.items():
        if len(group) < 2:
            continue
        # Confirm SHA-256 and check if files already share an inode (already hardlinked)
        by_sha: dict[str, list[dict[str, Any]]] = {}
        for m in group:
            p = Path(m["file_path"])
            sha = m.get("sha256")
            if verify_sha256 and not sha:
                sha = compute_sha256(p)
                if sha:
                    db.update_model_sha256(m["model_id"], sha)
                    m["sha256"] = sha
            key = sha or fp
            by_sha.setdefault(key, []).append(m)

        for sha_key, confirmed in by_sha.items():
            if len(confirmed) < 2:
                continue
            # Filter out files that are already hardlinked to the exact same inode
            distinct_inodes: list[dict[str, Any]] = []
            seen_inodes: set[tuple[int, int]] = set()
            confirmed.sort(key=lambda x: (-SOURCE_PRIORITY.get(x["source"], 0), x["file_path"]))
            for m in confirmed:
                try:
                    st = Path(m["file_path"]).stat()
                    ino_key = (st.st_dev, st.st_ino)
                    if ino_key in seen_inodes:
                        continue
                    seen_inodes.add(ino_key)
                except OSError:
                    pass
                distinct_inodes.append(m)

            if len(distinct_inodes) < 2:
                continue
            keeper = distinct_inodes[0]
            duplicates = distinct_inodes[1:]
            reclaimable = sz * len(duplicates)
            dup_groups.append(
                {
                    "sha256": sha_key,
                    "size_bytes": sz,
                    "size_gb": round(sz / (1024**3), 3),
                    "reclaimable_bytes": reclaimable,
                    "reclaimable_gb": round(reclaimable / (1024**3), 3),
                    "canonical_keep": {
                        "model_id": keeper["model_id"],
                        "display_name": keeper["display_name"],
                        "source": keeper["source"],
                        "file_path": keeper["file_path"],
                    },
                    "duplicates": [
                        {
                            "model_id": d["model_id"],
                            "display_name": d["display_name"],
                            "source": d["source"],
                            "file_path": d["file_path"],
                        }
                        for d in duplicates
                    ],
                }
            )
    dup_groups.sort(key=lambda g: -g["reclaimable_bytes"])
    return dup_groups


def deduplicate_models(
    db: ModelManagerDB,
    action: str = "hardlink",
    dry_run: bool = True,
    target_sha256: str | None = None,
) -> dict[str, Any]:
    """Deduplicate exact duplicate model files safely (dry_run=True by default)."""
    if action not in ("hardlink", "symlink", "delete_duplicate"):
        return {"status": "error", "error": f"Unsupported action '{action}'. Use hardlink, symlink, or delete_duplicate."}

    groups = find_duplicate_models(db, verify_sha256=True)
    if target_sha256:
        groups = [g for g in groups if g["sha256"].startswith(target_sha256)]

    actions: list[dict[str, Any]] = []
    reclaimed_bytes = 0

    for g in groups:
        keep_path = Path(g["canonical_keep"]["file_path"])
        for d in g["duplicates"]:
            dup_path = Path(d["file_path"])
            item: dict[str, Any] = {
                "sha256": g["sha256"][:16],
                "action": action,
                "keep_path": str(keep_path),
                "duplicate_path": str(dup_path),
                "duplicate_model_id": d["model_id"],
                "size_bytes": g["size_bytes"],
                "status": "planned" if dry_run else "pending",
            }
            if dry_run:
                actions.append(item)
                reclaimed_bytes += g["size_bytes"]
                continue

            try:
                if not keep_path.exists() or not dup_path.exists():
                    item["status"] = "skipped_missing"
                elif action == "delete_duplicate":
                    dup_path.unlink()
                    db.delete_model(d["model_id"])
                    item["status"] = "deleted"
                    reclaimed_bytes += g["size_bytes"]
                elif action == "hardlink":
                    tmp_backup = dup_path.with_suffix(dup_path.suffix + ".mm_dedup_bak")
                    dup_path.rename(tmp_backup)
                    try:
                        os.link(keep_path, dup_path)
                        tmp_backup.unlink()
                        item["status"] = "hardlinked"
                        reclaimed_bytes += g["size_bytes"]
                    except OSError as exc:
                        tmp_backup.rename(dup_path)
                        item["status"] = "failed_cross_device_or_perm"
                        item["error"] = str(exc)
                elif action == "symlink":
                    tmp_backup = dup_path.with_suffix(dup_path.suffix + ".mm_dedup_bak")
                    dup_path.rename(tmp_backup)
                    try:
                        os.symlink(keep_path, dup_path)
                        tmp_backup.unlink()
                        item["status"] = "symlinked"
                        reclaimed_bytes += g["size_bytes"]
                    except OSError as exc:
                        tmp_backup.rename(dup_path)
                        item["status"] = "failed_symlink_perm"
                        item["error"] = str(exc)
            except Exception as exc:
                item["status"] = "error"
                item["error"] = str(exc)
            actions.append(item)

    if not dry_run and actions:
        db.add_event(
            "deduplication_executed",
            f"Deduplicated {len(actions)} files via {action}, reclaimed {round(reclaimed_bytes / (1024**3), 3)} GB.",
            {"action": action, "reclaimed_bytes": reclaimed_bytes},
        )

    return {
        "status": "dry_run" if dry_run else "completed",
        "dry_run": dry_run,
        "action": action,
        "duplicate_groups": len(groups),
        "planned_or_executed_actions": actions,
        "reclaimable_gb": round(reclaimed_bytes / (1024**3), 3),
    }


def find_models_for_task(
    db: ModelManagerDB,
    task: str,
    vram_total_mb: int = 0,
    vram_free_mb: int = 0,
    preferred_runner: str | None = None,
    max_vram_mb: int | None = None,
) -> dict[str, Any]:
    """Answer 'do we have a local model for task X?' across running, installed, and curated catalogs."""
    modality, keywords = normalize_task(task)
    all_models = db.list_models(limit=1000)
    active_instances = db.list_instances(active_only=True)
    external_procs = db.list_external_processes()

    # Map model_id -> active managed instance
    running_by_model = {inst["model_id"]: inst for inst in active_instances}

    installed_matches: list[dict[str, Any]] = []
    running_matches: list[dict[str, Any]] = []

    tier_score = {"flagship": 40, "high": 30, "standard": 20, "fast": 15}
    for m in all_models:
        score = 0
        if m["modality"] == modality:
            score += 100
        tags = set(m.get("task_tags") or [])
        name_low = m["display_name"].lower()
        for kw in keywords:
            if kw in tags:
                score += 35
            if kw in name_low:
                score += 15
        if score == 0:
            continue

        if preferred_runner and preferred_runner in (m.get("compatible_runners") or []):
            score += 20

        est_vram = int(m.get("estimated_vram_mb") or 0)
        fits_total = (vram_total_mb == 0) or (est_vram <= max(0, vram_total_mb - 512))
        fits_free = (vram_free_mb == 0) or (est_vram <= max(0, vram_free_mb - 512))
        if max_vram_mb is not None and est_vram > max_vram_mb:
            continue
        if fits_free:
            score += 25
        elif fits_total:
            score += 10
        score += tier_score.get(m.get("quality_tier", "standard"), 15)

        entry = {
            **m,
            "match_score": score,
            "fits_current_free_vram": fits_free,
            "fits_total_gpu_vram": fits_total,
            "running_instance": running_by_model.get(m["model_id"]),
        }
        if m["model_id"] in running_by_model:
            running_matches.append(entry)
        installed_matches.append(entry)

    installed_matches.sort(key=lambda x: (-x["match_score"], x["estimated_vram_mb"]))
    running_matches.sort(key=lambda x: -x["match_score"])

    # Also check external processes that match the task (e.g. running roshi-speech-mcp for TTS)
    external_matches: list[dict[str, Any]] = []
    kind_modalities = {
        "roshi-speech-mcp": {"tts"},
        "nemo-speech.cpp": {"asr", "diarization"},
        "ollama": {"llm", "vlm", "decision", "embedding"},
        "llama.cpp": {"llm", "vlm", "decision", "embedding", "reranker"},
        "comfyui": {"image", "video", "music", "sound"},
        "whisper.cpp": {"asr"},
        "stable-diffusion.cpp": {"image"},
    }
    ollama_has_models: bool | None = None
    for ext in external_procs:
        kind = ext.get("detected_kind", "")
        if modality not in kind_modalities.get(kind, set()):
            continue
        if kind == "ollama":
            # Avoid false-positive availability when ollama.exe is running with 0 pulled models
            if ollama_has_models is None:
                ollama_has_models = any(m.get("source") == "ollama" for m in all_models)
                if not ollama_has_models:
                    ep = (ext.get("endpoint_url") or "http://127.0.0.1:11434").rstrip("/")
                    try:
                        with httpx.Client(trust_env=False, timeout=0.6) as hc:
                            r = hc.get(f"{ep}/api/tags")
                            if r.status_code == 200:
                                ollama_has_models = bool(r.json().get("models"))
                    except Exception:
                        ollama_has_models = False
            if not ollama_has_models:
                continue
        external_matches.append(ext)

    # Curated hardware-matched recommendations
    curated_matches: list[dict[str, Any]] = []
    for c in CURATED_CATALOG:
        c_score = 0
        if c["modality"] == modality:
            c_score += 100
        if any(kw in c["task_tags"] for kw in keywords):
            c_score += 30
        if c_score == 0:
            continue
        est = int(c["estimated_vram_mb"])
        fits_total = (vram_total_mb == 0) or (est <= max(0, vram_total_mb - 512))
        if max_vram_mb is not None and est > max_vram_mb:
            continue
        curated_matches.append(
            {
                **c,
                "fits_total_gpu_vram": fits_total,
                "fits_current_free_vram": (vram_free_mb == 0) or (est <= max(0, vram_free_mb - 512)),
                "match_score": c_score + (20 if fits_total else -30),
            }
        )
    curated_matches.sort(key=lambda x: (-x["match_score"], x["estimated_vram_mb"]))

    if running_matches:
        availability = "running"
    elif installed_matches:
        availability = "installed_ready_to_start"
    elif external_matches:
        availability = "running_external_service"
    else:
        availability = "not_installed"

    return {
        "task_query": task,
        "resolved_modality": modality,
        "keywords": keywords,
        "availability": availability,
        "running_managed_models": running_matches[:10],
        "running_external_matches": external_matches[:10],
        "installed_candidates": installed_matches[:15],
        "recommended_to_install": curated_matches[:8],
    }
