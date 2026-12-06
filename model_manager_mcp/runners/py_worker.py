"""Lightweight local HTTP inference worker launched inside isolated ONNX/Transformers/Diffusers venvs.

Provides clean OpenAI / Cohere-compatible local endpoints so Model Manager can supervise
isolated Python models (DeBERTa/ModernBERT/HHEM decision models, cross-encoder rerankers,
and text embeddings) with zero heavy ML packages in the core MCP environment:

  - GET  /health, /info
  - POST /v1/embeddings   {"input": "..." | ["..."], "normalize": true}
  - POST /v1/rerank       {"query": "...", "documents": ["..."], "top_n": 10}
  - POST /v1/classify     {"premise": "...", "hypothesis": "..."}
                          | {"pairs": [{"premise": "...", "hypothesis": "..."}]}
                          | {"text": "...", "labels": ["..."], "hypothesis_template": "..."}
"""

from __future__ import annotations

import argparse
import json
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _softmax(vals: list[float]) -> list[float]:
    if not vals:
        return []
    m = max(vals)
    exps = [math.exp(v - m) for v in vals]
    s = sum(exps) or 1.0
    return [e / s for e in exps]


def _resolve_model_dir_and_onnx(model_path: str) -> tuple[Path, Path | None]:
    p = Path(model_path).expanduser().resolve()
    if p.is_file():
        return (p.parent, p if p.suffix.lower() == ".onnx" else None)
    if p.is_dir():
        for name in (
            "model_quantized.onnx",
            "model_int8.onnx",
            "model_q4.onnx",
            "model.onnx",
            "onnx/model_quantized.onnx",
            "onnx/model_int8.onnx",
            "onnx/model.onnx",
        ):
            cand = p / name
            if cand.is_file():
                return (p, cand)
        onnx_files = sorted(p.rglob("*.onnx"))
        if onnx_files:
            return (p, onnx_files[0])
    return (p, None)


def _load_id2label(model_dir: Path) -> dict[int, str]:
    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        return {}
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        raw = cfg.get("id2label") or {}
        return {int(k): str(v) for k, v in raw.items()}
    except Exception:
        return {}


class InferenceEngine:
    """Unified lazy/eager inference engine for ONNX Runtime and HuggingFace Transformers."""

    def __init__(self, backend: str, model_path: str, modality: str, device: str = "auto") -> None:
        self.backend = backend
        self.model_path = model_path
        self.modality = modality
        self.device = device
        self.model_dir, self.onnx_file = _resolve_model_dir_and_onnx(model_path)
        self.id2label = _load_id2label(self.model_dir)
        self.providers: list[str] = []
        self.loaded = False
        self.load_error: str | None = None
        self._tokenizer: Any = None
        self._session: Any = None
        self._input_names: set[str] = set()
        self._torch_model: Any = None
        self._torch_device: str = "cpu"

    def ensure_loaded(self) -> None:
        if self.loaded:
            return
        if self.backend == "onnxruntime":
            self._load_onnx()
        elif self.backend == "transformers":
            self._load_transformers()
        else:
            raise RuntimeError(f"Inference endpoints are not enabled for backend '{self.backend}'.")
        self.loaded = True

    def _select_ort_providers(self, available: list[str]) -> list[str]:
        dev = (self.device or "auto").lower()
        if dev == "cpu":
            return ["CPUExecutionProvider"]
        if dev == "cuda":
            return [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available] or ["CPUExecutionProvider"]
        if dev in ("dml", "directml"):
            return [p for p in ("DmlExecutionProvider", "CPUExecutionProvider") if p in available] or ["CPUExecutionProvider"]
        # auto: prefer CUDA -> DirectML -> CoreML -> CPU
        ordered = [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CoreMLExecutionProvider", "CPUExecutionProvider") if p in available]
        return ordered or ["CPUExecutionProvider"]

    def _load_onnx(self) -> None:
        import onnxruntime as ort
        from transformers import AutoTokenizer

        if not self.onnx_file or not self.onnx_file.is_file():
            raise RuntimeError(f"No .onnx model file found at '{self.model_path}'.")
        tok_dir = self.model_dir
        if not (tok_dir / "tokenizer.json").exists() and not (tok_dir / "tokenizer_config.json").exists():
            if (tok_dir.parent / "tokenizer.json").exists() or (tok_dir.parent / "tokenizer_config.json").exists():
                tok_dir = tok_dir.parent
        self._tokenizer = AutoTokenizer.from_pretrained(str(tok_dir))
        avail = ort.get_available_providers()
        wanted = self._select_ort_providers(avail)
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(str(self.onnx_file), sess_options=opts, providers=wanted)
        self.providers = list(self._session.get_providers())
        self._input_names = {inp.name for inp in self._session.get_inputs()}

    def _load_transformers(self) -> None:
        import torch
        from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

        dev = (self.device or "auto").lower()
        if dev == "cpu":
            self._torch_device = "cpu"
        elif dev == "cuda" and torch.cuda.is_available():
            self._torch_device = "cuda"
        else:
            self._torch_device = "cuda" if torch.cuda.is_available() else "cpu"

        self._tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))
        if self.modality == "embedding":
            self._torch_model = AutoModel.from_pretrained(str(self.model_dir), trust_remote_code=True)
        else:
            self._torch_model = AutoModelForSequenceClassification.from_pretrained(str(self.model_dir), trust_remote_code=True)
        self._torch_model.to(self._torch_device)
        self._torch_model.eval()
        if not self.id2label and hasattr(self._torch_model.config, "id2label"):
            self.id2label = {int(k): str(v) for k, v in (self._torch_model.config.id2label or {}).items()}
        self.providers = [f"torch:{self._torch_device}"]

    def embed(self, texts: list[str], normalize: bool = True, max_length: int = 512) -> list[list[float]]:
        import numpy as np

        self.ensure_loaded()
        if not texts:
            return []
        if self.backend == "onnxruntime":
            enc = self._tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="np",
            )
            feed = {k: v.astype(np.int64) for k, v in enc.items() if k in self._input_names}
            outputs = self._session.run(None, feed)
            hidden = outputs[0]
            if hidden.ndim == 3:
                mask = enc["attention_mask"][:, :, None].astype(np.float32)
                pooled = (hidden * mask).sum(axis=1) / np.clip(mask.sum(axis=1), 1e-9, None)
            else:
                pooled = hidden.astype(np.float32)
        else:
            import torch

            enc = self._tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(self._torch_device) for k, v in enc.items()}
            with torch.no_grad():
                out = self._torch_model(**enc)
                if hasattr(out, "last_hidden_state"):
                    mask = enc["attention_mask"].unsqueeze(-1).float()
                    pooled = ((out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)).cpu().numpy()
                else:
                    pooled = out[0].cpu().numpy()

        if normalize:
            norms = np.linalg.norm(pooled, axis=1, keepdims=True)
            pooled = pooled / np.clip(norms, 1e-9, None)
        return [row.astype(float).tolist() for row in pooled]

    def _score_pairs_logits(self, pairs: list[tuple[str, str]], max_length: int = 512) -> list[list[float]]:
        import numpy as np

        self.ensure_loaded()
        if not pairs:
            return []
        a_list = [p[0] for p in pairs]
        b_list = [p[1] for p in pairs]
        if self.backend == "onnxruntime":
            enc = self._tokenizer(
                a_list,
                b_list,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="np",
            )
            feed = {k: v.astype(np.int64) for k, v in enc.items() if k in self._input_names}
            outputs = self._session.run(None, feed)
            logits = outputs[0]
        else:
            import torch

            enc = self._tokenizer(
                a_list,
                b_list,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(self._torch_device) for k, v in enc.items()}
            with torch.no_grad():
                out = self._torch_model(**enc)
                logits = out.logits.cpu().numpy()

        if logits.ndim == 1:
            return [[float(x)] for x in logits]
        return [[float(v) for v in row] for row in logits]

    def rerank(self, query: str, documents: list[str], top_n: int | None = None, max_length: int = 512) -> list[dict[str, Any]]:
        if not documents:
            return []
        raw_logits = self._score_pairs_logits([(query, doc) for doc in documents], max_length=max_length)
        results: list[dict[str, Any]] = []
        for idx, (doc, row) in enumerate(zip(documents, raw_logits)):
            if len(row) == 1:
                score = _sigmoid(row[0])
            else:
                probs = _softmax(row)
                ent_idx = self._find_entailment_index(len(row))
                score = probs[ent_idx] if ent_idx is not None else probs[-1]
            results.append(
                {
                    "index": idx,
                    "relevance_score": round(float(score), 6),
                    "document": {"text": doc},
                }
            )
        results.sort(key=lambda r: -r["relevance_score"])
        if top_n is not None and top_n > 0:
            results = results[:top_n]
        return results

    def _find_entailment_index(self, num_classes: int) -> int | None:
        for idx, lbl in self.id2label.items():
            low = lbl.lower()
            if "entail" in low or low in ("consistent", "faithful", "yes", "true", "positive", "relevant"):
                return idx
        return 0 if num_classes == 3 else (num_classes - 1 if num_classes >= 2 else None)

    def _find_contradiction_index(self) -> int | None:
        for idx, lbl in self.id2label.items():
            low = lbl.lower()
            if "contra" in low or low in ("hallucinated", "inconsistent", "no", "false", "negative", "irrelevant"):
                return idx
        return None

    def classify_pairs(self, pairs: list[tuple[str, str]], max_length: int = 512) -> list[dict[str, Any]]:
        raw_logits = self._score_pairs_logits(pairs, max_length=max_length)
        out: list[dict[str, Any]] = []
        for row in raw_logits:
            if len(row) == 1:
                p = _sigmoid(row[0])
                out.append(
                    {
                        "score": round(float(p), 6),
                        "label": "entailment" if p >= 0.5 else "contradiction",
                        "probabilities": {"positive": round(float(p), 6), "negative": round(float(1.0 - p), 6)},
                    }
                )
                continue
            probs = _softmax(row)
            label_probs: dict[str, float] = {}
            for i, p in enumerate(probs):
                name = self.id2label.get(i, f"label_{i}").lower()
                label_probs[name] = round(float(p), 6)
            best_i = max(range(len(probs)), key=lambda i: probs[i])
            best_lbl = self.id2label.get(best_i, f"label_{best_i}").lower()
            ent_i = self._find_entailment_index(len(row))
            con_i = self._find_contradiction_index()
            if ent_i is not None and con_i is not None:
                # Calibrated binary entailment vs contradiction probability (standard zero-shot NLI formulation)
                pair_probs = _softmax([row[ent_i], row[con_i]])
                cal_score = pair_probs[0]
            elif ent_i is not None:
                cal_score = probs[ent_i]
            else:
                cal_score = probs[best_i]
            out.append(
                {
                    "score": round(float(cal_score), 6),
                    "label": best_lbl,
                    "probabilities": label_probs,
                }
            )
        return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Roshi Model Manager isolated Python model worker")
    parser.add_argument("--backend", required=True, choices=["onnxruntime", "transformers", "diffusers"])
    parser.add_argument("--model", required=True)
    parser.add_argument("--modality", default="decision")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "dml"])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8085)
    parser.add_argument("--eager", action="store_true", help="Load model weights immediately on startup")
    args = parser.parse_args()

    engine = InferenceEngine(args.backend, args.model, args.modality, device=args.device)
    if args.eager:
        try:
            engine.ensure_loaded()
        except Exception as exc:
            engine.load_error = str(exc)

    def _status_payload() -> dict[str, Any]:
        return {
            "status": "ready",
            "backend": args.backend,
            "model": args.model,
            "modality": args.modality,
            "device": args.device,
            "loaded": engine.loaded,
            "providers": engine.providers,
            "load_error": engine.load_error,
            "endpoints": ["/health", "/info", "/v1/embeddings", "/v1/rerank", "/v1/classify"],
        }

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *a: Any) -> None:
            return

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length <= 0:
                return {}
            raw = self.rfile.read(min(length, 8 * 1024 * 1024))
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("JSON body must be an object.")
            return data

        def do_GET(self) -> None:
            if self.path in ("/health", "/", "/info"):
                self._send_json(200, _status_payload())
                return
            self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            try:
                body = self._read_json()
                max_len = int(body.get("max_length") or 512)

                if self.path in ("/v1/embeddings", "/embeddings"):
                    inp = body.get("input", [])
                    texts = [inp] if isinstance(inp, str) else [str(x) for x in (inp or [])]
                    normalize = bool(body.get("normalize", True))
                    vecs = engine.embed(texts, normalize=normalize, max_length=max_len)
                    self._send_json(
                        200,
                        {
                            "object": "list",
                            "model": args.model,
                            "data": [
                                {"object": "embedding", "index": i, "embedding": v}
                                for i, v in enumerate(vecs)
                            ],
                        },
                    )
                    return

                if self.path in ("/v1/rerank", "/rerank"):
                    query = str(body.get("query") or "")
                    docs = [str(d) for d in (body.get("documents") or [])]
                    top_n = body.get("top_n")
                    res = engine.rerank(query, docs, top_n=int(top_n) if top_n is not None else None, max_length=max_len)
                    self._send_json(200, {"model": args.model, "results": res})
                    return

                if self.path in ("/v1/classify", "/classify", "/v1/score"):
                    if "labels" in body and "text" in body:
                        text = str(body.get("text") or "")
                        labels = [str(l) for l in (body.get("labels") or [])]
                        tpl = str(body.get("hypothesis_template") or "This text is about {}.")
                        pairs = [(text, tpl.format(lbl)) for lbl in labels]
                        scored = engine.classify_pairs(pairs, max_length=max_len)
                        ranked = sorted(
                            [{"label": lbl, **sc} for lbl, sc in zip(labels, scored)],
                            key=lambda x: -x["score"],
                        )
                        self._send_json(200, {"model": args.model, "results": ranked})
                        return

                    raw_pairs = body.get("pairs")
                    if isinstance(raw_pairs, list):
                        pairs = [
                            (str(p.get("premise") or p.get("text") or ""), str(p.get("hypothesis") or p.get("query") or ""))
                            for p in raw_pairs
                            if isinstance(p, dict)
                        ]
                        scored = engine.classify_pairs(pairs, max_length=max_len)
                        self._send_json(200, {"model": args.model, "results": scored})
                        return

                    premise = str(body.get("premise") or body.get("text") or "")
                    hypothesis = str(body.get("hypothesis") or body.get("query") or "")
                    scored = engine.classify_pairs([(premise, hypothesis)], max_length=max_len)
                    self._send_json(200, {"model": args.model, "result": scored[0] if scored else None})
                    return

                self._send_json(404, {"error": "not_found"})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
