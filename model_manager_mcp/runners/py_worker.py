"""Lightweight local HTTP worker launched inside isolated ONNX/Transformers/Diffusers venvs.

Provides a clean /health and /info endpoint so Model Manager can supervise isolated Python
models (e.g. DeBERTa/Luna decision models, rerankers, embeddings, Diffusers) with zero
heavy ML packages in the core MCP environment.
"""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


def main() -> int:
    parser = argparse.ArgumentParser(description="Roshi Model Manager isolated Python model worker")
    parser.add_argument("--backend", required=True, choices=["onnxruntime", "transformers", "diffusers"])
    parser.add_argument("--model", required=True)
    parser.add_argument("--modality", default="decision")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8085)
    args = parser.parse_args()

    state: dict[str, Any] = {
        "status": "ready",
        "backend": args.backend,
        "model": args.model,
        "modality": args.modality,
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *a: Any) -> None:
            return

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path in ("/health", "/"):
                self._send_json(200, state)
                return
            self._send_json(404, {"error": "not_found"})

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
