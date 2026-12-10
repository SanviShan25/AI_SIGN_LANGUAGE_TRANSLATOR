"""Serve the browser demo (web/) on localhost only.

    make web                     # installs the JS libraries, exports the model, then runs this
    python -m scripts.serve_web  # http://127.0.0.1:8080

The server only hands out files: web/ (page, code, libraries in web/node_modules) and four model
files from models/ (patient.onnx + .json and the two MediaPipe .task files). All processing
happens in the browser tab; nothing is uploaded (the page's Content-Security-Policy only allows
connections back to this server). It refuses to listen on anything but a loopback address,
because the ONNX weights are trained on ASL Citizen data and must not be shared before the
licence is checked.
"""

from __future__ import annotations

import argparse
import functools
import http.server
from pathlib import Path

from core.config import MODELS_DIR, ROOT

WEB = ROOT / "web"
MODEL_FILES = {  # URL path -> file (nothing else under models/ is served)
    "/models/patient.onnx": MODELS_DIR / "patient.onnx",
    "/models/patient.onnx.json": MODELS_DIR / "patient.onnx.json",
    "/models/mediapipe/hand_landmarker.task": MODELS_DIR / "mediapipe" / "hand_landmarker.task",
    "/models/mediapipe/pose_landmarker_lite.task": MODELS_DIR / "mediapipe" / "pose_landmarker_lite.task",
}
LOOPBACK = {"127.0.0.1", "localhost", "::1"}


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map,
                      ".mjs": "text/javascript", ".js": "text/javascript", ".wasm": "application/wasm",
                      ".onnx": "application/octet-stream", ".task": "application/octet-stream",
                      ".json": "application/json"}

    def translate_path(self, path: str) -> str:
        clean = path.split("?", 1)[0].split("#", 1)[0]
        if clean in MODEL_FILES:
            return str(MODEL_FILES[clean])
        if clean.startswith("/models/") or clean.startswith("/tests/"):
            return str(WEB / "__not_served__")
        return super().translate_path(path)

    def list_directory(self, path):
        self.send_error(404)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        super().end_headers()

    def log_message(self, fmt, *args):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()
    if args.host not in LOOPBACK:
        raise SystemExit("local demo only: --host must be 127.0.0.1 / localhost / ::1")
    missing = [str(p.relative_to(ROOT)) for p in MODEL_FILES.values() if not p.exists()]
    if not (WEB / "node_modules").exists():
        missing.append("web/node_modules (cd web && npm install)")
    if missing:
        raise SystemExit("missing: " + ", ".join(missing) + "  (run `make web`)")
    handler = functools.partial(Handler, directory=str(WEB))
    with http.server.ThreadingHTTPServer((args.host, args.port), handler) as httpd:
        print(f"browser demo: http://{args.host}:{args.port}  (local only, Ctrl+C to stop)")
        httpd.serve_forever()


if __name__ == "__main__":
    main()
