"""The local browser-demo server (scripts/serve_web.py): loopback only, serves the page and an
allow-list of model files, nothing else (no .pt checkpoints, no directory listings, no tests)."""

import functools
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts import serve_web  # noqa: E402


@pytest.fixture(scope="module")
def base():
    handler = functools.partial(serve_web.Handler, directory=str(serve_web.WEB))
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def get(url):
    try:
        with urllib.request.urlopen(url, timeout=10) as r:
            return r.status, r.headers, r.read()   # case-insensitive headers
    except urllib.error.HTTPError as e:
        return e.code, e.headers, b""


def test_page_served_with_isolation_headers(base):
    status, headers, body = get(base + "/index.html")
    assert status == 200 and b"LOCAL ONLY" in body
    assert headers["Cross-Origin-Opener-Policy"] == "same-origin"
    assert headers["Cross-Origin-Embedder-Policy"] == "require-corp"
    assert headers["Cache-Control"] == "no-store"
    assert b"connect-src 'self'" in body           # CSP: the page can only talk to this server
    assert get(base + "/")[0] == 200                # "/" is the page itself, not a listing
    status, headers, _ = get(base + "/features.js")
    assert status == 200 and headers["Content-Type"].startswith("text/javascript")


@pytest.mark.parametrize("path", ["/models/patient.pt", "/models/combined.pt", "/models/patient.int8.onnx",
                                  "/models/", "/models/../models/patient.pt", "/tests/parity.mjs",
                                  "/tests/", "/node_modules/"])
def test_nothing_else_is_served(base, path):
    status, _, body = get(base + path)
    assert status == 404, path
    assert b"patient.pt" not in body


def test_model_allow_list():
    assert set(serve_web.MODEL_FILES) == {
        "/models/patient.onnx", "/models/patient.onnx.json",
        "/models/mediapipe/hand_landmarker.task", "/models/mediapipe/pose_landmarker_lite.task"}
    h = serve_web.Handler.__new__(serve_web.Handler)
    assert h.translate_path("/models/patient.onnx?v=1") == str(serve_web.MODELS_DIR / "patient.onnx")


def test_refuses_non_loopback(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["serve_web", "--host", "0.0.0.0"])
    with pytest.raises(SystemExit, match="local demo only"):
        serve_web.main()
