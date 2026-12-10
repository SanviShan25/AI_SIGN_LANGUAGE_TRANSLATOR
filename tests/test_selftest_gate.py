"""The browser demo's ?selftest mode (auto-answers prompts) must only switch on when the page is
served from a loopback host AND the test runner started the server with SIGN_WEB_SELFTEST=1.
Everywhere else it is ignored and nothing is shown (web/selftest.js, scripts/serve_web.py)."""

import functools
import json
import shutil
import subprocess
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

NODE = shutil.which("node")
ON = {"ok": True, "body": {"selftest": True}}
OFF = {"ok": False, "body": None}  # server without SIGN_WEB_SELFTEST: 404

# (url, server answer, expected enabled, flag endpoint may be asked)
CASES = [
    ("http://127.0.0.1:8080/?selftest", ON, True, True),
    ("http://localhost:8080/index.html?selftest=1", ON, True, True),
    ("http://[::1]:8080/?selftest", ON, True, True),
    ("http://LOCALHOST:8080/?selftest", ON, True, True),
    ("http://127.0.0.1:8080/", ON, False, False),                 # no ?selftest
    ("http://127.0.0.1:8080/?other=1", ON, False, False),
    ("http://127.0.0.1:8080/?selftest", OFF, False, True),        # env flag not set: 404
    ("https://example.org/?selftest", ON, False, False),          # not localhost
    ("http://192.168.1.20:8080/?selftest", ON, False, False),     # LAN address
    ("http://127.0.0.1.nip.io:8080/?selftest", ON, False, False),  # looks local, is not
    ("http://localhost.example.org/?selftest", ON, False, False),
    ("file:///tmp/web/index.html?selftest", ON, False, False),
    ("http://127.0.0.1:8080/?selftest", {"ok": True, "body": {"selftest": "true"}}, False, True),
    ("http://127.0.0.1:8080/?selftest", {"ok": True, "body": {"selftest": 1}}, False, True),
    ("http://127.0.0.1:8080/?selftest", {"ok": True, "body": None}, False, True),
    ("http://127.0.0.1:8080/?selftest", "throw", False, True),
    ("http://127.0.0.1:8080/?selftest", "badjson", False, True),
]


@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_gate_in_browser_code(tmp_path):
    job = tmp_path / "cases.json"
    job.write_text(json.dumps([{"href": u, "response": r} for u, r, _, _ in CASES]))
    out = subprocess.run([NODE, str(ROOT / "web" / "tests" / "selftest_gate.mjs"), str(job)],
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    res = json.loads(out.stdout)
    for (url, resp, enabled, may_fetch), r in zip(CASES, res):
        assert r["enabled"] is enabled, (url, resp)
        if not may_fetch:
            assert r["fetched"] == 0, f"{url}: must not even ask the server"


def test_app_only_uses_the_gate():
    """app.js must not read ?selftest itself, and must not create window.selftest unless enabled."""
    app = (ROOT / "web" / "app.js").read_text()
    assert 'import { selftestEnabled } from "./selftest.js"' in app
    assert "location.search" not in app
    assert "SELFTEST = await selftestEnabled(location, fetch)" in app
    for line in app.splitlines():
        if "window.selftest" in line and not line.lstrip().startswith("//"):
            assert "if (SELFTEST)" in line or "&& SELFTEST" in line, line


def serve(selftest: bool):
    handler_cls = type("H", (serve_web.Handler,), {"selftest": selftest})
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(handler_cls, directory=str(serve_web.WEB)))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}"


def status(url):
    try:
        with urllib.request.urlopen(url, timeout=10) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, b""


@pytest.mark.parametrize("selftest,expected", [(False, 404), (True, 200)])
def test_server_flag_endpoint(selftest, expected):
    httpd, base = serve(selftest)
    try:
        code, body = status(base + "/selftest.json")
        assert code == expected
        if expected == 200:
            assert json.loads(body) == {"selftest": True}
        assert status(base + "/selftest.js")[0] == 200     # the gate code itself is always served
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_flag_only_from_environment(monkeypatch):
    monkeypatch.delenv(serve_web.SELFTEST_ENV, raising=False)
    assert serve_web.selftest_requested() is False
    for v in ("0", "true", "yes", ""):
        monkeypatch.setenv(serve_web.SELFTEST_ENV, v)
        assert serve_web.selftest_requested() is False
    monkeypatch.setenv(serve_web.SELFTEST_ENV, "1")
    assert serve_web.selftest_requested() is True
    assert serve_web.Handler.selftest is False                # default off for every other server


def test_flag_never_served_on_non_loopback(monkeypatch):
    """serve_web refuses non-loopback hosts before it ever looks at the self-test flag."""
    monkeypatch.setenv(serve_web.SELFTEST_ENV, "1")
    monkeypatch.setattr(sys, "argv", ["serve_web", "--host", "0.0.0.0"])
    with pytest.raises(SystemExit, match="local demo only"):
        serve_web.main()
    assert serve_web.Handler.selftest is False
