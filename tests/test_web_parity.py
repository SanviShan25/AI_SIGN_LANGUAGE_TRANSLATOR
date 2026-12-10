"""The browser demo (web/features.js) must compute exactly what the Python pipeline computes.
Runs the JS port with Node on the same landmarks (synthetic clips saved to .npy, plus real
patient test clips and the ONNX model when they are present locally) and compares:
features, hand motion / travel, segmentation events, hand slot assignment, rule-based grammar,
and (if models/patient.onnx + web/node_modules exist) onnxruntime-web vs onnxruntime probabilities.
Skipped when Node is not installed."""

import json
import shutil
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.config import MODELS_DIR, RAW_DIM, REPORTS_DIR, ROOT, InferenceConfig, data_path  # noqa: E402
from core.landmarks import LandmarkExtractor  # noqa: E402
from core.motion import frame_motion, hand_travel  # noqa: E402
from core.preprocessing import raw_to_features  # noqa: E402
from core.recognizer import StreamingRecognizer  # noqa: E402
from llm_layer.grammar_correction import rule_based  # noqa: E402
from scripts.make_synthetic_data import fake_clip  # noqa: E402

NODE = shutil.which("node")
WEB = ROOT / "web"
pytestmark = pytest.mark.skipif(NODE is None, reason="node not installed")


def clips(tmp_path) -> list[np.ndarray]:
    rng = np.random.default_rng(1)
    out = []
    for c in range(4):  # synthetic clips, saved and re-loaded like real landmark files
        np.save(tmp_path / f"c{c}.npy", fake_clip(c, rng))
        out.append(np.load(tmp_path / f"c{c}.npy"))
    no_pose = fake_clip(5, rng)
    no_pose[:, 126:] = 0                     # body not detected: hand-based normalisation
    off = fake_clip(6, rng)
    off[:, 126 + 3 * 5] = 1.2                # left wrist x outside the image: dropped
    out += [no_pose, off, np.zeros((10, RAW_DIM), np.float32)]  # last: no hands at all
    split = REPORTS_DIR / "patient" / "split.json"
    if split.exists():                       # a few real held-out clips, if present locally
        test = [f for f, lbl in json.loads(split.read_text())["test"] if lbl != "_none"][:6]
        out += [np.load(data_path(f)) for f in test if data_path(f).exists()]
    return out


def stream(rng) -> np.ndarray:
    blank = np.zeros((25, RAW_DIM), np.float32)
    a, b = fake_clip(0, rng), fake_clip(3, rng)
    hold = np.repeat(b[-4:-3], 30, axis=0) + rng.normal(0, 1e-4, (30, RAW_DIM)).astype(np.float32)
    hold[:, :63] = 0
    short = fake_clip(1, rng)[:8]
    return np.concatenate([blank, a, blank, b[:-3], hold, blank, short, blank, blank, blank])


def hand_cases(rng) -> list[dict]:
    cases = []
    for k in range(30):
        vec = np.zeros(RAW_DIM, np.float32)
        if k % 3:   # with pose
            vec[126:] = fake_clip(0, rng)[10, 126:]
        if k % 2:   # one hand already placed
            vec[:63] = fake_clip(1, rng)[10, 63:126]
        arr = fake_clip(2, rng)[10, 63:126] + (0 if k % 5 == 0 else rng.normal(0, 0.05, 3).repeat(21))
        cases.append({"vec": vec, "label": "Left" if k % 4 < 2 else "Right", "arr": arr.astype(np.float32)})
    return cases


def run_node(job: dict, tmp_path) -> dict:
    path = tmp_path / "job.json"
    path.write_text(json.dumps(job))
    r = subprocess.run([NODE, str(WEB / "tests" / "parity.mjs"), str(path)], capture_output=True, text=True,
                       cwd=WEB, timeout=120)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_js_matches_python(tmp_path):
    rng = np.random.default_rng(2)
    cs, st, hands = clips(tmp_path), stream(rng), hand_cases(rng)
    cfg = InferenceConfig(confidence_threshold=0.7, margin=0.6)
    words = [["ME", "HAPPY"], ["WHO", "HELP"], ["PAIN", "DOCTOR"], ["YOU", "GO", "TOMORROW"]]
    onnx = MODELS_DIR / "patient.onnx"
    use_onnx = onnx.exists() and (WEB / "node_modules" / "onnxruntime-web").exists()
    job = {"clips": [c.tolist() for c in cs], "seq_len": 48, "drop": True, "stream": st.tolist(), "fps": 30,
           "cfg": asdict(cfg), "hands": [{k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in h.items()}
                                          for h in hands],
           "words": words, "onnx": str(onnx) if use_onnx else None}
    js = run_node(job, tmp_path)

    for c, f_js in zip(cs, js["features"]):
        f_py = raw_to_features(c, 48, True)
        if f_py is None:
            assert f_js is None
        else:
            np.testing.assert_allclose(np.array(f_js).reshape(f_py.shape), f_py, atol=1e-4)
    for c, t_js, m_js in zip(cs, js["travel"], js["motion"]):
        assert abs(hand_travel(c) - t_js) < 1e-4
        m_py = [frame_motion(a, b) for a, b in zip(c[:-1], c[1:])]
        assert [m is None for m in m_py] == [m is None for m in m_js]
        np.testing.assert_allclose([m for m in m_py if m is not None], [m for m in m_js if m is not None], atol=1e-5)

    rec = StreamingRecognizer(lambda seg: [(f"len{len(seg)}", 0.9), ("_none", 0.05)], cfg)
    events = [e for v in st for e in rec.push(v)] + rec.flush()
    py_events = [[e.kind, e.reason, e.frames, e.label, e.words if e.kind == "sentence_end" else None] for e in events]
    assert py_events == js["events"]
    assert {e[0] for e in py_events} >= {"word", "discarded", "sentence_end"}

    for h, v_js in zip(hands, js["hands"]):
        v = h["vec"].copy()
        LandmarkExtractor._put_hand(v, h["label"], h["arr"], {"hands": []})
        np.testing.assert_allclose(v, v_js, atol=1e-6)

    assert js["sentences"] == [rule_based(w) for w in words]

    if use_onnx:
        from core.onnx_model import OnnxPredictor
        pred = OnnxPredictor(onnx)
        for f_js, p_js in zip(js["features"], js["probs"]):
            if f_js is not None:
                p_py = pred.predict_features(np.array(f_js, np.float32).reshape(48, -1))
                np.testing.assert_allclose(p_js, p_py, atol=1e-4)
