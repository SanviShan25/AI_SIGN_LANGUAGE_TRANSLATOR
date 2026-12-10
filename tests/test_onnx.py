"""ONNX export / OnnxPredictor parity and the torch-free predictor path. Uses a tiny randomly
initialised checkpoint written to a temp folder, so no trained model is needed (CI)."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.onnx_model import meta_path  # noqa: E402


def test_meta_path():
    assert meta_path(Path("models/patient.onnx")) == Path("models/patient.onnx.json")
    assert meta_path(Path("models/patient.int8.onnx")) == Path("models/patient.onnx.json")
    assert meta_path(Path("x/foo.bar.onnx")) == Path("x/foo.bar.onnx.json")


def test_onnx_path_does_not_import_torch():
    """core.onnx_model / core.predictor_base must stay free of PyTorch (small on-device install)."""
    code = ("import sys; import core.onnx_model, core.predictor_base, core.confirm; "
            "print('torch' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "False"


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from core.config import CFG
    from core.model import SignTransformer, save_checkpoint
    from scripts.export_onnx import export, quantize
    torch.manual_seed(0)
    d = tmp_path_factory.mktemp("onnx")
    classes = ["_none", "pain", "water", "yes"]
    model = SignTransformer(len(classes), CFG.features.seq_len, CFG.model)
    ckpt = d / "tiny.pt"
    save_checkpoint(ckpt, model, classes, CFG, {"val_acc": 0.5}, display={"pain": "PAIN / HURT"},
                    merged={"pain": ["hurt", "pain"]})
    c = torch.load(ckpt, weights_only=False)
    c["inference"] = {"confidence_threshold": 0.55, "margin": 0.2, "chosen_on": "validation split"}
    torch.save(c, ckpt)
    onnx_path = d / "tiny.onnx"
    meta = export(ckpt, onnx_path)
    quantize(onnx_path, d / "tiny.int8.onnx")
    return ckpt, onnx_path, d / "tiny.int8.onnx", meta


def test_export_metadata(tiny):
    ckpt, onnx_path, _, meta = tiny
    on_disk = json.loads(meta_path(onnx_path).read_text())
    assert on_disk == json.loads(json.dumps(meta))
    assert on_disk["classes"] == ["_none", "pain", "water", "yes"]
    assert on_disk["display"] == {"pain": "PAIN / HURT"}
    assert on_disk["inference"]["confidence_threshold"] == 0.55
    assert on_disk["feature_dim"] == 275
    assert "idle_frames_to_end_sentence" in on_disk["segmentation"]


def test_onnx_matches_torch(tiny):
    from core.config import InferenceConfig
    from core.model import Predictor, load_predictor
    from core.onnx_model import OnnxPredictor
    from scripts.make_synthetic_data import fake_clip
    ckpt, onnx_path, int8_path, _ = tiny
    pt = Predictor(ckpt)
    ox = load_predictor(onnx_path)
    q = load_predictor(int8_path)
    assert isinstance(ox, OnnxPredictor) and isinstance(q, OnnxPredictor)
    assert ox.classes == pt.classes and ox.sign_classes == pt.sign_classes
    assert ox.display("pain") == pt.display("pain") == "PAIN / HURT"
    rng = np.random.default_rng(0)
    for i in range(5):
        raw = fake_clip(i % 3, rng)
        a = pt.predict_proba(raw)
        b = ox.predict_proba(raw)
        assert np.allclose(a, b, atol=1e-5)
        assert abs(q.predict_proba(raw) - a).max() < 0.1            # int8: close, not identical
        assert [l for l, _ in ox.predict(raw, 3)] == [l for l, _ in pt.predict(raw, 3)]
    cfg_t, cfg_o = InferenceConfig(), InferenceConfig()
    assert pt.apply_thresholds(cfg_t) == ox.apply_thresholds(cfg_o) == "checkpoint"
    assert (cfg_o.confidence_threshold, cfg_o.margin) == (0.55, 0.2)
    assert ox.apply_thresholds(cfg_o, threshold=0.9) == "command line" and cfg_o.confidence_threshold == 0.9


def test_missing_onnx_file_message(tmp_path):
    pytest.importorskip("onnxruntime")
    from core.onnx_model import OnnxPredictor
    with pytest.raises(FileNotFoundError, match="export_onnx"):
        OnnxPredictor(tmp_path / "nope.onnx")


def test_real_patient_onnx_matches_checkpoint():
    """If the exported patient model exists locally, it must agree with the checkpoint."""
    pytest.importorskip("torch")
    pytest.importorskip("onnxruntime")
    pt_path, ox_path = ROOT / "models" / "patient.pt", ROOT / "models" / "patient.onnx"
    if not (pt_path.exists() and ox_path.exists()):
        pytest.skip("patient.pt / patient.onnx not present (models are not in the repo)")
    from core.model import Predictor
    from core.onnx_model import OnnxPredictor
    from scripts.make_synthetic_data import fake_clip
    pt, ox = Predictor(pt_path), OnnxPredictor(ox_path)
    assert ox.classes == pt.classes and ox.inference == pt.inference
    rng = np.random.default_rng(1)
    for i in range(3):
        raw = fake_clip(i, rng)
        assert np.allclose(pt.predict_proba(raw), ox.predict_proba(raw), atol=1e-4)
