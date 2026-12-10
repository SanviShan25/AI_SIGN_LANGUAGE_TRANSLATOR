"""ONNX Runtime version of core.model.Predictor (same interface), for on-device / browser use.

An exported model is two files (scripts/export_onnx.py):
    models/patient.onnx        features (B, seq_len, FEATURE_DIM) float32 -> probs (B, classes)
    models/patient.onnx.json   classes, display labels, tuned decision rule, feature settings
The int8 model (models/patient.int8.onnx) shares the same .json.

    from core.onnx_model import OnnxPredictor        # no PyTorch needed
    pred = OnnxPredictor("models/patient.onnx")      # core.model.load_predictor picks by suffix
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from core.config import BACKGROUND_LABEL, FeatureConfig
from core.predictor_base import PredictorBase


def meta_path(onnx_path: Path) -> Path:
    """models/patient.onnx and models/patient.int8.onnx -> models/patient.onnx.json"""
    p = Path(onnx_path)
    stem = p.name[: -len(".onnx")]
    stem = stem[: -len(".int8")] if stem.endswith(".int8") else stem
    return p.with_name(stem + ".onnx.json")


class OnnxPredictor(PredictorBase):
    def __init__(self, path: Path, providers: list[str] | None = None, threads: int | None = None):
        import onnxruntime as ort

        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"No ONNX model at {path}. Export first: python -m scripts.export_onnx")
        meta = json.loads(meta_path(path).read_text())
        self.path = path
        self.classes: list[str] = meta["classes"]
        self.feat_cfg = FeatureConfig(**meta["features"])
        self.display_names: dict[str, str] = meta.get("display", {})
        self.merged: dict = meta.get("merged", {})
        self.inference: dict = meta.get("inference", {})
        self.metrics: dict = meta.get("metrics", {})
        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(path), opts, providers=providers or ["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def predict_features(self, feats: np.ndarray) -> np.ndarray:
        return self.session.run(None, {self.input_name: feats[None].astype(np.float32)})[0][0]


__all__ = ["OnnxPredictor", "meta_path", "BACKGROUND_LABEL"]
