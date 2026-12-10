"""What every predictor shares (PyTorch: core.model.Predictor, ONNX: core.onnx_model.OnnxPredictor):
class names, display labels, the tuned decision rule and top-k prediction from raw landmarks.
No torch import here, so the ONNX path runs without PyTorch installed or loaded."""

from __future__ import annotations

import numpy as np

from core.config import BACKGROUND_LABEL, InferenceConfig
from core.preprocessing import raw_to_features


class PredictorBase:
    classes: list[str]
    display_names: dict[str, str]
    inference: dict  # decision rule tuned on the validation split, e.g. {"confidence_threshold": 0.7, ...}

    def predict_features(self, feats: np.ndarray) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError

    def display(self, label: str | None) -> str:
        """Label to show for a class, e.g. "PAIN / HURT" for a merged class."""
        if not label:
            return ""
        if label == BACKGROUND_LABEL:
            return "(background)"
        return self.display_names.get(label, label.upper())

    def apply_thresholds(self, cfg, threshold: float | None = None, margin: float | None = None):
        """Set cfg.confidence_threshold / cfg.margin: explicit values (CLI flags) win, then the
        values stored with the model, else the InferenceConfig defaults (so switching from a
        tuned model to an untuned one never keeps the old values). Returns where they came from."""
        default = InferenceConfig()
        cfg.confidence_threshold, cfg.margin = default.confidence_threshold, default.margin
        source = "default"
        if "confidence_threshold" in self.inference:
            cfg.confidence_threshold = float(self.inference["confidence_threshold"])
            cfg.margin = float(self.inference["margin"])
            source = "checkpoint"
        if threshold is not None:
            cfg.confidence_threshold, source = threshold, "command line"
        if margin is not None:
            cfg.margin, source = margin, "command line"
        return source

    @property
    def sign_classes(self) -> list[str]:
        """Classes that can be output as words (everything except the background class)."""
        return [c for c in self.classes if c != BACKGROUND_LABEL]

    def predict_proba(self, raw: np.ndarray) -> np.ndarray | None:
        feats = raw_to_features(raw, self.feat_cfg.seq_len, self.feat_cfg.drop_offscreen_arms)
        return None if feats is None else self.predict_features(feats)

    def predict(self, raw: np.ndarray, top_k: int = 3) -> list[tuple[str, float]]:
        p = self.predict_proba(raw)
        if p is None:
            return []
        idx = np.argsort(p)[::-1][:top_k]
        return [(self.classes[i], float(p[i])) for i in idx]
