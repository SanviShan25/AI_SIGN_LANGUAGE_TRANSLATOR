"""Export a checkpoint to ONNX (+ int8 dynamic quantisation) for on-device and browser use.

    python -m scripts.export_onnx                       # models/patient.pt -> models/patient.onnx
    python -m scripts.export_onnx --model models/combined.pt

Writes (all git-ignored, like the checkpoints: the weights are trained on ASL Citizen /
WLASL data, whose licences do not allow redistribution without checking):
    models/<name>.onnx        fp32, input "features" (B, seq_len, 275) -> output "probs" (B, classes)
    models/<name>.int8.onnx   int8 weights (onnxruntime dynamic quantisation of MatMul/Gemm)
    models/<name>.onnx.json   classes, display labels, tuned threshold/margin, feature settings
The checkpoint itself is only read, never changed. Preprocessing (core/preprocessing.py) is
NOT inside the graph: Python and the browser (web/features.js) both run it before the model.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from core.config import MODELS_DIR, InferenceConfig
from core.confirm import confirm_default
from core.model import Predictor
from core.preprocessing import FEATURE_DIM


class WithSoftmax(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, features):
        return torch.softmax(self.model(features), dim=-1)


def export(model_path: Path, out: Path, opset: int = 17) -> dict:
    pred = Predictor(model_path, device=torch.device("cpu"))
    seq_len = pred.feat_cfg.seq_len
    net = WithSoftmax(pred.model).eval()
    dummy = torch.zeros(1, seq_len, FEATURE_DIM)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(net, (dummy,), str(out), input_names=["features"], output_names=["probs"],
                      dynamic_axes={"features": {0: "batch"}, "probs": {0: "batch"}},
                      opset_version=opset, dynamo=False)
    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    meta = {"source_checkpoint": model_path.name, "classes": pred.classes,
            "features": {"seq_len": seq_len, "min_frames": pred.feat_cfg.min_frames,
                         "drop_offscreen_arms": pred.feat_cfg.drop_offscreen_arms},
            "feature_dim": FEATURE_DIM, "display": pred.display_names, "merged": pred.merged,
            "inference": pred.inference, "metrics": ckpt.get("metrics", {}),
            # segmentation settings the Python apps use (current InferenceConfig defaults), so the
            # browser segments exactly like them; threshold/margin come from "inference" above
            "segmentation": asdict(InferenceConfig()),
            # "Did you mean" lower bound for confirm mode (core/confirm.py), if tuned for this model
            "confirm_lower_bound": confirm_default(model_path)}
    from core.onnx_model import meta_path
    meta_path(out).write_text(json.dumps(meta, indent=1))
    return meta


def quantize(src: Path, dst: Path) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic
    quantize_dynamic(str(src), str(dst), weight_type=QuantType.QInt8)


def check(model_path: Path, onnx_path: Path, n: int = 20) -> float:
    """Max |prob difference| torch vs ONNX on random feature inputs."""
    from core.onnx_model import OnnxPredictor
    pt = Predictor(model_path, device=torch.device("cpu"))
    ox = OnnxPredictor(onnx_path)
    rng = np.random.default_rng(0)
    diff = 0.0
    for _ in range(n):
        f = rng.normal(size=(pt.feat_cfg.seq_len, FEATURE_DIM)).astype(np.float32)
        diff = max(diff, float(np.abs(pt.predict_features(f) - ox.predict_features(f)).max()))
    return diff


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=MODELS_DIR / "patient.pt")
    ap.add_argument("--out", type=Path, help="default: models/<name>.onnx")
    args = ap.parse_args()
    out = args.out or args.model.with_suffix(".onnx")
    export(args.model, out)
    q = out.with_name(out.name[: -len(".onnx")] + ".int8.onnx")
    quantize(out, q)
    for p in (args.model, out, q):
        print(f"{p}: {p.stat().st_size / 1e6:.2f} MB")
    print(f"max |prob diff| torch vs onnx fp32: {check(args.model, out):.2e}, "
          f"vs int8: {check(args.model, q):.2e}  (random inputs)")


if __name__ == "__main__":
    main()
