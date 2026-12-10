"""Checks on the trained checkpoints. They are git-ignored (trained on licensed data), so each
test is skipped when its model file is missing, e.g. in CI."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

pytest.importorskip("torch")

from core.config import BACKGROUND_LABEL, MODEL_CHOICES, InferenceConfig  # noqa: E402
from core.model import Predictor  # noqa: E402
from scripts.make_synthetic_data import fake_clip  # noqa: E402


def need(name: str) -> Path:
    path = MODEL_CHOICES[name][0]
    if not path.exists():
        pytest.skip(f"{path.name} not present (models are not in the repo)")
    return path


def test_patient_model_has_merged_class_and_tuned_rule():
    p = Predictor(need("patient"))
    assert BACKGROUND_LABEL in p.classes and "hurt" not in p.classes
    assert len(p.sign_classes) == 15
    assert p.display("pain") == "PAIN / HURT"
    assert p.merged == {"pain": ["hurt", "pain"]}
    cfg = InferenceConfig()
    assert p.apply_thresholds(cfg) == "checkpoint"
    assert (cfg.confidence_threshold, cfg.margin) == (0.7, 0.6)
    assert p.inference["chosen_on"] == "validation split"


@pytest.mark.parametrize("name", list(MODEL_CHOICES))
def test_every_dashboard_model_predicts(name):
    p = Predictor(need(name))
    probs = p.predict_proba(fake_clip(0, np.random.default_rng(0)))
    assert probs.shape == (len(p.classes),) and abs(probs.sum() - 1) < 1e-4
