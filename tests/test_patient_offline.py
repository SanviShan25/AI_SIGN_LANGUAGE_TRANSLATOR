"""Merged classes, display labels, tuned thresholds and offline mode.  Run:  pytest -q"""

import asyncio
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.config import InferenceConfig  # noqa: E402
from core.model import Predictor  # noqa: E402
from core.offline import is_local_url, is_offline  # noqa: E402
from training.evaluate import has_wrong_word  # noqa: E402
from training.train_transformer import merge_classes, parse_pairs  # noqa: E402
from training.tune_thresholds import choose, score, words_for  # noqa: E402


# --------------------------------------------------------------- merging
def test_merge_relabels_and_records_groups():
    labels, groups = merge_classes(["pain", "hurt", "yes", "hurt"], {"pain": "pain+hurt"})
    assert labels == ["pain", "pain", "yes", "pain"]
    assert groups == {"pain": ["hurt", "pain"]}


@pytest.mark.parametrize("merges", [{"pain": "pain"}, {"pain": "pain+ache"},
                                    {"a": "pain+hurt", "b": "hurt+yes"}])
def test_merge_rejects_bad_specs(merges):
    with pytest.raises(SystemExit):
        merge_classes(["pain", "hurt", "yes"], merges)


def test_parse_pairs():
    assert parse_pairs(["pain=PAIN / HURT"], "--display") == {"pain": "PAIN / HURT"}
    with pytest.raises(SystemExit):
        parse_pairs(["pain"], "--display")


# ------------------------------------------------ display + thresholds
def bare_predictor(inference=None, display=None):
    p = Predictor.__new__(Predictor)  # no checkpoint file needed
    p.inference, p.display_names = inference or {}, display or {}
    return p


def test_display_labels():
    p = bare_predictor(display={"pain": "PAIN / HURT"})
    assert p.display("pain") == "PAIN / HURT"
    assert p.display("yes") == "YES"
    assert p.display(None) == ""
    assert p.display("_none") == "(background)"


def test_threshold_precedence():
    cfg = InferenceConfig()
    assert bare_predictor().apply_thresholds(cfg) == "default"
    assert (cfg.confidence_threshold, cfg.margin) == (0.8, 0.3)
    tuned = bare_predictor({"confidence_threshold": 0.7, "margin": 0.6})
    cfg = InferenceConfig()
    assert tuned.apply_thresholds(cfg) == "checkpoint"
    assert (cfg.confidence_threshold, cfg.margin) == (0.7, 0.6)
    cfg = InferenceConfig()
    assert tuned.apply_thresholds(cfg, threshold=0.9) == "command line"
    assert (cfg.confidence_threshold, cfg.margin) == (0.9, 0.6)
    bare_predictor().apply_thresholds(cfg)  # untuned model after a tuned one: back to defaults
    assert (cfg.confidence_threshold, cfg.margin) == (0.8, 0.3)


# -------------------------------------------------------------- tuning
def test_words_for_and_wrong_word():
    preds = [[("yes", 0.9), ("no", 0.05)], [("no", 0.5), ("yes", 0.4)], [("_none", 0.9), ("yes", 0.1)]]
    assert words_for(preds, InferenceConfig(confidence_threshold=0.8, margin=0.3)) == ["yes"]
    assert words_for(preds, InferenceConfig(confidence_threshold=0.4, margin=0.0)) == ["yes", "no"]
    assert has_wrong_word(["yes", "no"], "yes")
    assert not has_wrong_word(["yes", "yes"], "yes")  # a repeat is not a wrong word


def test_score_and_choose():
    sign = [([[("yes", 0.75), ("no", 0.1)]], "yes"), ([[("no", 0.6), ("yes", 0.35)]], "yes")]
    bg = [[[("yes", 0.65), ("no", 0.1)]]]
    loose = score(sign, bg, InferenceConfig(confidence_threshold=0.5, margin=0.2))
    assert loose == {"live_correct": 0.5, "wrong_word": 0.5, "missed": 0.0, "background_fp": 1.0}
    grid = [{"threshold": t, "margin": m, **score(sign, bg, InferenceConfig(confidence_threshold=t, margin=m))}
            for t in (0.5, 0.7, 0.8) for m in (0.2, 0.3)]
    best = choose(grid, max_wrong=0.02, max_fp=0.10)
    # 0.7 gives the same live correct with no wrong word / FP; ties go to the stricter margin
    assert (best["threshold"], best["margin"], best["live_correct"]) == (0.7, 0.3, 0.5)
    assert choose([dict(g, wrong_word=1.0) for g in grid], 0.02, 0.10) is None


# ------------------------------------------------------------- offline
def test_offline_switch(monkeypatch):
    from llm_layer.grammar_correction import _pick_provider
    from speech.text_to_speech import synthesize_mp3
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    monkeypatch.delenv("SIGN_LLM_PROVIDER", raising=False)
    monkeypatch.delenv("SIGN_OFFLINE", raising=False)
    assert not is_offline() and _pick_provider() == "anthropic"
    monkeypatch.setenv("SIGN_OFFLINE", "1")
    assert is_offline() and _pick_provider() == "none"
    monkeypatch.setenv("SIGN_LLM_PROVIDER", "openai")
    assert _pick_provider() == "none"
    monkeypatch.setenv("SIGN_LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_URL", "http://127.0.0.1:11434/v1/chat/completions")
    assert _pick_provider() == "ollama"
    monkeypatch.setenv("OLLAMA_URL", "http://gpu-box.example.com:11434/v1/chat/completions")
    assert _pick_provider() == "none"  # a remote ollama is not offline
    assert synthesize_mp3("hello") is None  # gTTS is never called


def test_is_local_url():
    assert is_local_url("http://localhost:11434/x")
    assert not is_local_url("https://api.example.com/v1")


def test_api_refuses_video_upload_offline(monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi import HTTPException
    import api.server as server
    monkeypatch.setenv("SIGN_OFFLINE", "1")
    with pytest.raises(HTTPException) as e:
        asyncio.run(server.translate_video_ep(None))
    assert e.value.status_code == 403
    assert server.health()["offline"] is True


def test_pipeline_returns_display_labels(monkeypatch):
    monkeypatch.setenv("SIGN_LLM_PROVIDER", "none")
    from core.pipeline import translate_landmarks

    class Fake:
        def predict(self, raw, top_k=3):
            return [("pain", 0.99), ("yes", 0.01)][:top_k]

        def display(self, w):
            return {"pain": "PAIN / HURT"}.get(w, w.upper())

    out = translate_landmarks(np.ones((20, 147), np.float32), Fake(), mode="word")
    assert out["words"] == ["pain"] and out["labels"] == ["PAIN / HURT"]
