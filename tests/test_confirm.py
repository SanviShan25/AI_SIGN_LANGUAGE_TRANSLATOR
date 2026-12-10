"""Confirm mode (core/confirm.py), its OpenCV overlay and the log summary. No model, no webcam."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.config import BACKGROUND_LABEL, InferenceConfig  # noqa: E402
from core.confirm import (NONE_CHOICE, ConfirmSession, Prompt, confirm_default, prompt_kind,  # noqa: E402
                          sign_options, simulate_clip, summarise)
from scripts.confirm_stats import stats  # noqa: E402


def cfg(th=0.7, margin=0.6):
    c = InferenceConfig()
    c.confidence_threshold, c.margin = th, margin
    return c


SURE = [("pain", 0.95), ("doctor", 0.03), (BACKGROUND_LABEL, 0.01), ("help", 0.01)]
UNSURE = [("doctor", 0.68), ("nurse", 0.20), ("help", 0.07), (BACKGROUND_LABEL, 0.05)]
LOW = [("water", 0.40), ("yes", 0.30), ("no", 0.20), (BACKGROUND_LABEL, 0.10)]
BG = [(BACKGROUND_LABEL, 0.9), ("pain", 0.05), ("yes", 0.03), ("no", 0.02)]


def test_defaults_only_for_patient_model():
    assert confirm_default("models/patient.pt") == 0.65
    assert confirm_default(Path("models/patient.int8.onnx")) == 0.65
    assert confirm_default("models/combined.pt") is None


def test_prompt_kind_and_options():
    c = cfg()
    assert prompt_kind(SURE, c, 0.65) == "confirm"
    assert prompt_kind(UNSURE, c, 0.65) == "did_you_mean"
    assert prompt_kind(LOW, c, 0.65) is None             # below the lower bound: dropped
    assert prompt_kind(BG, c, 0.65) is None              # background is never asked
    assert prompt_kind([], c, 0.65) is None
    assert [l for l, _ in sign_options(SURE)] == ["pain", "doctor", "help"]   # _none left out


def test_question_text():
    assert Prompt(1, "confirm", [("pain", 0.9)]).question() == "You signed PAIN. Correct?"
    assert Prompt(1, "did_you_mean", [("doctor", 0.6)]).question(str.title) == "Did you mean Doctor?"


def test_session_only_confirmed_words_reach_sentence(tmp_path):
    log = tmp_path / "c.jsonl"
    s = ConfirmSession(0.65, cfg(), model="patient.pt", log_path=log)
    assert s.offer(LOW) is None and s.offer(BG) is None
    p1, p2, p3 = s.offer(SURE), s.offer(UNSURE), s.offer(SURE)
    assert (p1.kind, p2.kind) == ("confirm", "did_you_mean") and s.current is p1
    assert s.answer(1) == "pain"
    assert s.answer(2) == "nurse"                         # patient picked option 2
    assert s.answer(NONE_CHOICE) is None                  # none of these: dropped
    assert s.answer(1) is None and s.current is None      # nothing pending
    assert p3.id == 3
    assert s.take_sentence() == ["pain", "nurse"] and s.confirmed == []
    recs = [json.loads(l) for l in log.read_text().splitlines()]
    assert [r["choice"] for r in recs] == [1, 2, 0]
    assert recs[0]["model"] == "patient.pt" and recs[1]["kind"] == "did_you_mean"
    # only labels / probabilities / choices: no video, no landmarks
    assert set(recs[0]) == {"time", "model", "kind", "options", "choice", "word", "threshold", "margin",
                            "lower_bound"}


def test_session_drops_repeats_and_clear():
    s = ConfirmSession(0.65, cfg())
    for _ in range(3):
        s.offer(SURE)
    assert [s.answer(1) for _ in range(3)] == ["pain"] * 3
    assert s.confirmed == ["pain"]
    s.offer(SURE)
    s.clear()
    assert s.current is None and s.confirmed == []


def test_no_log_file_without_log_path(tmp_path):
    s = ConfirmSession(0.65, cfg())
    s.offer(SURE)
    s.answer(1)
    assert not list(tmp_path.iterdir())


def test_simulate_clip():
    c = cfg()
    r = simulate_clip([SURE], "pain", c, 0.65)
    assert r["correct"] and r["via"] == "confirm" and r["taps"] == 1 and r["positions"] == [1]
    r = simulate_clip([UNSURE], "nurse", c, 0.65)          # right answer is option 2 of a "did you mean"
    assert r["correct"] and r["via"] == "did_you_mean" and r["positions"] == [2]
    r = simulate_clip([UNSURE], "water", c, 0.65)          # not among the options
    assert not r["correct"] and r["positions"] == [NONE_CHOICE] and r["words"] == []
    r = simulate_clip([LOW, BG], "water", c, 0.65)         # nothing asked
    assert not r["correct"] and r["taps"] == 0
    r = simulate_clip([UNSURE, SURE], None, c, 0.65)       # background clip: patient says none
    assert r["taps"] == 2 and r["words"] == []


def test_summarise():
    c = cfg()
    signs = [simulate_clip([SURE], "pain", c, 0.65), simulate_clip([UNSURE, SURE], "pain", c, 0.65),
             simulate_clip([UNSURE], "nurse", c, 0.65), simulate_clip([LOW], "water", c, 0.65)]
    bg = [simulate_clip([BG], None, c, 0.65), simulate_clip([UNSURE], None, c, 0.65)]
    s = summarise(signs, bg)
    assert s["correct_with_confirmation"] == 0.75
    assert s["correct_via_did_you_mean"] == 0.25
    assert s["no_prompt"] == 0.25
    assert s["taps_per_sign"] == 1.0 and s["extra_taps_per_sign"] == 0.25
    assert s["background_prompted"] == 0.5 and s["taps_per_background_clip"] == 0.5
    assert abs(sum(s["picked_option"].values()) - 1) < 1e-9


def test_confirm_stats():
    recs = [{"kind": "confirm", "choice": 1, "word": "pain"},
            {"kind": "confirm", "choice": 0, "word": None},
            {"kind": "did_you_mean", "choice": 2, "word": "nurse"}]
    s = stats(recs)
    assert s["prompts"] == 3
    assert s["confirm"]["option_1"] == 0.5 and s["confirm"]["none_of_these"] == 0.5
    assert s["did_you_mean"]["option_2"] == 1.0
    assert s["all"]["word_confirmed"] == pytest.approx(2 / 3)
    assert s["words"] == {"pain": 1, "nurse": 1}


def test_overlay_keys_and_drawing():
    pytest.importorskip("cv2")
    from inference.confirm_ui import draw_prompt, key_to_choice
    assert [key_to_choice(ord(k)) for k in "1230n"] == [1, 2, 3, 0, 0]
    assert key_to_choice(ord("x")) is None
    img = np.zeros((480, 640, 3), np.uint8)
    out = draw_prompt(img, Prompt(1, "confirm", SURE[:3]), waiting=2)
    assert out is img and img.any()


def test_confirm_without_window_needs_auto_answer():
    r = subprocess.run([sys.executable, "-m", "inference.sentence_detection", "--model", "models/patient.pt",
                        "--confirm", "--no-window"], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert r.returncode == 2 and "--auto-answer" in r.stderr


def test_simulation_report_is_consistent():
    """reports/patient/confirm.json (training/simulate_confirm.py): bound chosen on validation."""
    path = ROOT / "reports" / "patient" / "confirm.json"
    if not path.exists():
        pytest.skip("no confirm report")
    rep = json.loads(path.read_text())
    assert rep["chosen_on"] == "validation split"
    assert rep["lower_bound"] == confirm_default("patient.pt")
    t = rep["test"]
    assert 0 <= t["correct_with_confirmation"] <= 1 and t["taps_per_sign"] >= 0
