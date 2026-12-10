"""Live segmentation (stillness, motion / length discards), rejection rules, background class,
debug dumps and the background-clip builders. No camera, no torch."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.config import (BACKGROUND_LABEL, LEFT_SLICE, RAW_DIM, RIGHT_SLICE,  # noqa: E402
                         InferenceConfig)
from core.motion import frame_motion, hand_travel  # noqa: E402
from core.pipeline import translate_landmarks  # noqa: E402
from core.preprocessing import trim  # noqa: E402
from core.recognizer import StreamingRecognizer, decide  # noqa: E402
from data_collection.record_background import slice_recording  # noqa: E402
from inference.debug import SegmentSaver  # noqa: E402
from scripts.make_background import make_drift, make_static  # noqa: E402
from scripts.make_synthetic_data import fake_clip  # noqa: E402

RNG = np.random.default_rng(0)
BLANK = np.zeros(RAW_DIM, np.float32)


class Spy:
    """predict_fn that records calls and returns a fixed top-k."""

    def __init__(self, top=None):
        self.top = top or [("hello", 0.95), ("yes", 0.02)]
        self.calls = []

    def __call__(self, seg):
        self.calls.append(len(seg))
        return self.top


def jittered(frame, n, sigma=0.0008, rng=RNG):
    """Hands held still in view for n frames (tiny tracking jitter)."""
    out = np.repeat(frame[None], n, 0)
    noise = rng.normal(0, sigma, out.shape).astype(np.float32)
    return np.where(out != 0, out + noise, 0).astype(np.float32)


def run(rec, frames):
    events = []
    for v in frames:
        events += rec.push(v)
    return events


def sign():
    return trim(fake_clip(1, RNG))


# ------------------------------------------------------------- rejection
def test_decide_threshold_and_margin():
    cfg = InferenceConfig(confidence_threshold=0.8, margin=0.3)
    assert decide([("a", 0.85), ("b", 0.10)], cfg) == (True, "ok")
    assert decide([("a", 0.75), ("b", 0.05)], cfg) == (False, "low confidence")
    assert decide([("a", 0.82), ("b", 0.60)], cfg) == (False, "ambiguous")
    assert decide([("a", 0.95)], cfg) == (True, "ok")          # no runner-up -> margin vs 0
    assert decide([], cfg) == (False, "no prediction")


def test_defaults_are_strict():
    cfg = InferenceConfig()
    assert cfg.confidence_threshold == 0.8 and cfg.margin == 0.3


def test_background_label_is_never_a_word():
    cfg = InferenceConfig()
    assert decide([(BACKGROUND_LABEL, 0.99), ("corn", 0.01)], cfg) == (False, "background")
    rec = StreamingRecognizer(Spy([(BACKGROUND_LABEL, 0.99), ("corn", 0.01)]), cfg)
    ev = run(rec, [*sign(), *[BLANK] * 10]) + rec.flush()
    assert [e.kind for e in ev] == ["rejected"] and ev[0].reason == "background"
    assert rec.words == []


def test_margin_rejects_close_runner_up_in_stream():
    rec = StreamingRecognizer(Spy([("corn", 0.84), ("candy", 0.6)]), InferenceConfig())
    ev = run(rec, [*sign(), *[BLANK] * 10])
    assert ev[0].kind == "rejected" and ev[0].reason == "ambiguous" and rec.words == []


# ---------------------------------------------------------- segmentation
def test_still_hands_in_view_never_predict():
    """Hands resting in view (desk, near the face) must not produce a prediction."""
    spy = Spy()
    rec = StreamingRecognizer(spy, InferenceConfig())
    frame = sign()[10]
    ev = run(rec, jittered(frame, 200))
    assert spy.calls == []
    assert all(e.kind == "discarded" for e in ev)
    assert rec.state == "resting"


def test_sign_ends_when_hands_stay_still_in_view():
    spy = Spy()
    cfg = InferenceConfig()
    rec = StreamingRecognizer(spy, cfg)
    s = sign()
    ev = run(rec, [*s, *jittered(s[-1], 40)])          # hands never leave the frame
    words = [e for e in ev if e.kind == "word"]
    assert len(words) == 1 and words[0].reason == "hands still"
    # the segment is the sign (+ pre-roll + a short hold), not the 40 still frames
    assert spy.calls[0] <= len(s) + cfg.pre_roll_frames + 3


def test_too_little_motion_is_discarded():
    spy = Spy()
    rec = StreamingRecognizer(spy, InferenceConfig())
    base = sign()[5]
    shake = []
    for i in range(30):   # fast tiny shake: "moving" frame to frame, but goes nowhere
        f = base.copy()
        pts = f.reshape(-1, 3)
        pts[:42, 0] = np.where(pts[:42, 0] != 0, pts[:42, 0] + (0.004 if i % 2 else -0.004), 0)
        shake.append(f)
    ev = run(rec, [*shake, *[BLANK] * 10])
    assert spy.calls == []
    assert [e.reason for e in ev] == ["too little motion"]


def test_too_long_segment_is_discarded_not_predicted():
    spy = Spy()
    cfg = InferenceConfig(max_sign_frames=90)
    rec = StreamingRecognizer(spy, cfg)
    base = sign()[5]
    frames = []
    for i in range(95):   # continuous wide circling, never pauses
        f = base.copy()
        pts = f.reshape(-1, 3)
        for sl in (LEFT_SLICE, RIGHT_SLICE):
            h = pts[sl.start // 3: sl.stop // 3]
            present = np.any(h != 0, axis=1)
            h[present, 0] += 0.1 * np.cos(i / 4)
            h[present, 1] += 0.1 * np.sin(i / 4)
        frames.append(f)
    ev = run(rec, frames)
    assert ev and ev[0].kind == "discarded" and ev[0].reason == "too long"
    assert spy.calls == []


def test_sentence_ends_while_hands_rest_in_view():
    cfg = InferenceConfig(idle_frames_to_end_sentence=30)
    rec = StreamingRecognizer(Spy(), cfg)
    s = sign()
    ev = run(rec, [*s, *jittered(s[-1], 60)])
    kinds = [e.kind for e in ev]
    assert kinds[0] == "word" and "sentence_end" in kinds
    assert ev[kinds.index("sentence_end")].words == ["hello"]


def test_on_segment_hook_sees_every_segment(tmp_path):
    seen = []
    rec = StreamingRecognizer(Spy(), InferenceConfig(), on_segment=lambda seg, e: seen.append(e.kind))
    s = sign()
    run(rec, [*s, *[BLANK] * 10, *jittered(s[3], 30), *[BLANK] * 10])
    assert seen == ["word", "discarded"]


def test_debug_saver_writes_npy_and_top3(tmp_path):
    saver = SegmentSaver(tmp_path / "dbg")
    rec = StreamingRecognizer(Spy([("hello", 0.9), ("yes", 0.05), ("no", 0.03)]), InferenceConfig(),
                              on_segment=saver)
    run(rec, [*sign(), *[BLANK] * 10])
    npys, jsons = sorted((tmp_path / "dbg").glob("*.npy")), sorted((tmp_path / "dbg").glob("*.json"))
    assert len(npys) == 1 and len(jsons) == 1 and "_word_hello" in npys[0].name
    info = json.loads(jsons[0].read_text())
    assert info["kind"] == "word" and [t[0] for t in info["top3"]] == ["hello", "yes", "no"]
    assert np.load(npys[0]).shape[1] == RAW_DIM


# --------------------------------------------------------------- pipeline
class FakePredictor:
    def __init__(self, top):
        self.top = top

    def predict(self, raw, top_k=3):
        return self.top[:top_k]


def test_offline_pipeline_never_returns_background():
    raw = np.stack([*sign(), *[BLANK] * 10])
    for mode in ("word", "auto", "sentence"):
        res = translate_landmarks(raw, FakePredictor([(BACKGROUND_LABEL, 0.97), ("corn", 0.02)]), mode)
        assert res["words"] == [] and BACKGROUND_LABEL not in res["sentence"]


# ----------------------------------------------------------------- motion
def test_motion_is_camera_distance_invariant():
    s = sign()
    closer = s.copy().reshape(len(s), -1, 3)
    present = np.any(closer != 0, axis=2, keepdims=True)
    closer = np.where(present, (closer - [0.5, 0.5, 0]) * 1.8 + [0.5, 0.5, 0], 0).reshape(len(s), -1)
    closer = closer.astype(np.float32)
    assert abs(hand_travel(s) - hand_travel(closer)) < 1e-3 * max(1, hand_travel(s))
    assert abs(frame_motion(s[3], s[4]) - frame_motion(closer[3], closer[4])) < 1e-4


def test_background_builders():
    frame = sign()[8]
    rng = np.random.default_rng(1)
    static, drift = make_static(frame, rng), make_drift(frame, rng)
    cfg = InferenceConfig()
    assert hand_travel(static) < cfg.min_hand_travel < hand_travel(drift)
    for clip in (static, drift):   # hands that were absent stay absent (zeros)
        assert not np.any(clip[:, LEFT_SLICE]) and np.all(np.any(clip[:, RIGHT_SLICE] != 0, axis=1))


def test_recorded_background_is_split_by_time_without_overlap():
    frames = np.stack([fake_clip(0, RNG)[10]] * 1000)
    clips = slice_recording(frames, np.random.default_rng(0))
    parts = [p for _, p in clips]
    assert parts == sorted(parts, key=["train", "val", "test"].index)   # contiguous blocks
    assert sum(len(c) for c, _ in clips) <= 1000
    assert {"train", "val", "test"} <= set(parts)


# ------------------------------------------------------------- frame rate
def test_fps_meter():
    from core.recognizer import FpsMeter
    m = FpsMeter()
    vals = [m.tick(i / 15) for i in range(20)]
    assert vals[0] is None and abs(vals[-1] - 15) < 1e-6


def test_thresholds_follow_camera_fps():
    """A slow drift of 0.035 shoulder widths/frame at 15 fps (= 0.0175/frame at 30 fps) is
    'still' and ends the sign after ~0.4 s (6 frames) - but only if the recogniser knows
    the camera runs at 15 fps."""
    s = sign()[::2]                                   # the sign filmed at 15 fps
    last = s[-1]
    drift = []
    for i in range(1, 30):
        f = last.copy()
        pts = f.reshape(-1, 3)
        present = np.any(pts != 0, axis=1)
        pts[:42][present[:42], 0] += 0.035 * 0.2 * i  # shoulder width in fake clips = 0.2
        drift.append(f)
    results = {}
    for fps in (30, 15):
        rec = StreamingRecognizer(Spy(), InferenceConfig())
        rec.fps = fps
        ev = run(rec, [*s, *drift])
        results[fps] = [e.reason for e in ev if e.kind == "word"]
    assert results[15] == ["hands still"]
    assert results[30] == []                          # at a wrong 30 fps assumption it never ends
    rec = StreamingRecognizer(Spy(), InferenceConfig(still_frames_to_end_sign=12))
    rec.fps = 15
    assert rec._n(12) == 6 and rec._n(90) == 45
    rec.fps = 1000
    assert rec.fps == 60                              # clamped
