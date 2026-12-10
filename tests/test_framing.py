"""Tight-webcam-framing robustness: off-screen arm points, framing augmentation,
duplicate hand detections, framing hint, and checkpoint backward compatibility."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.config import (LEFT_SLICE, POSE_SLICE, RAW_DIM, RIGHT_SLICE,  # noqa: E402
                         FeatureConfig, TrainConfig)
from core.landmarks import LandmarkExtractor, _hand_array, framing_hint  # noqa: E402
from core.preprocessing import (ARM_POSE, drop_offscreen_arms, framing_augment,  # noqa: E402
                                raw_to_features)
from scripts.make_synthetic_data import fake_clip  # noqa: E402

RNG = np.random.default_rng(0)


def pose_of(raw):
    return raw[:, POSE_SLICE].reshape(len(raw), -1, 3)


def test_defaults_keep_old_checkpoints_unchanged():
    assert FeatureConfig().drop_offscreen_arms is False
    assert TrainConfig().framing_aug is False
    raw = fake_clip(0, RNG)
    assert np.array_equal(raw_to_features(raw, 48), raw_to_features(raw, 48, drop_offscreen=False))


def test_offscreen_arm_points_are_dropped_onscreen_kept():
    raw = fake_clip(1, RNG)
    p = pose_of(raw)
    p[:, 3, 1] = 1.4          # left elbow below the image (extrapolated by MediaPipe)
    raw[:, POSE_SLICE] = p.reshape(len(raw), -1)
    out = pose_of(drop_offscreen_arms(raw))
    assert not np.any(out[:, 3])                       # off-screen elbow removed
    assert np.allclose(out[:, 4], p[:, 4])             # on-screen right elbow kept
    assert np.allclose(out[:, :3], p[:, :3])           # nose + shoulders always kept
    f = raw_to_features(raw, 48, drop_offscreen=True)
    assert f is not None and np.isfinite(f).all()


def two_hand_clip():
    """Right hand signs (moves), left hand rests still low in the frame."""
    raw = fake_clip(2, RNG)
    rest = np.tile(np.linspace([0.62, 0.9, 0], [0.7, 0.95, 0], 21).reshape(-1), (len(raw), 1))
    raw[:, LEFT_SLICE] = np.where(np.any(raw[:, RIGHT_SLICE] != 0, axis=1, keepdims=True), rest, 0)
    return raw.astype(np.float32)


def test_framing_augment_drops_idle_hand_but_never_the_active_one():
    raw = two_hand_clip()
    dropped_idle = 0
    for seed in range(40):
        out = framing_augment(raw, np.random.default_rng(seed))
        if np.any(raw[:, RIGHT_SLICE]) and not np.any(out[:, LEFT_SLICE]):
            dropped_idle += 1
        assert np.any(out[:, RIGHT_SLICE])   # the signing hand is never removed
        assert raw_to_features(out, 48) is None or np.isfinite(raw_to_features(out, 48)).all()
    assert 5 < dropped_idle < 40


def test_framing_augment_keeps_both_hands_of_two_handed_sign():
    raw = fake_clip(3, RNG)
    raw[:, LEFT_SLICE] = raw[:, RIGHT_SLICE] + np.where(raw[:, RIGHT_SLICE] != 0, 0.05, 0)  # both move
    raw[:, LEFT_SLICE.start + 1:LEFT_SLICE.stop:3] -= 0.3 * (raw[:, LEFT_SLICE.start + 1:LEFT_SLICE.stop:3] != 0)
    kept = sum(np.any(framing_augment(raw, np.random.default_rng(s))[:, LEFT_SLICE]) for s in range(30))
    assert kept == 30   # every run: hands well above the shoulders are never cut off / dropped


def test_framing_augment_arm_points_only_cleared():
    raw = fake_clip(4, RNG)
    outs = [framing_augment(raw, np.random.default_rng(s)) for s in range(30)]
    assert any(not np.any(pose_of(o)[:, ARM_POSE]) for o in outs)
    for o in outs:     # shoulders and nose are never touched (needed for normalisation)
        assert np.allclose(pose_of(o)[:, :3], pose_of(raw)[:, :3])


def fake_hand(x, y):
    return [SimpleNamespace(x=x + 0.01 * i, y=y - 0.01 * i, z=0.0) for i in range(21)]


def test_duplicate_detection_of_same_hand_is_ignored():
    vec = np.zeros(RAW_DIM, np.float32)
    dbg = {"hands": [], "pose": None}
    a = _hand_array(fake_hand(0.30, 0.60))
    b = _hand_array(fake_hand(0.302, 0.601))     # same hand, reported twice
    LandmarkExtractor._put_hand(vec, "Right", a, dbg)
    LandmarkExtractor._put_hand(vec, "Left", b, dbg)
    assert np.any(vec[RIGHT_SLICE]) and not np.any(vec[LEFT_SLICE])
    c = _hand_array(fake_hand(0.70, 0.60))       # a real second hand is still accepted
    LandmarkExtractor._put_hand(vec, "Left", c, dbg)
    assert np.any(vec[LEFT_SLICE])


def frame_with_shoulders(y, half_width=0.19):
    vec = np.zeros(RAW_DIM, np.float32)
    p = vec[POSE_SLICE].reshape(-1, 3)
    p[0] = [0.5, y - 0.3, 0]
    p[1] = [0.5 + half_width, y, 0]
    p[2] = [0.5 - half_width, y, 0]
    vec[POSE_SLICE] = p.reshape(-1)
    return vec


def test_framing_hint():
    assert framing_hint(frame_with_shoulders(0.65)) is None            # like the training videos
    assert "Move back" in framing_hint(frame_with_shoulders(0.89))      # head-and-shoulders view
    assert "too close" in framing_hint(frame_with_shoulders(0.6, half_width=0.3))
    assert framing_hint(np.zeros(RAW_DIM, np.float32)) is not None      # no body visible
