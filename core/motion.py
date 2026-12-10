"""Hand-motion measures shared by the live segmenter, the background-clip builder and evaluation.

Motion of a frame = how far the hands moved since the previous frame, as the mean
displacement of the 21 hand points (wrist + fingers, so finger-only signs still count),
in units of SHOULDER WIDTH (body-relative, so it does not depend on camera distance).
If the pose is missing, 4 x hand length (wrist -> middle-finger knuckle) is used instead.
"""

from __future__ import annotations

import numpy as np

from core.config import HAND_POINTS, LEFT_SLICE, POSE_SLICE, RIGHT_SLICE

_N_POSE = (POSE_SLICE.stop - POSE_SLICE.start) // 3
HAND_TO_SHOULDER = 4.0  # shoulder width ~ 4 x (wrist -> middle MCP)


def body_scale(vec: np.ndarray) -> float | None:
    """Shoulder width of one raw frame (147,), or a hand-based estimate, or None."""
    pose = vec[POSE_SLICE].reshape(_N_POSE, 3)
    ls, rs = pose[1, :2], pose[2, :2]
    if np.any(ls) and np.any(rs):
        d = float(np.linalg.norm(ls - rs))
        if d > 1e-3:
            return d
    for sl in (LEFT_SLICE, RIGHT_SLICE):
        h = vec[sl].reshape(HAND_POINTS, 3)
        if np.any(h):
            d = float(np.linalg.norm(h[9, :2] - h[0, :2]))
            if d > 1e-3:
                return HAND_TO_SHOULDER * d
    return None


def frame_motion(prev: np.ndarray, cur: np.ndarray, scale: float | None = None) -> float | None:
    """Hand motion between two raw frames, in shoulder widths per frame.
    None if no hand is visible in both frames (motion unknown)."""
    moves = []
    for sl in (LEFT_SLICE, RIGHT_SLICE):
        a, b = prev[sl].reshape(HAND_POINTS, 3), cur[sl].reshape(HAND_POINTS, 3)
        if np.any(a) and np.any(b):
            moves.append(float(np.linalg.norm(b[:, :2] - a[:, :2], axis=1).mean()))
    if not moves:
        return None
    scale = scale or body_scale(cur) or body_scale(prev)
    return max(moves) / scale if scale else None


def clip_motion(raw: np.ndarray) -> np.ndarray:
    """(T,) per-frame motion of a raw clip; NaN where unknown (first frame / hand missing)."""
    out = np.full(len(raw), np.nan, np.float32)
    for t in range(1, len(raw)):
        m = frame_motion(raw[t - 1], raw[t])
        if m is not None:
            out[t] = m
    return out


def hand_travel(raw: np.ndarray) -> float:
    """How far the hands moved over a clip, in shoulder widths: for each hand, the mean over
    its 21 points of the bounding-box diagonal of the point's (3-frame smoothed) track; max
    over hands. Unlike summed per-frame motion this does not grow with tracking jitter, so
    hands held still stay near 0.05 however long the clip is, while real signs are ~0.3-3."""
    scales = [s for s in (body_scale(v) for v in raw) if s]
    if not scales:
        return 0.0
    scale = float(np.median(scales))
    best = 0.0
    for sl in (LEFT_SLICE, RIGHT_SLICE):
        h = raw[:, sl].reshape(len(raw), HAND_POINTS, 3)[..., :2]
        h = h[np.any(h != 0, axis=(1, 2))]
        if len(h) < 3:
            continue
        sm = (h[:-2] + h[1:-1] + h[2:]) / 3
        extent = np.linalg.norm(sm.max(0) - sm.min(0), axis=1).mean()
        best = max(best, float(extent) / scale)
    return best
