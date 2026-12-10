"""Streaming recogniser: feed one frame of raw landmarks at a time, get events.

Segmentation (no fixed sliding window, so one sign = one prediction):
  * a sign STARTS when hands appear or start moving (plus a few pre-roll frames)
  * a sign ENDS when
      - hands disappear for ``idle_frames_to_end_sign`` frames, or
      - hands stay still (smoothed motion < ``still_motion``) for ``still_frames_to_end_sign``
        frames - so resting hands in view do not keep a sign open forever
  * a segment is DISCARDED without predicting when it is too short, the hands travelled
    less than ``min_hand_travel`` shoulder widths (see core.motion.hand_travel), or it reached
    ``max_sign_frames`` (long fidgeting / talking with the hands)
  * a SENTENCE ends after ``idle_frames_to_end_sentence`` quiet frames (no hands, or hands
    resting still outside a sign)

Rejection (see ``decide``): top-1 prob >= ``confidence_threshold`` AND
top-1 - top-2 >= ``margin`` AND top-1 is not the background class "_none".

Frame rate: all frame counts and the per-frame motion threshold in InferenceConfig are
defined at REFERENCE_FPS (30, like the training videos). Set ``recognizer.fps`` to the
camera's measured rate (see FpsMeter) and they are rescaled, so 0.4 s is 0.4 s at 15 fps too.

``predict_fn`` takes raw (T, 147) and returns [(label, prob), ...] sorted by prob,
which keeps this class testable without torch. ``on_segment(segment, event)`` is called
for every finished segment (accepted, rejected or discarded), e.g. to save debug data.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from core.config import BACKGROUND_LABEL, LEFT_SLICE, RIGHT_SLICE, InferenceConfig
from core.motion import frame_motion, hand_travel

PredictFn = Callable[[np.ndarray], list]
REFERENCE_FPS = 30.0


class FpsMeter:
    """Frame rate over the last ``window`` frames (call ``tick()`` once per frame)."""

    def __init__(self, window: int = 30):
        self.times: deque = deque(maxlen=window)

    def tick(self, now: float | None = None) -> float | None:
        self.times.append(time.monotonic() if now is None else now)
        if len(self.times) < 5:
            return None
        span = self.times[-1] - self.times[0]
        return (len(self.times) - 1) / span if span > 0 else None


@dataclass
class Event:
    kind: str                  # "word" | "rejected" | "discarded" | "sentence_end"
    label: str | None = None
    confidence: float = 0.0
    top_k: list = field(default_factory=list)
    words: list = field(default_factory=list)
    reason: str = ""           # why a segment was rejected / discarded / ended
    frames: int = 0            # segment length
    fps: float = REFERENCE_FPS  # frame rate the segment was recorded at


def decide(top_k: list, cfg: InferenceConfig) -> tuple[bool, str]:
    """(accepted, reason) for a prediction [(label, prob), ...] sorted by prob."""
    if not top_k:
        return False, "no prediction"
    label, p1 = top_k[0]
    p2 = top_k[1][1] if len(top_k) > 1 else 0.0
    if label == BACKGROUND_LABEL:
        return False, "background"
    if p1 < cfg.confidence_threshold:
        return False, "low confidence"
    if p1 - p2 < cfg.margin:
        return False, "ambiguous"
    return True, "ok"


def _has_hand(vec: np.ndarray) -> bool:
    return bool(np.any(vec[LEFT_SLICE]) or np.any(vec[RIGHT_SLICE]))


class StreamingRecognizer:
    def __init__(self, predict_fn: PredictFn, cfg: InferenceConfig | None = None,
                 on_segment: Callable[[np.ndarray, Event], None] | None = None):
        self.predict_fn = predict_fn
        self.cfg = cfg or InferenceConfig()
        self.on_segment = on_segment
        self.fps = REFERENCE_FPS
        self.reset()

    @property
    def fps(self) -> float:
        return self._fps

    @fps.setter
    def fps(self, value: float | None):
        """Measured camera frame rate (clamped to 5-60); None keeps the current value."""
        if value:
            self._fps = float(min(max(value, 5.0), 60.0))

    def _n(self, frames_at_30: int) -> int:
        """A frame count defined at 30 fps, converted to the current frame rate."""
        return max(1, int(round(frames_at_30 * self._fps / REFERENCE_FPS)))

    def reset(self):
        self.segment: list[np.ndarray] = []
        self.idle = 0              # quiet frames (no hands, or resting still outside a sign)
        self.still_run = 0         # consecutive still frames inside the current sign
        self.in_sign = False
        self.words: list[str] = []
        self.last_top_k: list = []
        self.last_event: Event | None = None
        self.motion: float | None = None   # smoothed hand motion (shoulder widths / frame)
        self._prev: np.ndarray | None = None
        self._pre_roll: deque = deque(maxlen=max(1, self.cfg.pre_roll_frames))

    @property
    def state(self) -> str:
        if self.in_sign:
            return "signing"
        return "resting" if self._prev is not None and _has_hand(self._prev) else "waiting"

    # ------------------------------------------------------------------ input
    def push(self, vec: np.ndarray) -> list[Event]:
        cfg = self.cfg
        events: list[Event] = []
        has_hand = _has_hand(vec)
        prev, self._prev = self._prev, vec

        if not has_hand:
            self.motion = None
            self._pre_roll.clear()
            self.idle += 1
            if self.in_sign:
                self.segment.append(vec)  # keep a few blank frames; trimmed later anyway
                if self.idle >= self._n(cfg.idle_frames_to_end_sign):
                    events += self._finish("hands left")
            elif self.words and self.idle >= self._n(cfg.idle_frames_to_end_sentence):
                events.append(self.end_sentence())
            return events

        m = frame_motion(prev, vec) if prev is not None else None
        if m is None:            # hands just appeared: unknown motion, treat as moving
            self.motion = None
            still = False
        else:
            a = cfg.motion_smoothing
            self.motion = m if self.motion is None else a * m + (1 - a) * self.motion
            # threshold is per frame at 30 fps: at 15 fps the same hand speed moves 2x per frame
            still = self.motion < cfg.still_motion * REFERENCE_FPS / self._fps

        if not self.in_sign:
            if still:            # hands resting in view: wait, counts as quiet time
                self._pre_roll.append(vec)
                self.idle += 1
                if self.words and self.idle >= self._n(cfg.idle_frames_to_end_sentence):
                    events.append(self.end_sentence())
                return events
            self.in_sign, self.still_run, self.idle = True, 0, 0
            self.segment = list(self._pre_roll)
            self._pre_roll.clear()

        self.idle = 0
        self.segment.append(vec)
        self.still_run = self.still_run + 1 if still else 0
        if self.still_run >= self._n(cfg.still_frames_to_end_sign):
            # drop most of the trailing still frames, keep a short hold
            keep = len(self.segment) - self.still_run + min(3, self.still_run)
            self.segment = self.segment[:keep]
            events += self._finish("hands still")
            self.idle = self.still_run  # the still part already counts as quiet time
        elif len(self.segment) >= self._n(cfg.max_sign_frames):
            events += self._finish("too long")
        return events

    # --------------------------------------------------------------- segments
    def _finish(self, why: str) -> list[Event]:
        cfg = self.cfg
        seg = np.stack(self.segment) if self.segment else np.zeros((0, 0), np.float32)
        self.segment, self.in_sign, self.still_run = [], False, 0
        self._pre_roll.clear()
        if len(seg) == 0:
            return []

        hand_frames = int(sum(_has_hand(v) for v in seg))
        meta = dict(frames=len(seg), fps=self._fps)
        if why == "too long":
            ev = Event("discarded", reason="too long", **meta)
        elif hand_frames < self._n(cfg.min_sign_frames):
            ev = Event("discarded", reason="too short", **meta)
        elif hand_travel(seg) < cfg.min_hand_travel:
            ev = Event("discarded", reason="too little motion", **meta)
        else:
            top = self.predict_fn(seg)
            self.last_top_k = top
            ok, reason = decide(top, cfg)
            label, conf = top[0] if top else (None, 0.0)
            if ok:
                if not self.words or self.words[-1] != label:  # drop accidental repeats
                    self.words.append(label)
                ev = Event("word", label, conf, top, reason=why, **meta)
            else:
                ev = Event("rejected", label, conf, top, reason=reason, **meta)

        self.last_event = ev
        if self.on_segment is not None:
            self.on_segment(seg, ev)
        return [ev]

    def sentence_pause(self) -> bool:
        """True once the hands have been quiet long enough to end a sentence (~1.5 s)."""
        return not self.in_sign and self.idle >= self._n(self.cfg.idle_frames_to_end_sentence)

    def end_sentence(self) -> Event:
        ev = Event("sentence_end", words=list(self.words))
        self.words = []
        return ev

    def flush(self) -> list[Event]:
        """Call at the end of a video file."""
        events = self._finish("end of input") if self.segment else []
        if self.words:
            events.append(self.end_sentence())
        return events
