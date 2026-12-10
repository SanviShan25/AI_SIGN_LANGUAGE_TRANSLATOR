"""Save every segment the live recogniser produced, to see what the model saw.

    python -m inference.realtime_detection --debug            # -> debug_segments/
    python -m inference.sentence_detection --debug my_folder

Per segment: <time>_<n>_<kind>_<label>.npy (raw landmarks, T x 147) and a .json with
kind, reason, label, confidence, top-3, frame count, camera fps, duration and hand travel. Replay a
segment with ``Predictor().predict(np.load(path))``.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np

from core.config import ROOT
from core.motion import hand_travel
from core.recognizer import Event

DEFAULT_DEBUG_DIR = ROOT / "debug_segments"


class SegmentSaver:
    def __init__(self, folder: Path = DEFAULT_DEBUG_DIR):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.count = 0

    def __call__(self, segment: np.ndarray, ev: Event) -> Path:
        self.count += 1
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        label = re.sub(r"[^\w-]", "", str(ev.label or "-"))
        stem = f"{stamp}_{self.count:04d}_{ev.kind}_{label}"
        np.save(self.folder / f"{stem}.npy", segment.astype(np.float32))
        info = {
            "kind": ev.kind, "reason": ev.reason, "label": ev.label,
            "confidence": round(float(ev.confidence), 4),
            "top3": [(lbl, round(float(p), 4)) for lbl, p in ev.top_k[:3]],
            "frames": int(len(segment)),
            "fps": round(float(ev.fps), 1),
            "seconds": round(len(segment) / ev.fps, 2),
            "hand_travel": round(hand_travel(segment), 3),
        }
        (self.folder / f"{stem}.json").write_text(json.dumps(info, indent=1))
        return self.folder / f"{stem}.npy"
