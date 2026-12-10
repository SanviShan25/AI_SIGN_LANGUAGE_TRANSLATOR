"""Record yourself NOT signing (sitting, talking, scratching your face, resting hands on the
desk, reaching for things...) and slice it into "_none" background clips.

    python -m data_collection.record_background --seconds 60

SPACE starts the recording (after a 3 s countdown), Q quits. The recording is cut into
1-2.5 s clips saved as datasets/background_landmarks/_none/rec_<time>_<n>.npy. Clips are
split BY TIME (first 70 % train, next 15 % val, last 15 % test) and written to
datasets/background_landmarks/splits.json, so neighbouring slices never leak between
training and test. Retrain afterwards (see scripts/make_background.py).
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from core.config import BACKGROUND_LABEL, CFG
from core.landmarks import LandmarkExtractor, draw_landmarks
from core.preprocessing import hands_present
from scripts.make_background import BACKGROUND_DIR


def slice_recording(frames: np.ndarray, rng: np.random.Generator, min_len: int = 30, max_len: int = 75,
                    min_hand_frames: int = 8, fractions=(0.70, 0.15, 0.15)) -> list[tuple[np.ndarray, str]]:
    """Cut a (T, 147) recording into (clip, split) pairs. The recording is first divided
    into contiguous train/val/test blocks, then each block into non-overlapping clips."""
    t = len(frames)
    b1 = int(t * fractions[0])
    b2 = int(t * (fractions[0] + fractions[1]))
    out = []
    for part, (a, b) in zip(("train", "val", "test"), ((0, b1), (b1, b2), (b2, t))):
        pos = a
        while pos + min_len <= b:
            n = int(rng.integers(min_len, max_len + 1))
            clip = frames[pos: min(pos + n, b)]
            pos += len(clip)
            if hands_present(clip).sum() >= min_hand_frames:
                out.append((clip, part))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--out", type=Path, default=BACKGROUND_DIR)
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit("Webcam not found")

    frames, state, t0 = [], "ready", 0.0
    with LandmarkExtractor() as ex:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            vec, dbg = ex.process(frame)
            now = time.time()
            if state == "countdown" and now >= t0:
                state, t0 = "recording", now
            if state == "recording":
                frames.append(vec)
                if now - t0 >= args.seconds:
                    break
            show = cv2.flip(draw_landmarks(frame.copy(), dbg), 1)
            msg = {"ready": "SPACE = start, Q = quit. Then just sit, talk, move normally - don't sign.",
                   "countdown": f"starting in {t0 - now:.0f}...",
                   "recording": f"REC {now - t0:4.0f}/{args.seconds:.0f}s  ({len(frames)} frames)"}[state]
            cv2.putText(show, msg, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            cv2.imshow("Record background", show)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" ") and state == "ready":
                state, t0 = "countdown", now + 3
    cap.release()
    cv2.destroyAllWindows()

    if len(frames) < 30:
        raise SystemExit("Nothing recorded.")
    clips = slice_recording(np.stack(frames), np.random.default_rng(), min_hand_frames=CFG.features.min_frames)
    out_dir = args.out / BACKGROUND_LABEL
    out_dir.mkdir(parents=True, exist_ok=True)
    sj = args.out / "splits.json"
    split_map = json.loads(sj.read_text()) if sj.exists() else {}
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    for i, (clip, part) in enumerate(clips):
        stem = f"rec_{stamp}_{i:03d}"
        np.save(out_dir / f"{stem}.npy", clip.astype(np.float32))
        split_map[f"{BACKGROUND_LABEL}/{stem}"] = part
    sj.write_text(json.dumps(split_map, indent=0, sort_keys=True))
    counts = {p: sum(1 for _, s in clips if s == p) for p in ("train", "val", "test")}
    print(f"saved {len(clips)} background clips with hands visible {counts} -> {out_dir}")
    print("Retrain: python -m training.train_transformer --data datasets/landmarks "
          "datasets/asl_citizen_landmarks datasets/background_landmarks --out models/combined.pt --reports reports/combined")


if __name__ == "__main__":
    main()
