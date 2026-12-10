"""Build the background class "_none" (= not a sign) from existing landmark data, no recording needed.

    python -m scripts.make_background
    python -m training.train_transformer --data datasets/landmarks datasets/asl_citizen_landmarks \\
        datasets/background_landmarks --out models/combined.pt --reports reports/combined

Clip kinds (all derived from real landmark frames of the source datasets):
  edge    hand-visible but low-motion frames before / after the sign in a source video
  static  one real frame (hands resting low, near the face, mid-sign...) held still for 0.7-2 s,
          with MediaPipe-like jitter and a small drift
  drift   one real frame whose hands wander slowly and rotate a little (fidgeting, adjusting)
  move    a smooth move between two real frames from DIFFERENT classes (generic hand movement
          that is not one of the signs)

Every generated clip inherits the train/val/test split of the clip(s) it came from
(ASL Citizen: official signer split from its splits.json; WLASL: reports/split.json), so the
held-out background clips come only from held-out videos / signers. Output:
datasets/background_landmarks/_none/gen_*.npy + splits.json. Re-running replaces gen_* clips
and keeps clips recorded with data_collection.record_background (rec_*).
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from core.config import (BACKGROUND_LABEL, CFG, DATASETS_DIR, HAND_POINTS, LANDMARK_DIR, LEFT_SLICE,
                         REPORTS_DIR, RIGHT_SLICE, data_path)
from core.motion import body_scale, clip_motion
from core.preprocessing import hands_present

BACKGROUND_DIR = DATASETS_DIR / "background_landmarks"
DEFAULT_SOURCES = [LANDMARK_DIR, DATASETS_DIR / "asl_citizen_landmarks"]


# ------------------------------------------------------------------ splits
def source_splits(roots: list[Path], fallback_split: Path) -> dict[str, str]:
    """realpath(npy) -> split, from <root>/splits.json or the benchmark split file."""
    out = {}
    if fallback_split.exists():
        sp = json.loads(fallback_split.read_text())
        for part in ("train", "val", "test"):
            for f, _ in sp.get(part, []):
                out[os.path.realpath(data_path(f))] = part
    for root in roots:
        sj = root / "splits.json"
        if sj.exists():
            for key, part in json.loads(sj.read_text()).items():
                out[os.path.realpath(root / f"{key}.npy")] = part
    return out


# ------------------------------------------------------------- generators
def _jitter(raw: np.ndarray, rng, sigma: float) -> np.ndarray:
    pts = raw.reshape(len(raw), -1, 3).copy()
    present = np.any(pts != 0, axis=2, keepdims=True)
    noise = rng.normal(0, sigma, pts.shape).astype(np.float32)
    noise[..., 2] = 0
    return np.where(present, pts + noise, 0).reshape(len(raw), -1).astype(np.float32)


def _move_hands(frames: np.ndarray, offsets: dict, angles: dict | None = None) -> np.ndarray:
    """Rigidly shift (T,2) and rotate (T,) each hand slot around its wrist."""
    out = frames.copy()
    for sl, off in offsets.items():
        h = out[:, sl].reshape(len(out), HAND_POINTS, 3)
        if not np.any(h):
            continue
        if angles is not None and sl in angles:
            a = angles[sl]
            c, s = np.cos(a)[:, None], np.sin(a)[:, None]
            rel = h[..., :2] - h[:, :1, :2]
            h[..., 0] = h[:, :1, 0] + c * rel[..., 0] - s * rel[..., 1]
            h[..., 1] = h[:, :1, 1] + s * rel[..., 0] + c * rel[..., 1]
        h[..., :2] += off[:, None, :]
        out[:, sl] = h.reshape(len(out), -1)
    return out


def _smooth_path(rng, t: int, length: float) -> np.ndarray:
    """(t, 2) smooth random path starting at 0 whose total length is ~``length``."""
    knots = rng.normal(0, 1, (4, 2))
    x = np.linspace(0, 3, t)
    path = np.stack([np.interp(x, np.arange(4), knots[:, k]) for k in range(2)], 1)
    path -= path[0]
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
    return (path * (length / max(seg, 1e-6))).astype(np.float32)


def pick_frame(raw: np.ndarray, rng) -> np.ndarray | None:
    idx = np.flatnonzero(hands_present(raw))
    if len(idx) == 0:
        return None
    if rng.random() < 0.5:  # where hands enter / leave the view: resting low, lap, desk
        pool = np.concatenate([idx[:3], idx[-3:]])
    else:                   # anywhere, e.g. hands near the face mid-sign
        pool = idx
    return raw[rng.choice(pool)]


def make_static(frame, rng) -> np.ndarray:
    t = int(rng.integers(20, 61))
    scale = body_scale(frame) or 0.3
    clip = np.repeat(frame[None], t, 0)
    drift = {sl: np.linspace(0, 1, t)[:, None] * rng.normal(0, 0.03 * scale, 2) for sl in (LEFT_SLICE, RIGHT_SLICE)}
    clip = _move_hands(clip, drift)
    return _jitter(clip, rng, rng.uniform(0.002, 0.006))


def make_drift(frame, rng) -> np.ndarray:
    t = int(rng.integers(25, 76))
    scale = body_scale(frame) or 0.3
    offs, angs = {}, {}
    for sl in (LEFT_SLICE, RIGHT_SLICE):
        offs[sl] = _smooth_path(rng, t, rng.uniform(0.3, 1.2) * scale)
        angs[sl] = np.linspace(0, np.deg2rad(rng.uniform(-25, 25)), t)
    clip = _move_hands(np.repeat(frame[None], t, 0), offs, angs)
    return _jitter(clip, rng, rng.uniform(0.002, 0.005))


def make_move(f1, f2, rng) -> np.ndarray | None:
    """Ease-in/out interpolation between two frames with the same visible hands."""
    p1 = [bool(np.any(f1[sl])) for sl in (LEFT_SLICE, RIGHT_SLICE)]
    p2 = [bool(np.any(f2[sl])) for sl in (LEFT_SLICE, RIGHT_SLICE)]
    if p1 != p2 or not any(p1):
        return None
    t = int(rng.integers(15, 46))
    w = (0.5 - 0.5 * np.cos(np.linspace(0, np.pi, t)))[:, None].astype(np.float32)
    clip = (1 - w) * f1[None] + w * f2[None]
    return _jitter(clip, rng, rng.uniform(0.002, 0.005))


def edge_clips(raw: np.ndarray, min_frames: int, still: float) -> list[np.ndarray]:
    """Low-motion hand-visible runs before the first / after the last real movement."""
    idx = np.flatnonzero(hands_present(raw))
    if len(idx) < min_frames:
        return []
    m = np.nan_to_num(clip_motion(raw), nan=0.0)
    sm = np.convolve(m, np.ones(3) / 3, "same")
    moving = np.flatnonzero(sm > 1.5 * still)
    if len(moving) == 0:
        return []
    out = []
    lead = raw[idx[0]: moving[0]]
    trail = raw[moving[-1] + 1: idx[-1] + 1]
    for part in (lead, trail):
        if hands_present(part).sum() >= min_frames:
            out.append(part)
    return out


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", type=Path, nargs="+", default=DEFAULT_SOURCES)
    ap.add_argument("--split-file", type=Path, default=REPORTS_DIR / "split.json",
                    help="split for sources without a splits.json (the WLASL benchmark split)")
    ap.add_argument("--out", type=Path, default=BACKGROUND_DIR)
    ap.add_argument("--static", type=float, default=0.10, help="static clips per source clip")
    ap.add_argument("--drift", type=float, default=0.10, help="drift clips per source clip")
    ap.add_argument("--move", type=float, default=0.06, help="move clips per source clip")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    splits = source_splits(args.sources, args.split_file)
    by_split: dict[str, list[tuple[str, Path]]] = defaultdict(list)  # split -> [(class, file)]
    skipped = 0
    for root in args.sources:
        for f in sorted(root.glob("*/*.npy")):
            if f.parent.name == BACKGROUND_LABEL:
                continue
            part = splits.get(os.path.realpath(f))
            if part is None:
                skipped += 1
                continue
            by_split[part].append((f.parent.name, f))
    if skipped:
        print(f"skipped {skipped} source clips without a known split")

    out_dir = args.out / BACKGROUND_LABEL
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("gen_*.npy"):
        old.unlink()
    sj = args.out / "splits.json"
    split_map = {k: v for k, v in (json.loads(sj.read_text()) if sj.exists() else {}).items()
                 if not k.startswith(f"{BACKGROUND_LABEL}/gen_")}

    stats: Counter = Counter()

    def save(clip, kind, part, n):
        stem = f"gen_{kind}_{part}_{n:05d}"
        np.save(out_dir / f"{stem}.npy", clip.astype(np.float32))
        split_map[f"{BACKGROUND_LABEL}/{stem}"] = part
        stats[(part, kind)] += 1

    n = 0
    min_frames = CFG.features.min_frames
    for part, items in sorted(by_split.items()):
        for cls, f in items:
            raw = np.load(f).astype(np.float32)
            for e in edge_clips(raw, min_frames, CFG.inference.still_motion):
                save(e, "edge", part, n := n + 1)
            if rng.random() < args.static and (fr := pick_frame(raw, rng)) is not None:
                save(make_static(fr, rng), "static", part, n := n + 1)
            if rng.random() < args.drift and (fr := pick_frame(raw, rng)) is not None:
                save(make_drift(fr, rng), "drift", part, n := n + 1)
            if rng.random() < args.move:
                for _ in range(10):  # partner from another class, same split
                    cls2, f2 = items[rng.integers(len(items))]
                    if cls2 == cls:
                        continue
                    a, b = pick_frame(raw, rng), pick_frame(np.load(f2), rng)
                    if a is not None and b is not None and (clip := make_move(a, b, rng)) is not None:
                        save(clip, "move", part, n := n + 1)
                        break

    sj.write_text(json.dumps(split_map, indent=0, sort_keys=True))
    kinds = sorted({k for _, k in stats})
    print(f"{'split':<6}" + "".join(f"{k:>8}" for k in kinds) + f"{'total':>8}")
    for part in ("train", "val", "test"):
        row = [stats[(part, k)] for k in kinds]
        print(f"{part:<6}" + "".join(f"{v:>8}" for v in row) + f"{sum(row):>8}")
    print(f"-> {out_dir}  (splits: {sj})")


if __name__ == "__main__":
    main()
