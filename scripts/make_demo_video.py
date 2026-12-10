"""Build "sentence" demo videos from ASL Citizen TEST-split clips (signers never seen in training).

    python -m scripts.make_demo_video --words mother deaf / who help / yes go
    python -m scripts.make_demo_video --words who help --signer P22 --gap 1.2
    python -m inference.sentence_detection --model models/combined.pt --video demo/who_help.mp4 --no-speech

For every sentence ("/" separates sentences) one video is written to --out (default demo/,
git-ignored) plus a .json listing the clips used. Clips come only from the official ASL Citizen
test split (datasets/ASL_CITIZEN/splits.json) and the signer must not appear in the train/val
CSVs. One signer for the whole sentence is preferred; if nobody signed every word, the fewest
signers are mixed.

Each clip is trimmed to its hand activity (MediaPipe) with a few frames of margin, resampled to
--fps and letterboxed to --size. Between signs there are ~--gap seconds of idle frames: the
clip's own hands-down lead-in, played back and forth (a frozen frame if there is none). The
video ends with --tail seconds of idle frames, so the live recogniser finishes the sentence.

ASL Citizen is licensed for non-commercial research only and may not be redistributed:
keep the generated videos local. A short annotated GIF in the docs is a judgement call; check
the license before publishing one.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from core.config import DATASETS_DIR, LEFT_SLICE, RIGHT_SLICE, ROOT
from scripts.prepare_asl_citizen import META_DIR, RAW_DIR, SPLITS, ensure_meta

AC_DIR = DATASETS_DIR / "ASL_CITIZEN"


# ------------------------------------------------------------------ metadata
def load_participants(meta_dir: Path = META_DIR) -> tuple[dict[str, str], dict[str, set[str]]]:
    """(video stem -> participant id, split -> participant ids) from the official split CSVs
    (fetched once, metadata only, and cached in meta_dir)."""
    ensure_meta(meta_dir)
    stem_pid, split_pids = {}, defaultdict(set)
    for s in SPLITS:
        with open(meta_dir / f"{s}.csv", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                stem_pid[Path(r["Video file"]).stem] = r["Participant ID"]
                split_pids[s].add(r["Participant ID"])
    return stem_pid, split_pids


def test_clips(splits_json: Path, stem_pid: dict, split_pids: dict) -> dict[str, dict[str, list[str]]]:
    """class -> participant -> [video stems], test split only, unseen signers only."""
    seen = split_pids["train"] | split_pids["val"]
    out: dict = defaultdict(lambda: defaultdict(list))
    for key, split in json.loads(splits_json.read_text()).items():
        if split != "test":
            continue
        cls, stem = key.split("/", 1)
        pid = stem_pid.get(stem)
        if pid is None or pid in seen:
            continue
        out[cls][pid].append(stem)
    return out


def clip_path(cls: str, stem: str, ac_dir: Path = AC_DIR) -> Path:
    """The linked video, or the raw download if the link is broken."""
    for p in (ac_dir / cls / f"{stem}.mp4", RAW_DIR / f"{stem}.mp4"):
        if p.exists():
            return p.resolve()
    raise SystemExit(f"video for {cls}/{stem} not found in {ac_dir} or {RAW_DIR}")


def choose_signers(words: list[str], clips: dict, signer: str | None, rng: random.Random) -> list[str]:
    """One participant per word: a single signer for all words if possible."""
    missing = [w for w in words if not clips.get(w)]
    if missing:
        raise SystemExit(f"no ASL Citizen test clips for {missing}; available: {sorted(clips)}")
    if signer:
        lacking = [w for w in words if signer not in clips[w]]
        if lacking:
            raise SystemExit(f"signer {signer} has no test clip for {lacking}")
        return [signer] * len(words)
    common = sorted(set.intersection(*(set(clips[w]) for w in words)))
    if common:
        return [rng.choice(common)] * len(words)
    # nobody signed every word: greedily reuse the signer covering most of the remaining words
    out: list[str | None] = [None] * len(words)
    while None in out:
        todo = [i for i, p in enumerate(out) if p is None]
        cover = Counter(p for i in todo for p in clips[words[i]])
        best = max(sorted(cover), key=cover.get)
        for i in todo:
            if best in clips[words[i]]:
                out[i] = best
    return out  # type: ignore[return-value]


# ------------------------------------------------------------------- frames
def read_resampled(path: Path, fps: float, size: tuple[int, int]) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    src = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        src.append(frame)
    cap.release()
    if not src:
        raise SystemExit(f"cannot read {path}")
    n_out = max(1, int(round(len(src) / src_fps * fps)))
    idx = np.minimum((np.arange(n_out) * src_fps / fps).astype(int), len(src) - 1)
    return [letterbox(src[i], size) for i in idx]


def letterbox(frame: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    w, h = size
    fh, fw = frame.shape[:2]
    s = min(w / fw, h / fh)
    nw, nh = int(round(fw * s)), int(round(fh * s))
    out = np.zeros((h, w, 3), np.uint8)
    x, y = (w - nw) // 2, (h - nh) // 2
    out[y:y + nh, x:x + nw] = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
    return out


def hand_mask(frames: list[np.ndarray], extractor) -> np.ndarray:
    extractor.reset()
    out = []
    for f in frames:
        v, _ = extractor.process(f)
        out.append(bool(v[LEFT_SLICE].any() or v[RIGHT_SLICE].any()))
    return np.array(out)


def sign_span(mask: np.ndarray, margin: int, min_run: int = 4) -> tuple[int, int]:
    """[start, end) around the hand activity: from the first run of >= min_run hand frames
    (skips a stray detection like a hand passing the mouse) to the last hand frame."""
    hits = np.flatnonzero(mask)
    if len(hits) == 0:
        return 0, len(mask)
    start = hits[0]
    for i in hits:
        if mask[i:i + min_run].all():
            start = i
            break
    end = hits[-1] + 1
    return max(0, start - margin), min(len(mask), end + margin)


def idle_frames(frames: list[np.ndarray], mask: np.ndarray, n: int, guard: int = 8) -> list[np.ndarray]:
    """n frames without hands: the clip's hands-down lead-in played back and forth.

    The ``guard`` frames just before the hands appear are left out (up to half the lead-in):
    there a hand is often half in view, and the live tracker may still pick it up, which
    would restart the sentence-end timer in the middle of the idle part."""
    if n <= 0:
        return []
    lead = []
    for f, has_hand in zip(frames, mask):
        if has_hand:
            break
        lead.append(f)
    if not lead:  # no hand-free frame at the start: try the end, else hold the first frame
        for f, has_hand in zip(reversed(frames), reversed(mask)):
            if has_hand:
                break
            lead.insert(0, f)
        lead = lead[min(guard, len(lead) // 2):]
    else:
        lead = lead[:len(lead) - min(guard, len(lead) // 2)]
    lead = lead or frames[:1]
    cycle = lead + lead[-2:0:-1] if len(lead) > 2 else lead
    return [cycle[i % len(cycle)] for i in range(n)]


# --------------------------------------------------------------------- build
def build_sentence(words, clips, args, rng, extractor) -> tuple[list[np.ndarray], dict]:
    signers = choose_signers(words, clips, args.signer, rng)
    size, fps = args.size, args.fps
    gap, margin = int(round(args.gap * fps)), int(round(args.margin * fps))
    frames: list[np.ndarray] = []
    info = {"words": words, "fps": fps, "size": list(size), "split": "test", "clips": []}
    for i, (w, pid) in enumerate(zip(words, signers)):
        stem = rng.choice(sorted(clips[w][pid]))
        clip = read_resampled(clip_path(w, stem, args.dataset), fps, size)
        mask = hand_mask(clip, extractor)
        a, b = sign_span(mask, margin)
        lead_in = args.head if i == 0 else args.gap
        frames += idle_frames(clip, mask, int(round(lead_in * fps)) if i == 0 else gap)
        start = len(frames)
        frames += clip[a:b]
        info["clips"].append({"word": w, "participant": pid, "video": f"{stem}.mp4",
                              "start_s": round(start / fps, 2), "end_s": round(len(frames) / fps, 2)})
        last_clip, last_mask = clip, mask
    frames += idle_frames(last_clip[::-1], last_mask[::-1], int(round(args.tail * fps)))
    info["signers"] = sorted(set(signers))
    info["seconds"] = round(len(frames) / fps, 2)
    return frames, info


def write_video(frames: list[np.ndarray], path: Path, fps: float) -> None:
    from inference.video_io import open_writer, reencode_h264
    h, w = frames[0].shape[:2]
    writer = open_writer(path, fps, w, h)
    for f in frames:
        writer.write(f)
    writer.release()
    reencode_h264(path)


def split_sentences(tokens: list[str]) -> list[list[str]]:
    out, cur = [], []
    for t in tokens:
        if t == "/":
            if cur:
                out.append(cur)
            cur = []
        else:
            cur.append(t.lower())
    if cur:
        out.append(cur)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--words", nargs="+", required=True, help='class names; "/" starts a new sentence')
    ap.add_argument("--out", type=Path, default=ROOT / "demo")
    ap.add_argument("--signer", help="use this ASL Citizen participant (e.g. P22) for every word")
    ap.add_argument("--seed", type=int, default=0, help="which signer / clip is picked")
    ap.add_argument("--gap", type=float, default=1.0, help="idle seconds between signs")
    ap.add_argument("--head", type=float, default=0.5, help="idle seconds before the first sign")
    ap.add_argument("--tail", type=float, default=2.5, help="idle seconds after the last sign")
    ap.add_argument("--margin", type=float, default=0.15, help="seconds kept before/after the hands are visible")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--size", default="640x480", help="WxH, clips are letterboxed into it")
    ap.add_argument("--dataset", type=Path, default=AC_DIR,
                    help="ASL Citizen folder from prepare_asl_citizen (<class>/*.mp4 + splits.json), "
                         "e.g. datasets/ASL_CITIZEN_PATIENT for the healthcare signs")
    args = ap.parse_args(argv)
    args.splits = args.dataset / "splits.json"
    args.size = tuple(int(x) for x in args.size.lower().split("x"))

    sentences = split_sentences(args.words)
    if not sentences:
        ap.error("no words given")
    if not args.splits.exists():
        raise SystemExit(f"{args.splits} not found: run python -m scripts.prepare_asl_citizen first")
    stem_pid, split_pids = load_participants()
    clips = test_clips(args.splits, stem_pid, split_pids)

    from core.landmarks import LandmarkExtractor
    with LandmarkExtractor() as ex:  # same detector as the live apps (pose decides hand slots)
        for words in sentences:
            rng = random.Random(f"{args.seed}:{' '.join(words)}")
            frames, info = build_sentence(words, clips, args, rng, ex)
            path = args.out / f"{'_'.join(words)}.mp4"
            write_video(frames, path, args.fps)
            path.with_suffix(".json").write_text(json.dumps(info, indent=1))
            print(f"{path}  {info['seconds']} s  signer(s) {', '.join(info['signers'])}  "
                  + "  ".join(f"{c['word']}@{c['start_s']}s" for c in info["clips"]))


if __name__ == "__main__":
    sys.exit(main())
