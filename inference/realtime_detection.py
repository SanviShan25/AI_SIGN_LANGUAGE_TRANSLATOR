"""Live webcam (or a video file): word-level recognition (one prediction per sign).

    python -m inference.realtime_detection
    python -m inference.realtime_detection --model models/combined.pt --threshold 0.8 --margin 0.3 --debug
    python -m inference.realtime_detection --model models/combined.pt --video demo/mother_deaf.mp4 --loop
    python -m inference.realtime_detection --model models/patient.pt --offline

Sign, then hold your hands still (~0.4 s) or drop them out of view -> the sign is classified.
A --video is processed exactly like the camera stream, at the video's own frame rate.
Keys: Q = quit, C = clear.
"""

import argparse
from pathlib import Path

import cv2

from core.config import CFG, CHECKPOINT_PATH
from core.landmarks import LandmarkExtractor, draw_landmarks, draw_skeleton, framing_hint
from core.model import load_predictor
from core.offline import LABEL as OFFLINE_LABEL, enable_offline, is_offline
from core.recognizer import StreamingRecognizer
from inference.debug import DEFAULT_DEBUG_DIR, SegmentSaver
from inference.video_io import (FrameSource, add_source_args, check_source_args, finish_output,
                                output_for)


def put(frame, text, y, color=(255, 255, 255), scale=0.8, x=15):
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


def put_offline_badge(frame, y=30):
    """Top-right "OFFLINE MODE" tag when offline/privacy mode is on."""
    if not is_offline():
        return
    (w, _), _ = cv2.getTextSize(OFFLINE_LABEL, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    put(frame, OFFLINE_LABEL, y, (120, 255, 120), 0.6, x=frame.shape[1] - w - 15)


def setup(args):
    """--offline, then the model and its decision rule (CLI flags > checkpoint > defaults)."""
    if args.offline:
        enable_offline()
    predictor = load_predictor(args.model)  # .pt, or an ONNX export (scripts/export_onnx.py)
    source = predictor.apply_thresholds(CFG.inference, args.threshold, args.margin)
    print(f"{len(predictor.sign_classes)} signs loaded (threshold {CFG.inference.confidence_threshold}, "
          f"margin {CFG.inference.margin}, from {source})" + ("  [offline mode]" if is_offline() else ""))
    return predictor


def main():
    ap = argparse.ArgumentParser()
    add_source_args(ap)
    ap.add_argument("--model", type=Path, default=CHECKPOINT_PATH,
                    help="checkpoint to load, e.g. models/combined.pt")
    ap.add_argument("--threshold", type=float,
                    help="min top-1 probability to accept a word (default: the value tuned for the "
                         f"model and stored in it, else {CFG.inference.confidence_threshold})")
    ap.add_argument("--margin", type=float,
                    help="min gap between top-1 and top-2 probability (default: the model's tuned "
                         f"value, else {CFG.inference.margin})")
    ap.add_argument("--offline", action="store_true",
                    help="offline/privacy mode, same as SIGN_OFFLINE=1: no cloud LLM, no online speech")
    ap.add_argument("--debug", nargs="?", const=DEFAULT_DEBUG_DIR, type=Path, metavar="DIR",
                    help="save every segment (.npy + .json with top-3) to DIR (default debug_segments/)")
    args = ap.parse_args()
    check_source_args(ap, args)
    predictor = setup(args)
    saver = SegmentSaver(args.debug) if args.debug else None
    rec = StreamingRecognizer(predictor.predict, CFG.inference, on_segment=saver)
    src = FrameSource(args.camera, args.video, args.loop)
    out = output_for(args, "Sign recognition", src.file_fps)
    mirror = (not src.is_file) if args.mirror is None else args.mirror
    print("Q = quit")
    if saver:
        print("debug: saving segments to", saver.folder)

    last_msg, bad_frames, last = "", 0, None

    def handle(events):
        nonlocal last_msg
        for ev in events:
            if ev.kind == "word":
                last_msg = f"{predictor.display(ev.label)}  ({ev.confidence:.0%})"
                print("word:", ev.label, f"{ev.confidence:.0%}")
            elif ev.kind == "rejected":
                last_msg = ("-" if ev.reason == "background" else
                            f"not sure... ({predictor.display(ev.label)}? {ev.confidence:.0%}, {ev.reason})")
            elif ev.kind == "discarded" and saver:
                last_msg = f"(ignored: {ev.reason})"
            elif ev.kind == "sentence_end":
                rec.words.clear()

    def draw(frame, dbg, hint):
        show = draw_skeleton(frame.shape, dbg) if args.skeleton else draw_landmarks(frame, dbg)
        show = cv2.flip(show, 1) if mirror else show
        put(show, f"{rec.state.upper()}   {rec.fps:.0f} fps", 30, (0, 255, 255) if rec.in_sign else (200, 200, 200), 0.6)
        put_offline_badge(show)
        put(show, last_msg, 70, (0, 255, 0), 1.1)
        for i, (lbl, p) in enumerate(rec.last_top_k[:3]):
            put(show, f"{predictor.display(lbl)}: {p:.0%}", 110 + 28 * i, scale=0.6)
        if bad_frames > 15:
            put(show, hint, show.shape[0] - 20, (0, 165, 255), 0.55)
        return show

    with LandmarkExtractor() as ex:
        while True:
            ok, frame, restarted = src.read()
            if not ok:
                break
            if restarted:            # looping a video: finish the last pass, start tracking afresh
                handle(rec.flush())
                ex.reset()
            vec, dbg = ex.process(frame)
            rec.fps = src.fps
            hint = framing_hint(vec)
            bad_frames = bad_frames + 1 if hint else 0
            handle(rec.push(vec))

            last = (frame, dbg, hint)
            key = out.show(draw(*last))
            if key == ord("q"):
                break
            if key == ord("c"):
                rec.reset()
                last_msg = ""

        if src.is_file and last is not None and not args.loop:
            handle(rec.flush())      # end of the video finishes the last sign
            out.hold(draw(*last), 1.5)

    src.release()
    finish_output(args, out)


if __name__ == "__main__":
    main()
