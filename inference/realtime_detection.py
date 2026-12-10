"""Live webcam: word-level recognition (one prediction per sign).

    python -m inference.realtime_detection
    python -m inference.realtime_detection --model models/combined.pt --threshold 0.8 --margin 0.3 --debug

Sign, then hold your hands still (~0.4 s) or drop them out of view -> the sign is classified.
Keys: Q = quit, C = clear.
"""

import argparse
from pathlib import Path

import cv2

from core.config import CFG, CHECKPOINT_PATH
from core.landmarks import LandmarkExtractor, draw_landmarks, framing_hint
from core.model import Predictor
from core.recognizer import FpsMeter, StreamingRecognizer
from inference.debug import DEFAULT_DEBUG_DIR, SegmentSaver


def put(frame, text, y, color=(255, 255, 255), scale=0.8):
    cv2.putText(frame, text, (15, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4)
    cv2.putText(frame, text, (15, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--model", type=Path, default=CHECKPOINT_PATH,
                    help="checkpoint to load, e.g. models/combined.pt")
    ap.add_argument("--threshold", type=float, default=CFG.inference.confidence_threshold,
                    help="min top-1 probability to accept a word")
    ap.add_argument("--margin", type=float, default=CFG.inference.margin,
                    help="min gap between top-1 and top-2 probability")
    ap.add_argument("--debug", nargs="?", const=DEFAULT_DEBUG_DIR, type=Path, metavar="DIR",
                    help="save every segment (.npy + .json with top-3) to DIR (default debug_segments/)")
    args = ap.parse_args()
    CFG.inference.confidence_threshold, CFG.inference.margin = args.threshold, args.margin

    predictor = Predictor(args.model)
    saver = SegmentSaver(args.debug) if args.debug else None
    rec = StreamingRecognizer(predictor.predict, CFG.inference, on_segment=saver)
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit("Webcam not found")
    print(f"{len(predictor.sign_classes)} signs loaded (threshold {args.threshold}, margin {args.margin}). Q = quit")
    if saver:
        print("debug: saving segments to", saver.folder)

    last_msg, bad_frames, meter = "", 0, FpsMeter()
    with LandmarkExtractor() as ex:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            vec, dbg = ex.process(frame)
            rec.fps = meter.tick()       # thresholds follow the real camera frame rate
            hint = framing_hint(vec)
            bad_frames = bad_frames + 1 if hint else 0
            for ev in rec.push(vec):
                if ev.kind == "word":
                    last_msg = f"{ev.label.upper()}  ({ev.confidence:.0%})"
                elif ev.kind == "rejected":
                    last_msg = ("-" if ev.reason == "background"
                                else f"not sure... ({ev.label}? {ev.confidence:.0%}, {ev.reason})")
                elif ev.kind == "discarded" and saver:
                    last_msg = f"(ignored: {ev.reason})"
                elif ev.kind == "sentence_end":
                    rec.words.clear()


            show = cv2.flip(draw_landmarks(frame, dbg), 1)
            put(show, f"{rec.state.upper()}   {rec.fps:.0f} fps", 30, (0, 255, 255) if rec.in_sign else (200, 200, 200), 0.6)
            put(show, last_msg, 70, (0, 255, 0), 1.1)
            for i, (lbl, p) in enumerate(rec.last_top_k[:3]):
                put(show, f"{lbl}: {p:.0%}", 110 + 28 * i, scale=0.6)
            if bad_frames > 15:
                put(show, hint, show.shape[0] - 20, (0, 165, 255), 0.55)
            cv2.imshow("Sign recognition", show)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                rec.reset()
                last_msg = ""

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
