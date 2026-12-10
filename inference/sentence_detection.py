"""Full live pipeline: webcam (or a video file) -> signs -> gloss -> LLM sentence -> speech.

    python -m inference.sentence_detection
    python -m inference.sentence_detection --no-speech
    python -m inference.sentence_detection --model models/combined.pt --threshold 0.8 --margin 0.3 --debug
    python -m inference.sentence_detection --model models/combined.pt --video demo/mother_deaf.mp4 --loop
    python -m inference.sentence_detection --model models/patient.pt --offline   # nothing leaves the device
    python -m inference.sentence_detection --model models/combined.pt --video demo/mother_deaf.mp4 \\
        --no-speech --no-window --save demo/out.mp4 --gif docs/demo.gif

Sign words one after another (hold hands still ~0.4 s or drop them between signs).
Keep hands down ~1.5 s, or press ENTER, to finish the sentence.
A --video is processed exactly like the camera stream (same recogniser, overlay, LLM and
speech), at the video's own frame rate; the end of the video also finishes the sentence.
Keys: ENTER = finish sentence, BACKSPACE = delete last word, C = clear, Q = quit.

Confirm mode (default ON for the healthcare model, see core/confirm.py): after every sign the
top-3 are shown as options 1 / 2 / 3, plus 0 (or N) = none of these; unsure signs above the
lower bound are asked as "Did you mean ...?" instead of being dropped. Only confirmed words go
into the sentence. Answers are logged to logs/confirmations.jsonl (labels and choices only,
never video); --no-log turns that off.

    python -m inference.sentence_detection --model models/patient.pt --offline            # confirm on
    python -m inference.sentence_detection --model models/patient.pt --no-confirm
"""

import argparse
from pathlib import Path
import threading

import cv2

from core.config import CFG, CHECKPOINT_PATH
from core.landmarks import LandmarkExtractor, draw_landmarks, draw_skeleton, framing_hint
from core.recognizer import StreamingRecognizer
from inference.debug import DEFAULT_DEBUG_DIR, SegmentSaver
from inference.realtime_detection import put, put_offline_badge, setup
from inference.video_io import (FrameSource, add_source_args, check_source_args, finish_output,
                                output_for)
from core.confirm import LOG_PATH, ConfirmSession, confirm_default
from inference.confirm_ui import draw_prompt, key_to_choice
from llm_layer.grammar_correction import gloss_to_sentence
from speech.text_to_speech import speak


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
    ap.add_argument("--no-speech", action="store_true")
    ap.add_argument("--confirm", action=argparse.BooleanOptionalAction, default=None,
                    help="confirm mode (default: on for the healthcare model when a window is shown)")
    ap.add_argument("--lower-bound", type=float,
                    help="min top-1 probability for a 'Did you mean ...?' prompt (default: the "
                         "model's validation-tuned value, else 0.5)")
    ap.add_argument("--no-log", action="store_true", help="do not log confirmations")
    ap.add_argument("--auto-answer", type=int, choices=[0, 1, 2, 3],
                    help="answer every prompt with this option at once (for demos and tests, not patients)")
    args = ap.parse_args()
    check_source_args(ap, args)
    lower = args.lower_bound if args.lower_bound is not None else confirm_default(args.model)
    confirm_on = args.confirm if args.confirm is not None else (lower is not None and not args.no_window)
    if confirm_on and args.no_window and args.auto_answer is None:
        ap.error("--confirm with --no-window needs --auto-answer (nobody can press a key)")
    predictor = setup(args)
    saver = SegmentSaver(args.debug) if args.debug else None
    rec = StreamingRecognizer(lambda r: predictor.predict(r, top_k=4), CFG.inference, on_segment=saver)
    session = None
    if confirm_on:
        session = ConfirmSession(lower if lower is not None else 0.5, CFG.inference, model=args.model.name,
                                 log_path=None if args.no_log or args.auto_answer is not None else LOG_PATH)
        print(f"confirm mode: 1/2/3 = option, 0/N = none of these (lower bound {session.lower_bound})"
              + ("" if session.log_path is None else f"; log: {session.log_path}"))
    if saver:
        print("debug: saving segments to", saver.folder)
    src = FrameSource(args.camera, args.video, args.loop)
    out = output_for(args, "Sign -> Sentence", src.file_fps)
    mirror = (not src.is_file) if args.mirror is None else args.mirror

    state = {"sentence": "", "backend": "", "busy": False}
    history: list[str] = []
    jobs: list[threading.Thread] = []

    def finish(words):
        """LLM + speech. Webcam: in a thread so video never freezes. Video file: inline, so
        the sentence shows up at the right frame (also in --save / --no-window output)."""
        def job():
            state["busy"] = True
            sentence, backend = gloss_to_sentence(words)
            state.update(sentence=sentence, backend=backend, busy=False)
            history.append(sentence)
            print(f"{' '.join(words)}  ->  {sentence}  [{backend}]")
            if not args.no_speech:
                speak(sentence)
        if src.is_file:
            job()
        else:
            t = threading.Thread(target=job, daemon=True)
            t.start()
            jobs.append(t)

    def handle(events):
        for ev in events:
            if session is not None:
                if ev.kind in ("word", "rejected"):
                    rec.words.clear()        # sentences are built from confirmed words only
                    prompt = session.offer(ev.top_k)
                    if prompt:
                        print("ask:", prompt.question(predictor.display),
                              [f"{predictor.display(l)} {p:.0%}" for l, p in prompt.options])
                        if args.auto_answer is not None:
                            answer(args.auto_answer)
                continue
            if ev.kind == "word":
                print("word:", ev.label, f"{ev.confidence:.0%}")
            if ev.kind == "sentence_end" and ev.words:
                finish(ev.words)

    def answer(choice):
        word = session.answer(choice)
        print("word:", word, "(confirmed)") if word else print("none of these")

    def gloss_words():
        return session.confirmed if session is not None else rec.words

    def draw(frame, dbg, hint, bad_frames):
        show = draw_skeleton(frame.shape, dbg) if args.skeleton else draw_landmarks(frame, dbg)
        show = cv2.flip(show, 1) if mirror else show
        h = show.shape[0]
        cv2.rectangle(show, (0, h - 120), (show.shape[1], h), (0, 0, 0), -1)
        put(show, f"{rec.state.upper()}  {rec.fps:.0f} fps", 30, (0, 255, 255) if rec.in_sign else (180, 180, 180), 0.6)
        put_offline_badge(show)
        if bad_frames > 15:
            put(show, hint, 90, (0, 165, 255), 0.55)
        ev = rec.last_event
        if ev is not None:
            txt = (f"last: {predictor.display(ev.label)} {ev.confidence:.0%} ({ev.kind}, {ev.reason})" if ev.label
                   else f"last: ignored ({ev.reason})")
            put(show, txt, 60, scale=0.6)
        put(show, "Gloss: " + "  ".join(predictor.display(w) for w in gloss_words()), h - 80, (0, 255, 0), 0.8)
        text = "translating..." if state["busy"] else state["sentence"]
        put(show, text, h - 35, (255, 255, 0), 0.9)
        if session is not None and session.current is not None:
            draw_prompt(show, session.current, predictor.display, waiting=len(session.pending) - 1)
        return show

    def keys(key):
        """Returns False to quit."""
        if key == ord("q"):
            return False
        choice = key_to_choice(key) if session is not None and session.current is not None else None
        if choice is not None:
            answer(choice)
        elif key == 13 and gloss_words():    # ENTER
            finish(session.take_sentence() if session is not None else rec.end_sentence().words)
        elif key == 8 and gloss_words():     # BACKSPACE
            gloss_words().pop()
        elif key == ord("c"):
            rec.reset()
            if session is not None:
                session.clear()
            state["sentence"] = ""
        return True

    bad_frames, last = 0, None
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
            if session is not None and session.confirmed and not session.pending and rec.sentence_pause():
                finish(session.take_sentence())   # confirmed words + ~1.5 s quiet = sentence

            last = (frame, dbg, hint, bad_frames)
            if not keys(out.show(draw(*last))):
                break

        if src.is_file and last is not None and not args.loop:
            handle(rec.flush())      # end of the video finishes the last sign and the sentence
            while session is not None and session.pending and out.window:  # wait for the answers
                if not keys(out.show(draw(*last))):
                    break
            if session is not None and session.confirmed:
                finish(session.take_sentence())
            out.hold(draw(*last), 2.0)

    for t in jobs:
        t.join(timeout=10)
    src.release()
    finish_output(args, out)
    if history:
        print("\nConversation:\n" + "\n".join(history))


if __name__ == "__main__":
    main()
