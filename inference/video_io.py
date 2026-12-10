"""Frame sources and outputs shared by the live apps.

``FrameSource`` gives webcam frames or video-file frames through the same interface, so a
video is processed exactly like the camera stream. ``FrameOutput`` shows the annotated
frames in a window (paced to the video's frame rate) and/or writes them to an mp4;
``make_gif`` turns that mp4 into a small GIF with ffmpeg.

    python -m inference.sentence_detection --video demo/mother_deaf.mp4 --save out.mp4 --gif docs/demo.gif
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

from core.recognizer import FpsMeter


def add_source_args(ap) -> None:
    """--camera / --video / --loop / --save / --gif / --no-window for an argparse parser."""
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--video", type=Path, metavar="PATH",
                    help="process a video file instead of the webcam (at the video's fps)")
    ap.add_argument("--loop", action="store_true", help="with --video: play the video again and again")
    ap.add_argument("--mirror", action=argparse.BooleanOptionalAction, default=None,
                    help="mirror the displayed image (default: on for the webcam, off for a video)")
    ap.add_argument("--skeleton", action="store_true",
                    help="draw only the landmarks on a dark background (no video pixels, no face)")
    ap.add_argument("--save", type=Path, metavar="MP4", help="also write the annotated frames to an mp4")
    ap.add_argument("--gif", type=Path, metavar="GIF",
                    help="also make a GIF of the annotated output (needs ffmpeg), e.g. docs/demo.gif")
    ap.add_argument("--gif-width", type=int, default=480)
    ap.add_argument("--gif-fps", type=int, default=10)
    ap.add_argument("--no-window", action="store_true",
                    help="don't open a window; a video is then processed as fast as possible")


def check_source_args(ap, args) -> None:
    if args.loop and not args.video:
        ap.error("--loop needs --video")
    if args.loop and (args.save or args.gif or args.no_window):
        ap.error("--loop plays forever; it cannot be combined with --save, --gif or --no-window")
    if args.no_window and not args.video:
        ap.error("--no-window needs --video")
    if args.video and not args.video.exists():
        ap.error(f"video not found: {args.video}")


def output_for(args, title: str, fps: float | None) -> "FrameOutput":
    """FrameOutput for the parsed args (--gif without --save records to a temporary mp4)."""
    save = args.save
    if args.gif and save is None:
        save = Path(tempfile.mkdtemp()) / "annotated.mp4"
    return FrameOutput(title, window=not args.no_window, save=save, fps=fps, pace=args.video is not None)


def finish_output(args, out: "FrameOutput") -> None:
    out.close()
    if args.save:
        print("saved", args.save)
    if args.gif:
        make_gif(out.save, args.gif, args.gif_width, args.gif_fps)


class FrameSource:
    """Webcam or video file. ``read()`` -> (ok, frame, restarted).

    For a file, ``fps`` is the file's frame rate and ``restarted`` is True on the first frame of
    every new pass when looping (the caller should flush the recogniser and reset tracking).
    For the webcam, ``fps`` is measured from the real frame times on every read.
    """

    def __init__(self, camera: int = 0, video: Path | None = None, loop: bool = False):
        self.video, self.loop = video, loop
        self.cap = cv2.VideoCapture(str(video) if video else camera)
        if not self.cap.isOpened():
            raise SystemExit(f"Cannot open video {video}" if video else "Webcam not found")
        self.is_file = video is not None
        file_fps = self.cap.get(cv2.CAP_PROP_FPS) if self.is_file else 0
        self.file_fps = float(file_fps) if file_fps and 1 <= file_fps <= 120 else (30.0 if self.is_file else None)
        self._meter = FpsMeter()
        self.fps: float | None = self.file_fps

    def read(self):
        ok, frame = self.cap.read()
        restarted = False
        if not ok and self.is_file and self.loop:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.cap.read()
            restarted = ok
        if ok and not self.is_file:
            self.fps = self._meter.tick()  # thresholds follow the real camera frame rate
        return ok, frame, restarted

    def release(self):
        self.cap.release()


class FrameOutput:
    """Window and/or mp4 writer. ``show(frame)`` returns the pressed key (or -1)."""

    def __init__(self, title: str, window: bool = True, save: Path | None = None,
                 fps: float | None = None, pace: bool = False):
        self.title, self.window, self.save = title, window, save
        self.fps = fps or 30.0
        self.pace = pace and window
        self.writer = None
        self._next = None

    def show(self, frame: np.ndarray) -> int:
        if self.save is not None:
            if self.writer is None:
                self.writer = open_writer(self.save, self.fps, frame.shape[1], frame.shape[0])
            self.writer.write(frame)
        if not self.window:
            return -1
        cv2.imshow(self.title, frame)
        wait = 1
        if self.pace:  # play a video file at its own frame rate, not as fast as possible
            now = time.monotonic()
            self._next = now if self._next is None or self._next < now - 0.5 else self._next
            self._next += 1.0 / self.fps
            wait = max(1, int((self._next - time.monotonic()) * 1000))
        return cv2.waitKey(wait) & 0xFF

    def hold(self, frame: np.ndarray, seconds: float) -> None:
        """Repeat a frame (end of a video: let the final sentence stay readable)."""
        for _ in range(int(seconds * self.fps)):
            if self.show(frame) == ord("q"):
                break

    def close(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None
            reencode_h264(self.save)
        if self.window:
            cv2.destroyAllWindows()


def open_writer(path: Path, fps: float, w: int, h: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        raise SystemExit(f"Cannot write {path}")
    return writer


def reencode_h264(path: Path) -> None:
    """OpenCV writes mp4v, which browsers/GitHub don't play; re-encode to H.264 if ffmpeg exists."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return
    tmp = path.with_name(path.stem + ".h264.mp4")
    r = subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(path), "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart", str(tmp)])
    if r.returncode == 0:
        tmp.replace(path)
    else:
        tmp.unlink(missing_ok=True)


def make_gif(mp4: Path, gif: Path, width: int = 480, fps: int = 10, max_mb: float = 5.0) -> Path:
    """mp4 -> GIF with an optimised palette; shrinks width/fps until the GIF is under ``max_mb``."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise SystemExit("--gif needs ffmpeg (brew install ffmpeg / apt install ffmpeg)")
    gif.parent.mkdir(parents=True, exist_ok=True)
    while True:
        vf = (f"fps={fps},scale={width}:-1:flags=lanczos,split[a][b];"
              "[a]palettegen=max_colors=128:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4")
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(mp4), "-vf", vf, str(gif)], check=True)
        mb = gif.stat().st_size / 1e6
        if mb <= max_mb or width <= 240:
            print(f"GIF: {gif} ({mb:.1f} MB, {width} px, {fps} fps)")
            return gif
        width, fps = int(width * 0.85), max(6, fps - 1)
