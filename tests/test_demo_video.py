"""--video input (FrameSource / FrameOutput) and the demo sentence builder. No camera, no MediaPipe."""

import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from inference.video_io import (FrameOutput, FrameSource, add_source_args,  # noqa: E402
                                check_source_args)
from scripts.make_demo_video import (choose_signers, idle_frames, letterbox,  # noqa: E402
                                     sign_span, split_sentences)


def write_clip(path: Path, n: int, fps: float, size=(64, 48)) -> Path:
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for i in range(n):
        w.write(np.full((size[1], size[0], 3), i * 10 % 255, np.uint8))
    w.release()
    return path


# ------------------------------------------------------------ video input
def test_frame_source_uses_video_fps_and_ends(tmp_path):
    src = FrameSource(video=write_clip(tmp_path / "a.mp4", 12, 15))
    assert src.is_file and src.fps == pytest.approx(15)
    frames = 0
    while src.read()[0]:
        frames += 1
    assert frames == 12
    assert src.fps == pytest.approx(15)  # file fps, never a wall-clock measurement


def test_frame_source_loop_flags_restart(tmp_path):
    src = FrameSource(video=write_clip(tmp_path / "a.mp4", 5, 30), loop=True)
    restarts = [src.read()[2] for _ in range(12)]
    assert restarts.count(True) == 2 and restarts[5] and restarts[10]


def test_frame_output_saves_mp4(tmp_path):
    out = FrameOutput("t", window=False, save=tmp_path / "o.mp4", fps=20)
    for _ in range(10):
        assert out.show(np.zeros((48, 64, 3), np.uint8)) == -1
    out.hold(np.zeros((48, 64, 3), np.uint8), 0.5)
    out.close()
    cap = cv2.VideoCapture(str(tmp_path / "o.mp4"))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 20


def test_source_args_validation(tmp_path):
    ap = argparse.ArgumentParser()
    add_source_args(ap)
    clip = write_clip(tmp_path / "a.mp4", 3, 30)
    check_source_args(ap, ap.parse_args(["--video", str(clip), "--loop"]))
    for bad in (["--loop"], ["--no-window"], ["--video", str(clip), "--loop", "--save", "x.mp4"],
                ["--video", str(tmp_path / "missing.mp4")]):
        with pytest.raises(SystemExit):
            check_source_args(ap, ap.parse_args(bad))


# ----------------------------------------------------------- demo builder
def test_split_sentences():
    assert split_sentences(["Mother", "deaf", "/", "who", "help", "/", "/"]) == [["mother", "deaf"], ["who", "help"]]


def test_choose_signers_prefers_one_signer():
    clips = {"a": {"P1": ["x"], "P2": ["y"]}, "b": {"P2": ["z"], "P3": ["w"]}}
    assert choose_signers(["a", "b"], clips, None, random.Random(0)) == ["P2", "P2"]
    assert choose_signers(["b"], clips, "P3", random.Random(0)) == ["P3"]
    with pytest.raises(SystemExit):
        choose_signers(["a"], clips, "P3", random.Random(0))
    with pytest.raises(SystemExit):
        choose_signers(["nope"], clips, None, random.Random(0))


def test_choose_signers_mixes_fewest_when_needed():
    clips = {"a": {"P1": ["x"]}, "b": {"P1": ["y"]}, "c": {"P2": ["z"]}}
    assert choose_signers(["a", "b", "c"], clips, None, random.Random(0)) == ["P1", "P1", "P2"]


def test_sign_span_skips_stray_detection():
    mask = np.array([0, 0, 1, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0], bool)
    assert sign_span(mask, margin=1) == (5, 12)
    assert sign_span(np.zeros(6, bool), margin=2) == (0, 6)


def test_idle_frames_use_hand_free_lead_in():
    frames = [np.full((2, 2, 3), i, np.uint8) for i in range(6)]
    mask = np.array([0, 0, 0, 1, 1, 0], bool)
    idle = idle_frames(frames, mask, 7)
    assert len(idle) == 7
    assert {int(f[0, 0, 0]) for f in idle} <= {0, 1, 2}  # only frames without hands
    assert idle_frames(frames, np.ones(6, bool), 3)[0] is frames[0]  # fallback: hold first frame


def test_idle_frames_keep_away_from_hand_entry():
    frames = [np.full((2, 2, 3), i, np.uint8) for i in range(30)]
    mask = np.array([0] * 20 + [1] * 10, bool)
    used = {int(f[0, 0, 0]) for f in idle_frames(frames, mask, 60, guard=8)}
    assert used == set(range(12))  # the 8 frames right before the hands appear are skipped


def test_letterbox_keeps_size():
    out = letterbox(np.full((640, 480, 3), 200, np.uint8), (640, 480))
    assert out.shape == (480, 640, 3)
    assert out[:, 0].max() == 0 and out[240, 320, 0] == 200  # pillarboxed portrait clip
