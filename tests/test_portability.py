"""Moving the project folder: dataset symlinks and saved split paths keep working.
Plus the skeleton renderer (no video pixels), macro F1 and --init. No camera, no MediaPipe."""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import config  # noqa: E402
from core.config import RAW_DIM, data_path, portable_path  # noqa: E402
from core.landmarks import SKELETON_BG, draw_skeleton  # noqa: E402
from scripts.links import link_target, make_link, needs_relink  # noqa: E402
from training.evaluate import scores  # noqa: E402


# ------------------------------------------------------------------ symlinks
def test_link_inside_project_is_relative_and_survives_a_move(tmp_path):
    root = tmp_path / "proj"
    target = root / "datasets" / "raw" / "a.mp4"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"x")
    dst = root / "datasets" / "AC" / "cls" / "a.mp4"
    assert make_link(dst, target, root) == "linked"
    assert os.readlink(dst) == os.path.join("..", "..", "raw", "a.mp4")
    moved = tmp_path / "elsewhere"
    root.rename(moved)
    assert (moved / "datasets" / "AC" / "cls" / "a.mp4").read_bytes() == b"x"


def test_link_outside_project_stays_absolute(tmp_path):
    root, cache = tmp_path / "proj", tmp_path / "cache" / "v.mp4"
    cache.parent.mkdir(parents=True)
    cache.write_bytes(b"x")
    assert link_target(root / "d" / "v.mp4", cache, root) == str(cache)


def test_broken_and_absolute_links_are_repaired(tmp_path):
    root = tmp_path / "proj"
    target = root / "raw" / "a.mp4"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"x")
    dst = root / "AC" / "a.mp4"
    dst.parent.mkdir()
    dst.symlink_to(tmp_path / "old_location" / "raw" / "a.mp4")  # project moved: broken
    assert needs_relink(dst, root)
    assert make_link(dst, target, root) == "relinked"
    assert dst.read_bytes() == b"x" and not os.path.isabs(os.readlink(dst))
    dst.unlink()
    dst.symlink_to(target)  # working, but absolute inside the project
    assert needs_relink(dst, root)
    make_link(dst, target, root)
    assert not needs_relink(dst, root)
    assert make_link(dst, target, root) == "already there"


def test_real_files_are_left_alone(tmp_path):
    dst = tmp_path / "trimmed.mp4"
    dst.write_bytes(b"copy")
    assert make_link(dst, tmp_path / "other.mp4", tmp_path) == "already there"
    assert dst.read_bytes() == b"copy"


# -------------------------------------------------------------- split paths
def test_data_path_reroots_old_absolute_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ROOT", tmp_path)
    f = tmp_path / "datasets" / "landmarks" / "go" / "1.npy"
    f.parent.mkdir(parents=True)
    f.write_bytes(b"")
    old = "/Users/someone/Desktop/old project/datasets/landmarks/go/1.npy"
    assert data_path(old) == f
    assert data_path("datasets/landmarks/go/1.npy").resolve() == f.resolve()
    assert data_path("/nowhere/x.npy") == Path("/nowhere/x.npy")


def test_portable_path_is_relative_inside_root():
    assert portable_path(config.ROOT / "datasets" / "x.npy") == os.path.join("datasets", "x.npy")
    assert portable_path("/tmp/x.npy") == "/tmp/x.npy"


# ------------------------------------------------------------------ skeleton
def test_skeleton_contains_no_video_pixels():
    vec = np.zeros(RAW_DIM, np.float32)
    pose = np.array([[0.5, 0.3, 0], [0.6, 0.5, 0], [0.4, 0.5, 0], [0.65, 0.7, 0],
                     [0.35, 0.7, 0], [0.6, 0.6, 0], [0.4, 0.6, 0]], np.float32)
    debug = {"hands": [np.random.default_rng(0).uniform(0.3, 0.6, (21, 3))], "pose": pose}
    a = draw_skeleton((240, 320, 3), debug)
    assert a.shape == (240, 320, 3)
    assert tuple(a[0, 0]) == SKELETON_BG          # plain background
    assert (a != np.array(SKELETON_BG, np.uint8)).any()  # but something is drawn
    # only the shape of the frame is used: two different "videos" give identical images
    b = draw_skeleton(np.full((240, 320, 3), 255, np.uint8).shape, debug)
    assert np.array_equal(a, b)
    assert vec.shape == (RAW_DIM,)


# ----------------------------------------------------------------- metrics
def test_macro_f1_ignores_labels_without_test_clips():
    # class 2 ("_none") never appears in y_true: predicting it costs recall of class 1,
    # but must not add an extra F1 = 0 class to the average
    m = scores([0, 0, 1, 1], [0, 0, 1, 2], [True] * 4)
    assert m["macro_f1"] == pytest.approx((1.0 + 2 / 3) / 2)


# -------------------------------------------------------------------- --init
def test_init_from_copies_encoder_and_shared_rows(tmp_path):
    torch = pytest.importorskip("torch")
    from core.config import CFG
    from core.model import SignTransformer, save_checkpoint
    from training.train_transformer import init_from

    src = SignTransformer(3, CFG.features.seq_len, CFG.model)
    save_checkpoint(tmp_path / "src.pt", src, ["_none", "help", "yes"], CFG, {})
    dst = SignTransformer(4, CFG.features.seq_len, CFG.model)
    fresh_row = dst.head[1].weight[0].detach().clone()
    init_from(dst, tmp_path / "src.pt", ["doctor", "help", "pain", "yes"])
    w_src, w_dst = src.head[1].weight, dst.head[1].weight
    assert torch.equal(w_dst[1], w_src[1]) and torch.equal(w_dst[3], w_src[2])  # help, yes
    assert torch.equal(w_dst[0], fresh_row)                                     # doctor: new
    assert torch.equal(dst.norm.weight, src.norm.weight)
