"""Central configuration. Every script reads paths and hyper-parameters from here,
so training and inference can never silently disagree."""

import os
from dataclasses import dataclass, field, asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATASETS_DIR = ROOT / "datasets"
RAW_VIDEO_DIR = DATASETS_DIR / "raw_videos"          # your own webcam recordings
WLASL_DIR = DATASETS_DIR / "WLASL" / "dataset" / "SL"  # WLASL videos: <class>/<id>.mp4
LANDMARK_DIR = DATASETS_DIR / "landmarks"            # extracted (T, RAW_DIM) .npy files (WLASL)
OWN_LANDMARK_DIR = DATASETS_DIR / "own_landmarks"    # your own webcam recordings (record_signs)

MODELS_DIR = ROOT / "models"
MEDIAPIPE_DIR = MODELS_DIR / "mediapipe"
CHECKPOINT_PATH = MODELS_DIR / "sign_transformer.pt"
MODEL_PATH_ENV = "SIGN_MODEL_PATH"


def model_path() -> Path:
    """Checkpoint used by the dashboard and the API: $SIGN_MODEL_PATH if set
    (relative paths are taken from the project root), else CHECKPOINT_PATH."""
    value = os.getenv(MODEL_PATH_ENV, "").strip()
    if not value:
        return CHECKPOINT_PATH
    p = Path(value).expanduser()
    return p if p.is_absolute() else ROOT / p

REPORTS_DIR = ROOT / "reports"

# models offered in the dashboard's model dropdown: name -> (checkpoint, reports folder, description)
MODEL_CHOICES = {
    "patient": (MODELS_DIR / "patient.pt", REPORTS_DIR / "patient",
                "Healthcare: 16 signs (PAIN / HURT merged), unseen-signer tested"),
    "combined": (MODELS_DIR / "combined.pt", REPORTS_DIR / "combined",
                 "General: 50 signs, WLASL + ASL Citizen"),
    "benchmark": (CHECKPOINT_PATH, REPORTS_DIR, "WLASL-only benchmark, 50 signs"),
}
DEFAULT_MODEL_CHOICE = "patient"


def data_path(p) -> Path:
    """A data file named in a saved split file (reports/**/split.json), found even if the split
    was written with an absolute path and the project folder has moved since: relative paths
    are tried from the cwd and the project root, absolute ones are re-rooted at their
    ``datasets/`` part. Returns the path unchanged if nothing exists."""
    p = Path(p)
    if p.exists():
        return p
    if not p.is_absolute() and (ROOT / p).exists():
        return ROOT / p
    parts = p.parts
    if "datasets" in parts:
        i = len(parts) - 1 - parts[::-1].index("datasets")
        q = ROOT.joinpath(*parts[i:])
        if q.exists():
            return q
    return p


def portable_path(p) -> str:
    """Path to store in a split file: relative to the project root when inside it."""
    a = Path(os.path.abspath(p))
    return str(a.relative_to(ROOT)) if a.is_relative_to(ROOT) else str(a)

# ---------------------------------------------------------------------------
# Raw landmark layout stored on disk (per frame)
#   left hand  : 21 x 3
#   right hand : 21 x 3
#   upper pose : len(POSE_IDS) x 3
# ---------------------------------------------------------------------------
HAND_POINTS = 21
# MediaPipe pose ids: nose, L/R shoulder, L/R elbow, L/R wrist
POSE_IDS = [0, 11, 12, 13, 14, 15, 16]
# pairs swapped when we mirror an example (indices inside POSE_IDS)
POSE_MIRROR_PAIRS = [(1, 2), (3, 4), (5, 6)]

# "nothing / not a sign" class: trained like any class, never output as a word
BACKGROUND_LABEL = "_none"

LEFT_SLICE = slice(0, HAND_POINTS * 3)
RIGHT_SLICE = slice(HAND_POINTS * 3, HAND_POINTS * 6)
POSE_SLICE = slice(HAND_POINTS * 6, HAND_POINTS * 6 + len(POSE_IDS) * 3)
RAW_DIM = HAND_POINTS * 6 + len(POSE_IDS) * 3  # 147


@dataclass
class FeatureConfig:
    seq_len: int = 48            # every clip is resampled to this many frames
    min_frames: int = 8          # clips shorter than this (after trimming) are dropped
    # ignore pose elbows/wrists that lie outside the image (MediaPipe only guesses them).
    # Off by default so older checkpoints keep their exact behaviour; stored in each checkpoint.
    drop_offscreen_arms: bool = False


@dataclass
class ModelConfig:
    d_model: int = 192
    n_heads: int = 4
    n_layers: int = 4
    ff_mult: int = 2
    dropout: float = 0.2


@dataclass
class TrainConfig:
    epochs: int = 150
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 0.05
    label_smoothing: float = 0.1
    patience: int = 25           # early stopping on val accuracy
    val_size: float = 0.15
    test_size: float = 0.15
    seed: int = 42
    num_workers: int = 0
    # simulate tight webcam framing during training: idle hand missing, hands below a
    # random line under the shoulders invisible, arm points missing (see preprocessing)
    framing_aug: bool = False


@dataclass
class InferenceConfig:
    # rejection: a word is accepted only if top-1 prob >= confidence_threshold AND
    # (top-1 - top-2) >= margin AND top-1 is not the background class
    confidence_threshold: float = 0.8
    margin: float = 0.3
    # segmentation: frame counts and per-frame motion are defined at 30 fps (REFERENCE_FPS);
    # the recogniser rescales them to the measured camera frame rate
    idle_frames_to_end_sign: int = 6     # hands gone this many frames -> sign finished
    idle_frames_to_end_sentence: int = 45  # ~1.5 s with no hands / hands resting -> sentence finished
    still_frames_to_end_sign: int = 12   # ~0.4 s of (almost) no hand motion -> sign finished
    still_motion: float = 0.025          # shoulder widths / frame (smoothed) below which hands are "still"
    motion_smoothing: float = 0.5        # EMA weight of the newest frame's motion
    min_hand_travel: float = 0.15        # discard segments whose hands moved less (shoulder widths)
    max_sign_frames: int = 90            # longer segments are discarded, not predicted
    min_sign_frames: int = 8
    pre_roll_frames: int = 4             # frames kept from just before motion starts


@dataclass
class Config:
    features: FeatureConfig = field(default_factory=FeatureConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)

    def to_dict(self):
        return asdict(self)


CFG = Config()
