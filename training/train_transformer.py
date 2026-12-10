"""Train the sign classifier on datasets/landmarks/<class>/*.npy

    python -m training.train_transformer
    python -m training.train_transformer --epochs 80 --min-samples 8
    # combined model from several folders (same class name in two folders = one class):
    python -m training.train_transformer --data datasets/landmarks datasets/own_landmarks \
        --out models/combined.pt --reports reports/combined
    # merge near-identical signs into one class, with the label the apps show for it:
    python -m training.train_transformer ... --merge pain=pain+hurt --display "pain=PAIN / HURT"

Writes
  models/sign_transformer.pt   best checkpoint (weights + classes + config)   [--out]
  reports/split.json           exact train/val/test file lists (test is never trained on)  [--reports]
  reports/history.json         loss/accuracy per epoch
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

from core.config import CFG, CHECKPOINT_PATH, LANDMARK_DIR, REPORTS_DIR, portable_path
from core.model import SignTransformer, best_device, save_checkpoint
from core.preprocessing import augment_raw, raw_to_features, trim


# ------------------------------------------------------------------ data
def scan_dataset(roots: Path | list[Path], min_samples: int):
    """Collect <root>/<class>/*.npy from one or more roots. Class folders with the
    same name in different roots are merged into one class."""
    roots = [roots] if isinstance(roots, Path) else list(roots)
    by_class: dict[str, list[Path]] = {}
    for root in roots:
        if not root.is_dir():
            raise SystemExit(f"Data folder not found: {root}")
        for cdir in sorted(p for p in root.iterdir() if p.is_dir()):
            by_class.setdefault(cdir.name, []).extend(sorted(cdir.glob("*.npy")))
    files, labels = [], []
    for name in sorted(by_class):
        usable = [f for f in by_class[name] if len(trim(np.load(f))) >= CFG.features.min_frames]
        if len(usable) < min_samples:
            print(f"  skip '{name}': only {len(usable)} usable clips (< {min_samples})")
            continue
        files += [str(f) for f in usable]
        labels += [name] * len(usable)
    classes = sorted(set(labels))
    return files, labels, classes


def parse_pairs(items: list[str] | None, what: str) -> dict[str, str]:
    """["a=b", ...] -> {"a": "b"}"""
    out = {}
    for it in items or []:
        k, sep, v = it.partition("=")
        if not sep or not k.strip() or not v.strip():
            raise SystemExit(f"{what}: expected NAME=VALUE, got {it!r}")
        out[k.strip()] = v.strip()
    return out


def merge_classes(labels: list[str], merges: dict[str, str]) -> tuple[list[str], dict[str, list[str]]]:
    """Relabel clips: merges {"pain": "pain+hurt"} turns every "hurt" (and "pain") clip into
    "pain". Returns the new labels and {new class: [old classes]} for the checkpoint.
    The files stay where they are, so fixed splits (splits.json) are unaffected."""
    old_to_new, groups = {}, {}
    for new, olds in merges.items():
        parts = [o.strip() for o in olds.split("+") if o.strip()]
        if len(parts) < 2:
            raise SystemExit(f"--merge {new}={olds}: name at least two classes joined with +")
        for o in parts:
            if o in old_to_new:
                raise SystemExit(f"--merge: class {o!r} is merged twice")
            if o not in labels:
                raise SystemExit(f"--merge: class {o!r} not found in the data")
            old_to_new[o] = new
        groups[new] = sorted(parts)
    return [old_to_new.get(y, y) for y in labels], groups


def load_fixed_splits(files) -> dict[str, str]:
    """file -> 'train'|'val'|'test' for files whose data root has a splits.json
    (written by scripts/prepare_asl_citizen.py, keys "<class>/<stem>")."""
    cache: dict[Path, dict] = {}
    fixed = {}
    for f in files:
        p = Path(f)
        root = p.parent.parent
        if root not in cache:
            sp = root / "splits.json"
            cache[root] = json.loads(sp.read_text()) if sp.exists() else {}
        split = cache[root].get(f"{p.parent.name}/{p.stem}")
        if split is not None:
            if split not in ("train", "val", "test"):
                raise ValueError(f"{root / 'splits.json'}: bad split {split!r} for {p}")
            fixed[f] = split
    return fixed


def make_split(files, labels, seed, fixed: dict[str, str] | None = None):
    """Stratified random train/val/test split, except files listed in ``fixed`` keep
    their given split (e.g. ASL Citizen's signer-independent splits). The random part
    only sees the non-fixed files, so adding a fixed-split dataset leaves the split of
    the other data exactly as it was."""
    tc = CFG.train
    fixed = fixed or {}
    out = {"train": [], "val": [], "test": []}
    free = [(f, y) for f, y in zip(files, labels) if f not in fixed]
    if free:
        ff, fy = [f for f, _ in free], [y for _, y in free]
        f_tr, f_te, y_tr, y_te = train_test_split(ff, fy, test_size=tc.test_size,
                                                  stratify=fy, random_state=seed)
        f_tr, f_va, y_tr, y_va = train_test_split(f_tr, y_tr, test_size=tc.val_size / (1 - tc.test_size),
                                                  stratify=y_tr, random_state=seed)
        out = {"train": list(zip(f_tr, y_tr)), "val": list(zip(f_va, y_va)), "test": list(zip(f_te, y_te))}
    for f, y in zip(files, labels):
        if f in fixed:
            out[fixed[f]].append((f, y))
    return out


class LandmarkDataset(Dataset):
    def __init__(self, items, class_to_idx, augment: bool, seed: int = 0):
        self.raw = [np.load(f).astype(np.float32) for f, _ in items]
        self.y = [class_to_idx[c] for _, c in items]
        self.augment = augment
        self.rng = np.random.default_rng(seed)
        self.seq_len = CFG.features.seq_len
        self.drop_off = CFG.features.drop_offscreen_arms
        self.framing = CFG.train.framing_aug
        # cache the deterministic features for val/test
        self.cache = None if augment else [raw_to_features(r, self.seq_len, self.drop_off) for r in self.raw]

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        if self.cache is not None:
            x = self.cache[i]
        else:
            x = raw_to_features(augment_raw(self.raw[i], self.rng, self.framing), self.seq_len, self.drop_off)
            if x is None:  # augmentation removed every hand frame - fall back to original
                x = raw_to_features(self.raw[i], self.seq_len, self.drop_off)
        return torch.from_numpy(x), self.y[i]


# --------------------------------------------------------------- training
def run_epoch(model, loader, device, criterion, optimizer=None, scheduler=None):
    train = optimizer is not None
    model.train(train)
    total, correct, loss_sum = 0, 0, 0.0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            total += len(y)
    return loss_sum / total, correct / total


def init_from(model: nn.Module, path: Path, classes: list[str]) -> None:
    """Copy weights from another checkpoint: every tensor with the same name and shape, and for
    the output layer the rows of classes that exist in both (new classes keep their fresh init)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if ckpt["config"]["model"] != asdict(CFG.model):
        raise SystemExit(f"--init {path}: different model size {ckpt['config']['model']}")
    if ckpt["config"]["features"].get("drop_offscreen_arms") != CFG.features.drop_offscreen_arms:
        print(f"warning: --init {path} was trained with drop_offscreen_arms="
              f"{ckpt['config']['features'].get('drop_offscreen_arms')}")
    src, dst = ckpt["state_dict"], model.state_dict()
    head = [k for k in dst if k.startswith("head.")]
    copied = 0
    for k, v in src.items():
        if k in dst and k not in head and dst[k].shape == v.shape:
            dst[k] = v.clone()
            copied += 1
    shared = [c for c in classes if c in ckpt["classes"]]
    for k in head:  # Linear weight (C, d) / bias (C,): copy the rows of shared classes
        for c in shared:
            dst[k][classes.index(c)] = src[k][ckpt["classes"].index(c)]
    model.load_state_dict(dst)
    print(f"init from {path}: {copied} tensors, output rows for {len(shared)} shared classes {shared}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, nargs="+", default=[LANDMARK_DIR],
                    help="one or more folders of <class>/*.npy")
    ap.add_argument("--out", type=Path, default=CHECKPOINT_PATH)
    ap.add_argument("--reports", type=Path, default=REPORTS_DIR,
                    help="where split.json / history.json go (use a separate folder per model)")
    ap.add_argument("--epochs", type=int, default=CFG.train.epochs)
    ap.add_argument("--batch-size", type=int, default=CFG.train.batch_size)
    ap.add_argument("--lr", type=float, default=CFG.train.lr)
    ap.add_argument("--min-samples", type=int, default=6, help="drop classes with fewer clips")
    ap.add_argument("--robust-framing", action="store_true",
                    help="for webcam use: train with tight-framing augmentation and ignore "
                         "off-screen arm points (saved in the checkpoint)")
    ap.add_argument("--init", type=Path, metavar="CKPT",
                    help="start from this checkpoint's weights (transfer learning, e.g. models/combined.pt): "
                         "encoder + the classifier rows of classes both models share; same model size needed")
    ap.add_argument("--merge", nargs="+", metavar="NEW=A+B",
                    help="train classes A and B as one class NEW, e.g. pain=pain+hurt")
    ap.add_argument("--display", nargs="+", metavar="CLASS=LABEL",
                    help='label the apps show for a class, e.g. "pain=PAIN / HURT" (default: CLASS upper-cased)')
    args = ap.parse_args()

    tc = CFG.train
    tc.epochs, tc.batch_size, tc.lr = args.epochs, args.batch_size, args.lr
    if args.robust_framing:
        tc.framing_aug = True
        CFG.features.drop_offscreen_arms = True
    torch.manual_seed(tc.seed)
    np.random.seed(tc.seed)

    print("Scanning", ", ".join(map(str, args.data)), "...")
    files, labels, classes = scan_dataset(args.data, args.min_samples)
    merged = {}
    if args.merge:
        labels, merged = merge_classes(labels, parse_pairs(args.merge, "--merge"))
        classes = sorted(set(labels))
        print("merged:", ", ".join(f"{k} = {' + '.join(v)}" for k, v in merged.items()))
    display = parse_pairs(args.display, "--display")
    if set(display) - set(classes):
        raise SystemExit(f"--display: unknown classes {sorted(set(display) - set(classes))}")
    if len(classes) < 2:
        raise SystemExit("Need at least 2 classes with enough clips. Extract/record more data first.")
    print(f"{len(files)} clips, {len(classes)} classes")

    fixed = load_fixed_splits(files)
    if fixed:
        print(f"{len(fixed)} clips use a fixed split from splits.json "
              f"({', '.join(f'{k} {v}' for k, v in sorted(Counter(fixed.values()).items()))})")
    split = make_split(files, labels, tc.seed, fixed)
    reports = args.reports
    reports.mkdir(parents=True, exist_ok=True)
    portable = {k: [(portable_path(f), lbl) for f, lbl in v] for k, v in split.items()}
    (reports / "split.json").write_text(json.dumps({"classes": classes, **portable}, indent=1))
    c2i = {c: i for i, c in enumerate(classes)}

    train_ds = LandmarkDataset(split["train"], c2i, augment=True, seed=tc.seed)
    val_ds = LandmarkDataset(split["val"], c2i, augment=False)
    print(f"train {len(train_ds)} | val {len(val_ds)} | test {len(split['test'])}")

    # balance classes: sample rarer classes more often
    counts = np.bincount(train_ds.y, minlength=len(classes))
    weights = torch.tensor([1.0 / counts[y] for y in train_ds.y], dtype=torch.double)
    sampler = torch.utils.data.WeightedRandomSampler(weights, len(weights), replacement=True)
    train_dl = DataLoader(train_ds, tc.batch_size, sampler=sampler, num_workers=tc.num_workers, drop_last=len(train_ds) > tc.batch_size)
    val_dl = DataLoader(val_ds, tc.batch_size * 2, shuffle=False)

    device = best_device()
    model = SignTransformer(len(classes), CFG.features.seq_len, CFG.model).to(device)
    if args.init:
        init_from(model, args.init, classes)
    print(f"device={device}  params={sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    criterion = nn.CrossEntropyLoss(label_smoothing=tc.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
    steps = tc.epochs * len(train_dl)
    warm = max(1, int(0.05 * steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))

    best, bad, history = -1.0, 0, []
    for ep in range(1, tc.epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, train_dl, device, criterion, optimizer, scheduler)
        va_loss, va_acc = run_epoch(model, val_dl, device, criterion)
        history.append(dict(epoch=ep, train_loss=tr_loss, train_acc=tr_acc, val_loss=va_loss, val_acc=va_acc))
        flag = ""
        if va_acc > best:
            best, bad, flag = va_acc, 0, " *saved*"
            save_checkpoint(args.out, model, classes, CFG, {"val_acc": va_acc, "epoch": ep},
                            display=display, merged=merged)
        else:
            bad += 1
        print(f"ep {ep:3d} | train {tr_loss:.3f}/{tr_acc:.3f} | val {va_loss:.3f}/{va_acc:.3f} | {time.time() - t0:.1f}s{flag}")
        if bad >= tc.patience:
            print(f"early stop (no val improvement for {tc.patience} epochs)")
            break

    (reports / "history.json").write_text(json.dumps(history, indent=1))
    print(f"\nbest val acc {best:.3f}  -> {args.out}")
    nxt = "python -m training.evaluate"
    if args.out != CHECKPOINT_PATH or args.reports != REPORTS_DIR:
        nxt += f" --model {args.out} --reports {args.reports}"
    print("Next:", nxt)


if __name__ == "__main__":
    main()
