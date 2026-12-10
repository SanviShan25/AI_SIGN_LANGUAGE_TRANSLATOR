"""Choose a model's decision rule (confidence threshold + margin) on the VALIDATION split only,
and store it in the checkpoint, so the apps, the API and training.evaluate use it by default
(--threshold / --margin on the command line still override it).

    python -m training.tune_thresholds --model models/patient.pt --reports reports/patient

Every validation clip is run once through the live recogniser (blank frames before and after,
same as training.evaluate's live simulation); the top-3 of each segment is recorded. Each
(threshold, margin) pair on the grid is then scored from those records:

  live correct   share of sign clips whose output is exactly the right word, once
                 (training.evaluate's "live_sim.correct")
  wrong word     share of sign clips whose output contains any word other than the right one
                 (a repeat of the right word is not a wrong word; evaluate's "live_sim.wrong_word")
  background FP  share of background ("_none") clips that produce any word

Chosen: the highest live correct with wrong word <= --max-wrong and background FP <= --max-fp;
ties go to fewer background FPs, then fewer wrong words, then the stricter rule (higher
threshold, then higher margin). The chosen pair is re-checked with the real live simulation.
Writes <reports>/thresholds.json (choice + the whole grid). The test split is never read.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from core.config import BACKGROUND_LABEL, CFG, RAW_DIM, InferenceConfig, data_path
from core.model import Predictor
from core.recognizer import StreamingRecognizer, decide
from training.evaluate import has_wrong_word, live_outcome, live_words


def segment_predictions(raw: np.ndarray, predictor, cfg: InferenceConfig, pad: int = 10) -> list[list]:
    """Top-3 of every segment the live recogniser predicts for this clip, in order. Which
    segments get predicted does not depend on the threshold or margin, only acceptance does."""
    seen: list[list] = []

    def keep(_seg, ev):
        if ev.kind in ("word", "rejected"):
            seen.append(ev.top_k)

    rec = StreamingRecognizer(predictor.predict, cfg, on_segment=keep)
    blank = np.zeros(RAW_DIM, np.float32)
    for v in [*([blank] * pad), *raw, *([blank] * pad)]:
        rec.push(v)
    rec.flush()
    return seen


def words_for(preds: list[list], cfg: InferenceConfig) -> list[str]:
    """Word events the recogniser emits for these segment predictions under cfg's rule
    (like training.evaluate.live_words: every accepted segment, repeats included)."""
    return [top[0][0] for top in preds if decide(top, cfg)[0]]


def score(sign_preds, bg_preds, cfg: InferenceConfig) -> dict:
    words = [(words_for(p, cfg), label) for p, label in sign_preds]
    outcomes = [live_outcome(w, label) for w, label in words]
    n = max(len(outcomes), 1)
    return {"live_correct": outcomes.count("correct") / n,
            "wrong_word": sum(has_wrong_word(w, label) for w, label in words) / n,
            "missed": outcomes.count("missed") / n,
            "background_fp": float(np.mean([bool(words_for(p, cfg)) for p in bg_preds])) if bg_preds else 0.0}


def choose(grid: list[dict], max_wrong: float, max_fp: float) -> dict | None:
    ok = [g for g in grid if g["wrong_word"] <= max_wrong + 1e-9 and g["background_fp"] <= max_fp + 1e-9]
    if not ok:
        return None
    return max(ok, key=lambda g: (round(g["live_correct"], 9), -g["background_fp"], -g["wrong_word"],
                                  g["threshold"], g["margin"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--reports", type=Path, required=True, help="folder with the model's split.json")
    ap.add_argument("--max-wrong", type=float, default=0.02, help="max wrong-word rate on sign clips")
    ap.add_argument("--max-fp", type=float, default=0.10, help="max false-positive rate on background clips")
    ap.add_argument("--thresholds", type=float, nargs="+",
                    default=[round(x, 2) for x in np.arange(0.30, 0.951, 0.05)])
    ap.add_argument("--margins", type=float, nargs="+",
                    default=[round(x, 2) for x in np.arange(0.0, 0.801, 0.05)])
    ap.add_argument("--dry-run", action="store_true", help="do not write the checkpoint")
    args = ap.parse_args()

    split = json.loads((args.reports / "split.json").read_text())
    pred = Predictor(args.model)
    base = InferenceConfig()  # segmentation settings; threshold/margin are set per grid point
    sign_preds, bg_preds = [], []
    for f, label in split["val"]:
        raw = np.load(data_path(f))
        p = segment_predictions(raw, pred, base)
        (bg_preds.append(p) if label == BACKGROUND_LABEL else sign_preds.append((p, label)))
    print(f"validation: {len(sign_preds)} sign clips, {len(bg_preds)} background clips")

    grid = []
    for t in args.thresholds:
        for m in args.margins:
            cfg = InferenceConfig(confidence_threshold=t, margin=m)
            grid.append({"threshold": t, "margin": m, **score(sign_preds, bg_preds, cfg)})
    default = score(sign_preds, bg_preds, InferenceConfig())
    best = choose(grid, args.max_wrong, args.max_fp)
    if best is None:
        raise SystemExit("no threshold/margin meets the constraints on the validation split")

    # re-check the choice with the real live simulation (must match the replay above)
    cfg = InferenceConfig(confidence_threshold=best["threshold"], margin=best["margin"])
    check = [live_outcome(live_words(np.load(data_path(f)), pred, cfg), lbl)
             for f, lbl in split["val"] if lbl != BACKGROUND_LABEL]
    assert abs(check.count("correct") / len(check) - best["live_correct"]) < 1e-9, "replay != live simulation"

    chosen = {"confidence_threshold": best["threshold"], "margin": best["margin"],
              "chosen_on": "validation split", "val_sign_clips": len(sign_preds),
              "val_background_clips": len(bg_preds),
              "constraints": {"max_wrong_word": args.max_wrong, "max_background_fp": args.max_fp},
              "val": {k: best[k] for k in ("live_correct", "wrong_word", "missed", "background_fp")},
              "val_at_default": {"threshold": CFG.inference.confidence_threshold,
                                 "margin": CFG.inference.margin, **default}}
    args.reports.mkdir(parents=True, exist_ok=True)
    (args.reports / "thresholds.json").write_text(json.dumps({**chosen, "grid": grid}, indent=1))

    print(f"{'':<22}{'threshold':>10}{'margin':>8}{'live ok':>9}{'wrong':>8}{'missed':>8}{'bg FP':>8}")
    for name, r in [("default", {"threshold": CFG.inference.confidence_threshold,
                                 "margin": CFG.inference.margin, **default}), ("chosen (val)", best)]:
        print(f"{name:<22}{r['threshold']:>10.2f}{r['margin']:>8.2f}{r['live_correct']:>9.1%}"
              f"{r['wrong_word']:>8.1%}{r['missed']:>8.1%}{r['background_fp']:>8.1%}")
    if args.dry_run:
        return
    ckpt = torch.load(args.model, map_location="cpu", weights_only=False)
    ckpt["inference"] = chosen
    torch.save(ckpt, args.model)
    print(f"stored in {args.model} (used by default; --threshold/--margin override); "
          f"grid in {args.reports / 'thresholds.json'}")


if __name__ == "__main__":
    main()
