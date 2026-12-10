"""Estimate confirm mode (core/confirm.py) on held-out clips, by simulation.

    python -m training.simulate_confirm --model models/patient.pt --reports reports/patient

Assumption: the patient picks the right sign whenever it is among the 3 options shown, and
"none of these" otherwise (so no wrong word can get in; real patients will sometimes mis-tap).
Every clip is run once through the live recogniser (as in training.evaluate's live simulation);
each predicted segment becomes a prompt or not (core.confirm.prompt_kind).

1. the lower bound for "Did you mean ...?" is chosen on the VALIDATION split: the most clips
   ending correct, with at most --max-bg-prompts of background clips causing a prompt (the same
   10 % budget as background false positives); ties go to the higher bound (fewer prompts);
2. that bound is then evaluated ONCE on the test split.
Writes <reports>/confirm.json. Nothing is trained and the checkpoint is not changed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from core.config import BACKGROUND_LABEL, CFG, RAW_DIM, InferenceConfig, data_path
from core.confirm import simulate_clip, summarise
from core.model import load_predictor
from core.recognizer import StreamingRecognizer


def segments(raw: np.ndarray, predictor, cfg: InferenceConfig, pad: int = 10) -> list[list]:
    """Full ranked prediction of every segment the live recogniser predicts for this clip."""
    seen: list[list] = []
    rec = StreamingRecognizer(lambda r: predictor.predict(r, top_k=len(predictor.classes)), cfg,
                              on_segment=lambda _s, ev: seen.append(ev.top_k) if ev.kind in ("word", "rejected") else None)
    blank = np.zeros(RAW_DIM, np.float32)
    for v in [*([blank] * pad), *raw, *([blank] * pad)]:
        rec.push(v)
    rec.flush()
    return seen


def evaluate(items, predictor, cfg, lower: float) -> dict:
    sign = [simulate_clip(s, lbl, cfg, lower) for s, lbl in items if lbl != BACKGROUND_LABEL]
    bg = [simulate_clip(s, None, cfg, lower) for s, lbl in items if lbl == BACKGROUND_LABEL]
    return summarise(sign, bg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--reports", type=Path, required=True)
    ap.add_argument("--max-bg-prompts", type=float, default=0.10)
    ap.add_argument("--bounds", type=float, nargs="+", default=[round(x, 2) for x in np.arange(0.10, 0.701, 0.05)])
    args = ap.parse_args()
    pred = load_predictor(args.model)
    cfg = CFG.inference
    pred.apply_thresholds(cfg)
    split = json.loads((args.reports / "split.json").read_text())

    def prepared(name):
        return [(segments(np.load(data_path(f)), pred, cfg), lbl) for f, lbl in split[name]]

    val = prepared("val")
    grid = [{"lower_bound": b, **evaluate(val, pred, cfg, b)} for b in args.bounds]
    ok = [g for g in grid if g["background_prompted"] <= args.max_bg_prompts + 1e-9]
    best = max(ok, key=lambda g: (round(g["correct_with_confirmation"], 9), g["lower_bound"]))
    lower = best["lower_bound"]
    print(f"validation: lower bound {lower} -> {best['correct_with_confirmation']:.1%} correct, "
          f"{best['taps_per_sign']:.2f} taps/sign, {best['background_prompted']:.1%} background clips prompted")

    test = evaluate(prepared("test"), pred, cfg, lower)       # once, with the bound chosen above
    no_lower = evaluate(prepared("test"), pred, cfg, 1.01)    # same, confirm-only (no "did you mean")
    out = {"model": str(args.model), "threshold": cfg.confidence_threshold, "margin": cfg.margin,
           "assumption": "patient picks the right sign if it is among the 3 options, else 'none of these'",
           "lower_bound": lower, "chosen_on": "validation split",
           "constraint": {"max_background_prompted": args.max_bg_prompts},
           "test": test, "test_without_did_you_mean": no_lower, "val_grid": grid}
    args.reports.mkdir(parents=True, exist_ok=True)
    (args.reports / "confirm.json").write_text(json.dumps(out, indent=1))
    for name, r in (("test, confirm + did-you-mean", test), ("test, confirm only", no_lower)):
        print(f"{name}: {r['correct_with_confirmation']:.1%} correct, {r['taps_per_sign']:.2f} taps/sign "
              f"({r['extra_taps_per_sign']:.2f} extra), no prompt {r['no_prompt']:.1%}, "
              f"background prompted {r['background_prompted']:.1%}, picked {r['picked_option']}")
    print(f"saved {args.reports / 'confirm.json'}")


if __name__ == "__main__":
    main()
