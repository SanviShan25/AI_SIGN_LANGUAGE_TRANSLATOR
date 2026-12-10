"""Evaluate the trained model on the held-out TEST split.

    python -m training.evaluate
    python -m training.evaluate --model models/combined.pt --reports reports/combined
    # WLASL-only model on the combined test set (WLASL + ASL Citizen test signers):
    python -m training.evaluate --split reports/combined/split.json --reports reports/wlasl_model_on_combined_test

Writes to reports/: metrics.json, classification_report.txt,
confusion_matrix.png, training_curves.png, worst_confusions.txt
metrics.json has, for SIGN clips: top-1/top-5/macro F1 (plain argmax, comparable with older
runs), "decision" (accepted correct / accepted wrong / rejected at --threshold and --margin)
and "live_sim" (each clip fed through the real streaming recogniser: correct / wrong /
missed; "wrong_word" = any word other than the true one), overall and "by_source" (WLASL,
ASL Citizen, ...). For held-out BACKGROUND clips ("_none"): false-positive rate = share of clips that would produce a word, per clip kind,
for the classifier alone and through the live pipeline. Background clips are evaluated
even for models without a "_none" class.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from core.config import (BACKGROUND_LABEL, CFG, CHECKPOINT_PATH, DATASETS_DIR, RAW_DIM, REPORTS_DIR,
                         data_path)
from core.model import Predictor
from core.recognizer import StreamingRecognizer, decide

SOURCE_NAMES = {"landmarks": "WLASL", "asl_citizen_landmarks": "ASL Citizen", "own_landmarks": "own",
                "background_landmarks": "background"}


def source_of(path: str) -> str:
    """Dataset a landmark file belongs to: name of its <root>/<class>/<file>.npy root."""
    root = Path(path).parent.parent
    name = root.name if root.parent.resolve() == DATASETS_DIR.resolve() else str(root)
    return SOURCE_NAMES.get(name, name)


def scores(y_true, y_pred, top5) -> dict:
    return {"test_samples": len(y_true),
            "top1_accuracy": accuracy_score(y_true, y_pred),
            "top5_accuracy": float(np.mean(top5)),
            # over the sign classes in the test set: a sign predicted as "_none" (or as a class
            # with no test clips) costs recall, but must not add an extra F1 = 0 class to the mean
            "macro_f1": f1_score(y_true, y_pred, labels=sorted(set(y_true)), average="macro",
                                 zero_division=0)}


def live_words(raw: np.ndarray, predictor, cfg, pad: int = 10) -> list[str]:
    """Words the LIVE recogniser would output for this clip (blank frames before/after)."""
    rec = StreamingRecognizer(predictor.predict, cfg)
    blank = np.zeros(RAW_DIM, np.float32)
    words = []
    for v in [*([blank] * pad), *raw, *([blank] * pad)]:
        words += [e.label for e in rec.push(v) if e.kind == "word"]
    words += [e.label for e in rec.flush() if e.kind == "word"]
    return words


def live_outcome(words: list[str], label: str) -> str:
    if words == [label]:
        return "correct"
    if label in words:
        return "correct_with_extra"
    return "missed" if not words else "wrong"


def has_wrong_word(words: list[str], label: str) -> bool:
    """Any output word other than the true one (a repeat of the true word does not count)."""
    return any(w != label for w in words)


def background_kind(path: str) -> str:
    stem = Path(path).stem
    return stem.split("_")[1] if stem.startswith("gen_") else "recorded"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=CHECKPOINT_PATH)
    ap.add_argument("--reports", type=Path, default=REPORTS_DIR,
                    help="folder with split.json/history.json from training; outputs go here too")
    ap.add_argument("--split", type=Path,
                    help="split.json whose test set to use (default: <reports>/split.json)")
    ap.add_argument("--threshold", type=float,
                    help=f"default: the checkpoint's tuned value, else {CFG.inference.confidence_threshold}")
    ap.add_argument("--margin", type=float,
                    help=f"default: the checkpoint's tuned value, else {CFG.inference.margin}")
    ap.add_argument("--no-live-sim", action="store_true", help="skip the live-pipeline simulation")
    args = ap.parse_args()
    reports = args.reports
    cfg = CFG.inference
    split = json.loads((args.split or reports / "split.json").read_text())
    pred = Predictor(args.model)
    threshold_source = pred.apply_thresholds(cfg, args.threshold, args.margin)
    classes = pred.classes
    c2i = {c: i for i, c in enumerate(classes)}
    live = not args.no_live_sim

    # ---------------------------------------------------------- sign clips
    y_true, y_pred, top5, sources, decisions, outcomes, wrong = [], [], [], [], [], [], []
    unknown = Counter()
    test = [(str(data_path(f)), lbl) for f, lbl in split["test"]]  # survives a moved project
    background = [(f, lbl) for f, lbl in test if lbl == BACKGROUND_LABEL]
    for f, label in test:
        if label == BACKGROUND_LABEL:
            continue
        if label not in c2i:  # test set from another model with classes this one never saw
            unknown[label] += 1
            continue
        raw = np.load(f)
        p = pred.predict_proba(raw)
        if p is None:
            continue
        order = np.argsort(p)[::-1]
        y_true.append(c2i[label])
        y_pred.append(int(order[0]))
        top5.append(c2i[label] in order[:5])
        sources.append(source_of(f))
        ok, _ = decide([(classes[i], float(p[i])) for i in order[:3]], cfg)
        decisions.append("rejected" if not ok else
                         "accepted_correct" if order[0] == c2i[label] else "accepted_wrong")
        if live:
            words = live_words(raw, pred, cfg)
            outcomes.append(live_outcome(words, label))
            wrong.append(has_wrong_word(words, label))

    def rates(values, keys):
        n = max(len(values), 1)
        c = Counter(values)
        return {k: c[k] / n for k in keys}

    dec_keys = ("accepted_correct", "accepted_wrong", "rejected")
    live_keys = ("correct", "correct_with_extra", "wrong", "missed")
    metrics = {**scores(y_true, y_pred, top5),
               "num_classes": len(pred.sign_classes),
               "has_background_class": BACKGROUND_LABEL in classes,
               "best_val_acc": pred.metrics.get("val_acc"),
               "model": str(args.model),
               "threshold": cfg.confidence_threshold, "margin": cfg.margin,
               "threshold_source": threshold_source,
               "decision": rates(decisions, dec_keys)}
    if live:
        metrics["live_sim"] = {**rates(outcomes, live_keys), "wrong_word": float(np.mean(wrong)) if wrong else 0.0}
    if unknown:
        metrics["skipped_unknown_class"] = dict(unknown)
    by_source = {}
    for s in sorted(set(sources)):
        idx = [i for i, x in enumerate(sources) if x == s]
        by_source[s] = scores([y_true[i] for i in idx], [y_pred[i] for i in idx], [top5[i] for i in idx])
        by_source[s]["decision"] = rates([decisions[i] for i in idx], dec_keys)
        if live:
            by_source[s]["live_sim"] = {**rates([outcomes[i] for i in idx], live_keys),
                                        "wrong_word": float(np.mean([wrong[i] for i in idx]))}
    metrics["by_source"] = by_source

    # ---------------------------------------------------- background clips
    if background:
        per_kind: dict[str, list] = {}
        for f, _ in background:
            raw = np.load(f)
            p = pred.predict_proba(raw)
            if p is None:
                continue
            order = np.argsort(p)[::-1][:3]
            fp = decide([(classes[i], float(p[i])) for i in order], cfg)[0]
            fp_live = bool(live_words(raw, pred, cfg)) if live else None
            per_kind.setdefault(background_kind(f), []).append((fp, fp_live))
        allv = [v for vs in per_kind.values() for v in vs]

        def fp_rates(vs):
            out = {"clips": len(vs), "false_positive_rate": float(np.mean([a for a, _ in vs]))}
            if live:
                out["live_false_positive_rate"] = float(np.mean([b for _, b in vs]))
            return out
        metrics["background"] = {**fp_rates(allv), "by_kind": {k: fp_rates(v) for k, v in sorted(per_kind.items())}}

    reports.mkdir(parents=True, exist_ok=True)
    (reports / "metrics.json").write_text(json.dumps(metrics, indent=2))
    sign_idx = [i for i, c in enumerate(classes) if c != BACKGROUND_LABEL]
    report = classification_report(y_true, y_pred, labels=sign_idx,
                                   target_names=[classes[i] for i in sign_idx], zero_division=0)
    (reports / "classification_report.txt").write_text(report)

    pairs = Counter((classes[t], classes[p]) for t, p in zip(y_true, y_pred) if t != p)
    (reports / "worst_confusions.txt").write_text(
        "\n".join(f"{n:3d}  true={a:<15} predicted={b}" for (a, b), n in pairs.most_common(30)))

    cm = confusion_matrix(y_true, y_pred, labels=range(len(classes)), normalize="true")
    size = max(6, len(classes) * 0.3)
    fig, ax = plt.subplots(figsize=(size, size))
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    if len(classes) <= 60:
        ax.set_xticks(range(len(classes)), classes, rotation=90, fontsize=7)
        ax.set_yticks(range(len(classes)), classes, fontsize=7)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion matrix (test top-1 = {metrics['top1_accuracy']:.1%})")
    fig.tight_layout()
    fig.savefig(reports / "confusion_matrix.png", dpi=130)
    plt.close(fig)

    hist_path = reports / "history.json"
    if hist_path.exists():
        h = json.loads(hist_path.read_text())
        ep = [r["epoch"] for r in h]
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
        a1.plot(ep, [r["train_loss"] for r in h], label="train")
        a1.plot(ep, [r["val_loss"] for r in h], label="val")
        a1.set_title("Loss")
        a1.legend()
        a2.plot(ep, [r["train_acc"] for r in h], label="train")
        a2.plot(ep, [r["val_acc"] for r in h], label="val")
        a2.set_title("Accuracy")
        a2.legend()
        fig.tight_layout()
        fig.savefig(reports / "training_curves.png", dpi=120)
        plt.close(fig)

    print(json.dumps(metrics, indent=2))
    print(f"\nthreshold {cfg.confidence_threshold}, margin {cfg.margin} ({threshold_source})")
    print(f"{'sign test set':<14}{'clips':>6}{'top-1':>8}{'top-5':>8}{'macro F1':>10}{'accepted ok':>13}"
          f"{'acc. wrong':>12}" + (f"{'live correct':>14}" if live else ""))
    for name, m in [*by_source.items(), ("overall", metrics)]:
        line = (f"{name:<14}{m['test_samples']:>6}{m['top1_accuracy']:>8.1%}{m['top5_accuracy']:>8.1%}"
                f"{m['macro_f1']:>10.3f}{m['decision']['accepted_correct']:>13.1%}"
                f"{m['decision']['accepted_wrong']:>12.1%}")
        if live:
            line += f"{m['live_sim']['correct']:>14.1%}"
        print(line)
    if "background" in metrics:
        b = metrics["background"]
        print(f"\n{'background':<14}{'clips':>6}{'FP (clip)':>11}" + (f"{'FP (live)':>11}" if live else ""))
        for name, m in [*b["by_kind"].items(), ("all", b)]:
            print(f"{name:<14}{m['clips']:>6}{m['false_positive_rate']:>11.1%}"
                  + (f"{m['live_false_positive_rate']:>11.1%}" if live else ""))
    print(report)
    print(f"plots and reports saved in {reports}")


if __name__ == "__main__":
    main()
