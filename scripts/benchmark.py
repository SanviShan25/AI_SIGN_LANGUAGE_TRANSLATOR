"""On-device performance of the healthcare model on this machine.

    python -m scripts.export_onnx          # once: models/patient.onnx + .int8.onnx
    python -m scripts.benchmark            # -> reports/benchmark/benchmark.json + a Markdown table

Measures
  * MediaPipe landmark extraction, ms per frame (CPU; the Python Tasks API has no GPU delegate on macOS)
  * preprocessing + model inference, ms per segment: PyTorch CPU, PyTorch MPS (if available),
    ONNX Runtime fp32 and int8 (CPU), on real test-split segments
  * end-to-end latency from the end of a sign to the word being shown, on a demo sentence video:
    (frame at which the recogniser emits the word - end of the sign clip in the video) + the
    compute time spent on that frame (MediaPipe + preprocessing + model). The first part is the
    segmentation rule (hands still 0.4 s / gone 0.2 s); the second is what the machine adds.
  * model size (MB) and parameter count; peak RAM of the whole live pipeline (MediaPipe + model +
    recogniser on the demo video) in a fresh process, for PyTorch and for ONNX int8
  * accuracy parity on the patient TEST split: top-1, live correct, wrong word and background
    false positives for PyTorch vs ONNX fp32 vs ONNX int8 (must agree within 0.5 points)
Nothing is trained and no checkpoint, metric or split file is changed.
"""

from __future__ import annotations

import argparse
import json
import platform
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from core.config import BACKGROUND_LABEL, CFG, MODELS_DIR, REPORTS_DIR, ROOT, data_path
from core.preprocessing import raw_to_features

DEMO = ROOT / "demo" / "patient"
PARITY_TOLERANCE = 0.005  # 0.5 percentage points


# ------------------------------------------------------------------ helpers
def machine() -> dict:
    info = {"python": platform.python_version(), "os": f"macOS {platform.mac_ver()[0]}" if sys.platform == "darwin"
            else platform.platform()}
    if sys.platform == "darwin":
        out = subprocess.run(["system_profiler", "SPHardwareDataType"], capture_output=True, text=True).stdout
        fields = dict(line.strip().split(": ", 1) for line in out.splitlines() if ": " in line)
        info.update(model=fields.get("Model Name"), chip=fields.get("Chip"), memory=fields.get("Memory"))
    else:
        info.update(model=platform.node(), chip=platform.processor())
    import onnxruntime
    import torch
    info.update(torch=torch.__version__, onnxruntime=onnxruntime.__version__)
    return info


def peak_rss_mb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e6 if sys.platform == "darwin" else r / 1e3  # bytes on macOS, KiB on Linux


def summary(ms: list[float]) -> dict:
    return {"median_ms": statistics.median(ms), "p95_ms": float(np.percentile(ms, 95)), "n": len(ms)}


def timed(fn, *args):
    t = time.perf_counter()
    out = fn(*args)
    return out, (time.perf_counter() - t) * 1000


def read_frames(video: Path) -> tuple[list[np.ndarray], float]:
    import cv2
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    return frames, fps


def load(name: str):
    """'torch-cpu' | 'torch-mps' | 'onnx-fp32' | 'onnx-int8' -> predictor for the patient model."""
    if name.startswith("torch"):  # imported only here, so the ONNX pipeline runs without PyTorch
        import torch
        from core.model import Predictor
        return Predictor(MODELS_DIR / "patient.pt", device=torch.device(name.split("-")[1]))
    from core.onnx_model import OnnxPredictor
    return OnnxPredictor(MODELS_DIR / ("patient.onnx" if name == "onnx-fp32" else "patient.int8.onnx"))


def backends() -> list[str]:
    import torch
    mps = getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
    return ["torch-cpu"] + (["torch-mps"] if mps else []) + ["onnx-fp32", "onnx-int8"]


# ----------------------------------------------------------------- measures
def extract(frames) -> tuple[list[np.ndarray], list[float]]:
    from core.landmarks import LandmarkExtractor
    vecs, ms = [], []
    with LandmarkExtractor() as ex:
        for f in frames[:10]:          # warm-up (graph init), not timed
            ex.process(f)
        ex.reset()
        for f in frames:
            (vec, _), t = timed(ex.process, f)
            vecs.append(vec)
            ms.append(t)
    return vecs, ms


def segment_speed(pred, clips: list[np.ndarray], repeats: int = 3) -> dict:
    feats = [raw_to_features(c, pred.feat_cfg.seq_len, pred.feat_cfg.drop_offscreen_arms) for c in clips]
    feats = [f for f in feats if f is not None]
    for f in feats[:5]:
        pred.predict_features(f)       # warm-up
    pre = [timed(raw_to_features, c, pred.feat_cfg.seq_len, pred.feat_cfg.drop_offscreen_arms)[1] for c in clips]
    model = [timed(pred.predict_features, f)[1] for _ in range(repeats) for f in feats]
    return {"preprocess": summary(pre), "model": summary(model)}


def demo_sign_ends(names: list[str]) -> list[float]:
    """End time (s) of every sign clip in the joined reel, from the per-sentence .json files."""
    ends, offset = [], 0.0
    for n in names:
        meta = json.loads((DEMO / f"{n}.json").read_text())
        ends += [offset + c["end_s"] for c in meta["clips"]]
        offset += meta["seconds"]
    return ends


def end_to_end(vecs, mp_ms, fps, pred, sign_ends) -> dict:
    """Run the recogniser over the reel's landmarks frame by frame, as the live app does."""
    from core.recognizer import StreamingRecognizer
    cfg = CFG.inference
    pred.apply_thresholds(cfg)
    model_ms = {}

    def predict(raw):
        out, t = timed(pred.predict, raw, 4)
        model_ms["last"] = t
        return out

    rec = StreamingRecognizer(predict, cfg)
    rec.fps = fps
    words = []
    for i, v in enumerate(vecs):
        model_ms["last"] = 0.0
        for ev in rec.push(v):
            if ev.kind == "word":
                words.append({"word": ev.label, "frame": i, "shown_s": (i + 1) / fps,
                              "compute_ms": mp_ms[i] + model_ms["last"]})
    for w in words:  # match each word to the sign clip that ended last before it was shown
        end = max([e for e in sign_ends if e <= w["shown_s"]], default=None)
        w["after_sign_end_s"] = None if end is None else w["shown_s"] - end
        w["latency_ms"] = None if end is None else w["after_sign_end_s"] * 1000 + w["compute_ms"]
    lat = [w["latency_ms"] for w in words if w["latency_ms"] is not None]
    return {"words": words, "latency": summary(lat) if lat else None,
            "compute_on_word_frame": summary([w["compute_ms"] for w in words]) if words else None}


def parity(names: list[str]) -> dict:
    """Same test-split numbers as training.evaluate, for each backend."""
    from training.evaluate import has_wrong_word, live_outcome, live_words
    split = json.loads((REPORTS_DIR / "patient" / "split.json").read_text())
    test = [(np.load(data_path(f)), lbl) for f, lbl in split["test"]]
    out = {}
    for name in names:
        pred = load(name)
        cfg = CFG.inference
        pred.apply_thresholds(cfg)
        c2i = {c: i for i, c in enumerate(pred.classes)}
        top1, live, wrong, bg = [], [], [], []
        for raw, lbl in test:
            words = live_words(raw, pred, cfg)
            if lbl == BACKGROUND_LABEL:
                bg.append(bool(words))
                continue
            p = pred.predict_proba(raw)
            if p is None:
                continue
            top1.append(int(np.argmax(p)) == c2i[lbl])
            live.append(live_outcome(words, lbl) == "correct")
            wrong.append(has_wrong_word(words, lbl))
        out[name] = {"sign_clips": len(top1), "background_clips": len(bg), "top1": float(np.mean(top1)),
                     "live_correct": float(np.mean(live)), "wrong_word": float(np.mean(wrong)),
                     "background_fp": float(np.mean(bg))}
    ref = out[names[0]]
    for name in names[1:]:
        out[name]["max_abs_diff_vs_" + names[0]] = max(abs(out[name][k] - ref[k]) for k in
                                                       ("top1", "live_correct", "wrong_word", "background_fp"))
        out[name]["within_tolerance"] = out[name]["max_abs_diff_vs_" + names[0]] <= PARITY_TOLERANCE + 1e-9
    return out


def child(backend: str, video: Path) -> None:
    """Whole live pipeline in this (fresh) process; prints peak RAM as JSON."""
    from core.landmarks import LandmarkExtractor
    from core.recognizer import StreamingRecognizer
    frames, fps = read_frames(video)
    pred = load(backend)
    rec = StreamingRecognizer(lambda r: pred.predict(r, 4), CFG.inference)
    rec.fps = fps
    words = 0
    with LandmarkExtractor() as ex:
        for f in frames:
            words += sum(e.kind == "word" for e in rec.push(ex.process(f)[0]))
    print(json.dumps({"backend": backend, "peak_rss_mb": peak_rss_mb(), "words": words,
                      "torch_loaded": "torch" in sys.modules}))


def peak_ram(backend: str, video: Path, runs: int = 3) -> dict:
    """Median peak RSS over ``runs`` fresh processes (it varies by ~100-200 MB between runs)."""
    res = []
    for _ in range(runs):
        r = subprocess.run([sys.executable, "-m", "scripts.benchmark", "--child", backend, "--video", str(video)],
                           capture_output=True, text=True, cwd=ROOT)
        res.append(json.loads(r.stdout.strip().splitlines()[-1]))
    mbs = sorted(x["peak_rss_mb"] for x in res)
    return {**res[0], "peak_rss_mb": statistics.median(mbs), "runs_mb": mbs}


# --------------------------------------------------------------------- main
def table(res: dict) -> str:
    m = res["machine"]
    sp = res["segment_speed"]
    rows = [f"Machine: {m.get('model')} ({m.get('chip')}, {m.get('memory')}), {m['os']}, "
            f"Python {m['python']}, PyTorch {m['torch']}, ONNX Runtime {m['onnxruntime']}", "",
            "| Measure | Result |", "|---|---|",
            f"| MediaPipe landmarks (hands + pose, CPU) | {res['mediapipe']['median_ms']:.1f} ms/frame median "
            f"(p95 {res['mediapipe']['p95_ms']:.1f}) |",
            f"| Preprocessing (features) | {sp['torch-cpu']['preprocess']['median_ms']:.2f} ms/segment |"]
    for b in sp:
        rows.append(f"| Model, {b} | {sp[b]['model']['median_ms']:.2f} ms/segment (p95 {sp[b]['model']['p95_ms']:.2f}) |")
    e = res["end_to_end"]["latency"]
    rows.append(f"| Sign end → word shown (demo video, {res['end_to_end']['backend']}) | "
                f"{e['median_ms']:.0f} ms median (p95 {e['p95_ms']:.0f}), of which compute "
                f"{res['end_to_end']['compute_on_word_frame']['median_ms']:.0f} ms |")
    for k, v in res["size"].items():
        rows.append(f"| Size, {k} | {v:.2f} MB |")
    rows.append(f"| Parameters | {res['parameters'] / 1e6:.2f} M |")
    for r in res["peak_ram"]:
        rows.append(f"| Peak RAM, whole live pipeline with {r['backend']}"
                    f"{'' if r['torch_loaded'] else ' (no PyTorch loaded)'} | {r['peak_rss_mb']:.0f} MB "
                    f"(median of {len(r['runs_mb'])} runs, {min(r['runs_mb']):.0f}-{max(r['runs_mb']):.0f}) |")
    rows += ["", "| Test split (unseen signers) | Top-1 | Live correct | Wrong word | Background FP |",
             "|---|---|---|---|---|"]
    for b, p in res["parity"].items():
        rows.append(f"| {b} | {p['top1']:.1%} | {p['live_correct']:.1%} | {p['wrong_word']:.1%} | {p['background_fp']:.1%} |")
    return "\n".join(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path, default=DEMO / "reel.mp4",
                    help="demo sentence video (scripts/make_demo_video; reel = the three healthcare sentences)")
    ap.add_argument("--reel", nargs="+", default=["headache_medicine", "pain_help_doctor", "bathroom_please"],
                    help="sentence videos (in order) that make up --video, for the sign end times")
    ap.add_argument("--out", type=Path, default=REPORTS_DIR / "benchmark")
    ap.add_argument("--child", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.child:
        return child(args.child, args.video)
    for f in (MODELS_DIR / "patient.onnx", MODELS_DIR / "patient.int8.onnx", args.video):
        if not f.exists():
            raise SystemExit(f"missing {f} (run scripts.export_onnx / see README Demo videos)")

    from core.model import Predictor
    res = {"machine": machine()}
    names = backends()
    print("machine:", res["machine"])
    frames, fps = read_frames(args.video)
    vecs, mp_ms = extract(frames)
    res["mediapipe"] = summary(mp_ms)
    print(f"MediaPipe: {res['mediapipe']}")

    split = json.loads((REPORTS_DIR / "patient" / "split.json").read_text())
    clips = [np.load(data_path(f)) for f, lbl in split["test"] if lbl != BACKGROUND_LABEL][:100]
    res["segment_speed"] = {b: segment_speed(load(b), clips) for b in names}
    print("segment speed:", {b: round(v["model"]["median_ms"], 2) for b, v in res["segment_speed"].items()})

    app_backend = "torch-mps" if "torch-mps" in names else "torch-cpu"  # what the apps use (best_device)
    e2e = end_to_end(vecs, mp_ms, fps, load(app_backend), demo_sign_ends(args.reel))
    res["end_to_end"] = {"backend": app_backend, "video": str(args.video.relative_to(ROOT)), **e2e}
    print("end to end:", e2e["latency"], [(w["word"], round(w["latency_ms"] or -1)) for w in e2e["words"]])

    pt = Predictor(MODELS_DIR / "patient.pt")
    res["parameters"] = int(sum(p.numel() for p in pt.model.parameters()))
    res["size"] = {n: (MODELS_DIR / n).stat().st_size / 1e6
                   for n in ("patient.pt", "patient.onnx", "patient.int8.onnx")}
    res["peak_ram"] = [peak_ram(b, args.video) for b in ("torch-cpu", "onnx-int8")]
    print("peak RAM:", res["peak_ram"])
    res["parity"] = parity(["torch-cpu", "onnx-fp32", "onnx-int8"])
    print("parity:", json.dumps(res["parity"], indent=1))

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "benchmark.json").write_text(json.dumps(res, indent=1))
    md = table(res)
    (args.out / "benchmark.md").write_text(md + "\n")
    print("\n" + md)


if __name__ == "__main__":
    main()
