"""scripts/benchmark.py helpers (the measurements themselves need the models and a demo video)."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts import benchmark  # noqa: E402


def test_summary_timed_and_ram():
    s = benchmark.summary([1.0, 2.0, 3.0, 4.0, 100.0])
    assert s["median_ms"] == 3.0 and s["n"] == 5 and 4.0 < s["p95_ms"] <= 100.0
    out, ms = benchmark.timed(sum, [1, 2, 3])
    assert out == 6 and ms >= 0
    assert 10 < benchmark.peak_rss_mb() < 100_000     # MB, whatever the OS reports it in


def test_demo_sign_ends(tmp_path, monkeypatch):
    for name, ends, secs in (("a", [1.0, 2.5], 4.0), ("b", [0.5], 2.0)):
        (tmp_path / f"{name}.json").write_text(json.dumps({"clips": [{"end_s": e} for e in ends], "seconds": secs}))
    monkeypatch.setattr(benchmark, "DEMO", tmp_path)
    assert benchmark.demo_sign_ends(["a", "b"]) == [1.0, 2.5, 4.5]


def fake_result():
    sp = {"preprocess": {"median_ms": 0.3, "p95_ms": 0.4}, "model": {"median_ms": 1.0, "p95_ms": 2.0}}
    p = {"top1": 0.942, "live_correct": 0.787, "wrong_word": 0.009, "background_fp": 0.076}
    return {"machine": {"model": "Laptop", "chip": "CPU", "memory": "8 GB", "os": "Linux", "python": "3.12",
                        "torch": "2", "onnxruntime": "1"},
            "mediapipe": {"median_ms": 19.0, "p95_ms": 25.0},
            "segment_speed": {"torch-cpu": sp, "onnx-int8": sp},
            "end_to_end": {"backend": "torch-cpu", "latency": {"median_ms": 94, "p95_ms": 400},
                           "compute_on_word_frame": {"median_ms": 23}},
            "size": {"patient.pt": 5.19}, "parameters": 1_290_000,
            "peak_ram": [{"backend": "onnx-int8", "torch_loaded": False, "peak_rss_mb": 950, "runs_mb": [940, 950, 960]}],
            "parity": {"torch-cpu": p, "onnx-int8": p}}


def test_table():
    md = benchmark.table(fake_result())
    assert md.startswith("Machine: Laptop (CPU, 8 GB), Linux")
    assert "| Model, onnx-int8 | 1.00 ms/segment (p95 2.00) |" in md
    assert "(no PyTorch loaded) | 950 MB (median of 3 runs, 940-960) |" in md
    assert "| torch-cpu | 94.2% | 78.7% | 0.9% | 7.6% |" in md


def test_saved_benchmark_parity():
    """If the benchmark was run here: ONNX must match PyTorch within 0.5 points on the test split."""
    path = ROOT / "reports" / "benchmark" / "benchmark.json"
    if not path.exists():
        pytest.skip("benchmark not run on this machine")
    res = json.loads(path.read_text())
    ref = res["parity"]["torch-cpu"]
    for name, p in res["parity"].items():
        for k in ("top1", "live_correct"):
            assert abs(p[k] - ref[k]) <= benchmark.PARITY_TOLERANCE + 1e-9, (name, k)
    assert (ROOT / "reports" / "benchmark" / "benchmark.md").read_text().strip() == benchmark.table(res).strip()
