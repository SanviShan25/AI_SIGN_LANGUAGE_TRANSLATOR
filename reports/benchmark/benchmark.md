Machine: MacBook Air (Apple M4, 16 GB), macOS 27.2.1, Python 3.12.16, PyTorch 2.15.0, ONNX Runtime 1.32.0

| Measure | Result |
|---|---|
| MediaPipe landmarks (hands + pose, CPU) | 40.0 ms/frame median (p95 72.8) |
| Preprocessing (features) | 0.32 ms/segment |
| Model, torch-cpu | 1.66 ms/segment (p95 2.95) |
| Model, torch-mps | 4.44 ms/segment (p95 13.17) |
| Model, onnx-fp32 | 2.88 ms/segment (p95 7.20) |
| Model, onnx-int8 | 2.25 ms/segment (p95 6.63) |
| Sign end → word shown (demo video, torch-mps) | 139 ms median (p95 446), of which compute 54 ms |
| Size, patient.pt | 5.19 MB |
| Size, patient.onnx | 5.23 MB |
| Size, patient.int8.onnx | 1.47 MB |
| Parameters | 1.29 M |
| Peak RAM, whole live pipeline with torch-cpu | 1087 MB (median of 3 runs, 1032-1088) |
| Peak RAM, whole live pipeline with onnx-int8 (no PyTorch loaded) | 943 MB (median of 3 runs, 942-948) |

| Test split (unseen signers) | Top-1 | Live correct | Wrong word | Background FP |
|---|---|---|---|---|
| torch-cpu | 94.2% | 78.7% | 0.9% | 7.6% |
| onnx-fp32 | 94.2% | 78.7% | 0.9% | 7.6% |
| onnx-int8 | 94.7% | 78.7% | 0.9% | 7.6% |
