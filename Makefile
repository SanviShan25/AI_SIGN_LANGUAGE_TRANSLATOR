.PHONY: setup models extract train eval live sentence patient dashboard api web onnx benchmark test smoke

setup:      ; pip install -r requirements.txt
models:     ; python -m scripts.download_models
extract:    ; python -m data_collection.extract_landmarks --max-classes 50 --workers 4
train:      ; python -m training.train_transformer
eval:       ; python -m training.evaluate
live:       ; python -m inference.realtime_detection
sentence:   ; python -m inference.sentence_detection
# healthcare use case: patient model, offline mode (no cloud LLM, no online speech)
patient:    ; python -m inference.sentence_detection --model models/patient.pt --offline
dashboard:  ; streamlit run dashboard/app.py
api:        ; uvicorn api.server:app --reload --port 8000
# on-device export + numbers (models/*.onnx are git-ignored: check the ASL Citizen licence before sharing)
onnx:       ; python -m scripts.export_onnx
benchmark:  ; python -m scripts.benchmark
# local-only browser demo (MediaPipe Tasks JS + onnxruntime-web, no server-side processing)
web:
	@test -d web/node_modules || (cd web && npm install --no-audit --no-fund)
	@test -f models/patient.onnx || python -m scripts.export_onnx
	python -m scripts.serve_web
test:       ; pytest -q
# end-to-end check without any videos
smoke:
	python -m scripts.make_synthetic_data --out datasets/synthetic
	python -m training.train_transformer --data datasets/synthetic --epochs 15
	python -m training.evaluate
