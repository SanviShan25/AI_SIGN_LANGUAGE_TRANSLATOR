# Architecture

How the code is organised, how data flows through it, where each design decision lives, and the
exact commands behind every number in the [README](../README.md).

## Folder map

| Folder | Contents |
|---|---|
| `core/` | everything shared: `config.py` (paths, hyper-parameters, model list), `landmarks.py` (MediaPipe → 147 numbers per frame, skeleton drawing), `preprocessing.py` (normalisation, features, augmentation), `motion.py`, `predictor_base.py` (torch-free predictor interface), `model.py` (Transformer, checkpoint loading, `load_predictor`), `onnx_model.py` (ONNX Runtime predictor), `recognizer.py` (streaming segmentation + accept/reject), `confirm.py` (confirm mode, log, simulation), `pipeline.py` (landmarks/video → words → sentence), `offline.py` (privacy switch) |
| `data_collection/` | `extract_landmarks.py` (videos → `.npy`), `record_signs.py`, `record_background.py`, `collect_data.py` (webcam recording) |
| `training/` | `train_transformer.py`, `tune_thresholds.py` (validation only), `evaluate.py` (test split), `simulate_confirm.py` (confirm-mode simulation) |
| `inference/` | `realtime_detection.py` (words), `sentence_detection.py` (words → sentence → speech), `video_io.py` (webcam or video file in; window, mp4, GIF out), `confirm_ui.py` (confirm prompt overlay, keys), `debug.py` |
| `llm_layer/` | `grammar_correction.py`: gloss → English (Claude / OpenAI / Groq / Ollama / rule-based) |
| `speech/` | `text_to_speech.py`: pyttsx3 (on-device), gTTS (online, disabled offline) |
| `dashboard/` | Streamlit app: "Patient conversation" page (patient / staff cards, quick replies, yes/no board, history) and "Translator tools" (live webcam, upload, gloss → sentence, model report); model dropdown, confirm-mode toggle |
| `api/` | FastAPI server (`/translate/landmarks`, `/translate/video`, `/translate/gloss`, `/speech`) |
| `scripts/` | dataset preparation (`prepare_wlasl.py`, `prepare_asl_citizen.py`, `links.py`), `make_background.py`, `make_demo_video.py`, `make_synthetic_data.py`, `download_models.py`, `export_onnx.py` (ONNX + int8), `benchmark.py`, `confirm_stats.py`, `serve_web.py` (local browser demo server) |
| `web/` | browser demo, local only: `index.html`, `app.js` (camera, MediaPipe Tasks JS, onnxruntime-web, UI), `features.js` (JS port of preprocessing, recogniser, decision rule, confirm mode), `selftest.js` (self-test gate), `tests/parity.mjs` + `tests/selftest_gate.mjs` (used by `tests/test_web_parity.py`, `tests/test_selftest_gate.py`) |
| `tests/` | pytest; no datasets, models, webcam or network needed (checkpoint tests skip without models) |
| `reports/` | metrics per model: `reports/` (WLASL benchmark), `combined/`, `patient/` (incl. `confirm.json`), `patient_16/`, `wlasl_model_on_combined_test/`, `benchmark/` |
| git-ignored | `datasets/`, `models/*.pt`, `models/*.onnx` (+ `.onnx.json`), `demo/`, `debug_segments/`, `logs/`, `web/node_modules/`, `venv/` |

## Data flow

```
webcam / video file        inference/video_io.py: FrameSource
  → MediaPipe landmarks    core/landmarks.py: LandmarkExtractor.process        (T × 147 per frame)
  → segmentation           core/recognizer.py: StreamingRecognizer.push / _finish
  → features               core/preprocessing.py: raw_to_features            (body-relative, resampled)
  → Transformer            core/model.py: SignTransformer, Predictor.predict
  → accept / reject        core/recognizer.py: decide                         (threshold, margin, _none)
  → confirm (optional)     core/confirm.py: ConfirmSession.offer / answer       (top-3 + none; "did you mean")
  → gloss → sentence       llm_layer/grammar_correction.py: gloss_to_sentence
  → speech                 speech/text_to_speech.py: speak / synthesize_mp3
  → overlay / UI / JSON    inference/*_detection.py, dashboard/app.py, api/server.py (via core/pipeline.py)
```

`Predictor.predict` is PyTorch (`core/model.py`) or ONNX Runtime (`core/onnx_model.py`, picked by
`load_predictor` from the file suffix); the browser runs the same steps in `web/features.js` and
`web/app.js`. Training uses the same `raw_to_features`, so training and inference cannot disagree on features;
the feature settings (sequence length, `drop_offscreen_arms`) are stored in each checkpoint.

## Where each decision lives

| Decision | Code |
|---|---|
| Landmarks, not pixels (hands + 7 upper-body points, no face mesh) | `core/landmarks.py`: `LandmarkExtractor.process`; layout in `core/config.py` |
| Hands in fixed left/right slots by nearest pose wrist (MediaPipe's handedness flips on mirrored images) | `core/landmarks.py`: `LandmarkExtractor._put_hand` |
| Body-relative normalisation (centred on shoulders, scaled by shoulder width) | `core/preprocessing.py`: `_body_frame`, `raw_to_features` |
| Augmentation (speed, crop, rotation, scale, jitter, mirroring, tracking loss) | `core/preprocessing.py`: `augment_raw`, `mirror` |
| Tight-framing robustness (`--robust-framing`) | `core/preprocessing.py`: `framing_augment`, `drop_offscreen_arms` |
| Motion-aware segmentation (end on hands gone or still 0.4 s; discard too short / too little travel / > 3 s) | `core/recognizer.py`: `StreamingRecognizer.push`, `_finish`; `core/motion.py`: `hand_travel`; settings in `InferenceConfig` |
| Frame-rate independence (counts defined at 30 fps, rescaled) | `core/recognizer.py`: `StreamingRecognizer._n`, `fps` |
| `_none` background class, built from real landmark frames, split-aware | `scripts/make_background.py`: `make_static`, `make_drift`, `make_move`, `edge_clips`, `source_splits` |
| Accept rule: top-1 ≥ threshold, top-1 − top-2 ≥ margin, never `_none` | `core/recognizer.py`: `decide` |
| Signer-independent splits (ASL Citizen official), fixed per file | `scripts/prepare_asl_citizen.py` writes `splits.json`; `training/train_transformer.py`: `load_fixed_splits`, `make_split` |
| Merging classes (PAIN / HURT) and display labels | `training/train_transformer.py`: `merge_classes`; `core/model.py`: `save_checkpoint`, `Predictor.display` |
| Thresholds tuned on validation only, stored in the checkpoint | `training/tune_thresholds.py`: `segment_predictions`, `score`, `choose`; used via `core/model.py`: `Predictor.apply_thresholds` |
| Live-simulation metrics (correct / wrong word / missed / background FP) | `training/evaluate.py`: `live_words`, `live_outcome`, `has_wrong_word` |
| Offline mode | `core/offline.py`; `llm_layer/grammar_correction.py`: `_pick_provider`; `speech/text_to_speech.py`; `api/server.py`: `translate_video_ep`; `dashboard/app.py` |
| Skeleton-only rendering (no pixels, no faces) | `core/landmarks.py`: `draw_skeleton`; `--skeleton` in `inference/video_io.py` |
| Demo sentences from unseen test signers only | `scripts/make_demo_video.py`: `test_clips`, `choose_signers`, `idle_frames` |
| Confirm mode: top-3 + none, "Did you mean" between a lower bound and the threshold, only confirmed words in the sentence | `core/confirm.py`: `prompt_kind`, `ConfirmSession`; `inference/sentence_detection.py`: `handle`, `answer`; `inference/confirm_ui.py`: `draw_prompt`; `dashboard/app.py`: `prompt_buttons`, `live_panel`, `upload_panel`; `web/features.js`: `ConfirmSession` |
| "Did you mean" lower bound chosen on validation (stored in code, checkpoint unchanged) | `training/simulate_confirm.py`: `evaluate`, `main`; `core/confirm.py`: `CONFIRM_DEFAULTS` |
| Local confirmation log (labels and choices, no video) | `core/confirm.py`: `ConfirmSession._log`, `LOG_PATH`; `scripts/confirm_stats.py`: `stats` |
| Staff side: big high-contrast cards, quick replies, yes/no board, session-only history | `dashboard/app.py`: `bubble`, `add_message`, `QUICK_REPLIES`, page `PAGES[0]` |
| ONNX export (softmax inside the graph) and int8 dynamic quantisation | `scripts/export_onnx.py`: `export`, `quantize`; metadata via `core/onnx_model.py`: `meta_path` |
| Browser demo: same preprocessing in JS, local-only server, no uploads | `web/features.js`: `rawToFeatures`, `StreamingRecognizer`; `scripts/serve_web.py`: `Handler.translate_path`, `MODEL_FILES`, `LOOPBACK`; CSP in `web/index.html` |
| Browser self-test only on localhost + `SIGN_WEB_SELFTEST=1` (never auto-answers for a patient) | `web/selftest.js`: `selftestEnabled`; `scripts/serve_web.py`: `Handler.do_GET`, `selftest_requested` |
| Portable dataset links and split paths (project can move) | `scripts/links.py`: `make_link`; `core/config.py`: `data_path`, `portable_path` |

## Reproducing the numbers

All commands run from the project root with the venv active. Steps that download data are marked;
everything else is local. Training is seeded (`TrainConfig.seed = 42`), but GPU/MPS kernels are
not bit-exact, so a retrained model can differ by a clip or two.

**WLASL benchmark** (README "WLASL only" table; `reports/`):
```bash
python -m scripts.prepare_wlasl --src ~/.cache/kagglehub/datasets/risangbaskoro/wlasl-processed/versions/5
python -m data_collection.extract_landmarks --max-classes 50 --workers 4
python -m training.train_transformer                 # → models/sign_transformer.pt
python -m training.evaluate                          # → reports/metrics.json
```

**General model, combined v3** (README combined + live-behaviour tables; `reports/combined/`):
```bash
python -m scripts.prepare_asl_citizen --map delay=POSTPONE what=WHAT1+WHAT2      # downloads ~1.1 GB
python -m data_collection.extract_landmarks --src datasets/ASL_CITIZEN --out datasets/asl_citizen_landmarks --workers 4
python -m scripts.make_background
python -m training.train_transformer --data datasets/landmarks datasets/asl_citizen_landmarks \
    datasets/background_landmarks --out models/combined.pt --reports reports/combined --robust-framing
python -m training.evaluate --model models/combined.pt --reports reports/combined
# WLASL-only model on the same combined test set (rows "WLASL-only (benchmark)"):
python -m training.evaluate --split reports/combined/split.json --reports reports/wlasl_model_on_combined_test
```
v1 and v2 are the same command without `--robust-framing` (v2) and without
`datasets/background_landmarks` (v1); their checkpoints are kept locally as
`models/combined_v1.pt` / `combined_v2.pt` and can be re-scored with
`python -m training.evaluate --model models/combined_v2.pt --split reports/combined/split.json --reports <dir>`.
Two README figures came from one-off runs and **cannot be reproduced with a command in this repo**:
the "v1 + old live pipeline" row (older recogniser code) and the tight-framing comparison
(test clips passed through `framing_augment` before evaluation).

**Healthcare model** (README healthcare tables; `reports/patient/`):
```bash
python -m scripts.prepare_asl_citizen --out datasets/ASL_CITIZEN_PATIENT --classes pain hurt doctor nurse \
    medicine hospital sick help water bathroom yes no please thankyou headache breathe   # downloads 0.3 GB
python -m data_collection.extract_landmarks --src datasets/ASL_CITIZEN_PATIENT --out datasets/patient_landmarks --workers 4
python -m scripts.make_background --sources datasets/patient_landmarks --out datasets/patient_background \
    --static 0.18 --drift 0.18 --move 0.11
python -m training.train_transformer --data datasets/patient_landmarks datasets/patient_background \
    --out models/patient.pt --reports reports/patient --robust-framing \
    --merge pain=pain+hurt --display "pain=PAIN / HURT"
python -m training.tune_thresholds --model models/patient.pt --reports reports/patient   # validation table
python -m training.evaluate --model models/patient.pt --reports reports/patient          # test table, once
```
"Before" column (16 classes, 0.8 / 0.3; `reports/patient_16/`): the same `train_transformer`
command without `--merge` / `--display`, saved as `models/patient_16.pt`, then
`python -m training.evaluate --model models/patient_16.pt --reports reports/patient_16`.

**Sentence videos and GIFs** (seed tables and captions; outputs in git-ignored `demo/`). Each
seed builds one video per sentence; a sentence is "fully right" when `sentence_detection` prints
exactly its words:
```bash
for s in 0 1 2 3 4 5; do
  python -m scripts.make_demo_video --words mother deaf / who help / yes go --seed $s --out demo/seeds/$s
  python -m scripts.make_demo_video --dataset datasets/ASL_CITIZEN_PATIENT \
      --words headache medicine / pain help doctor / bathroom please --seed $s --out demo/patient_seeds/$s
  for v in demo/seeds/$s/*.mp4; do
    python -m inference.sentence_detection --model models/combined.pt --video $v --no-speech --no-window | grep -- '->'
  done
  for v in demo/patient_seeds/$s/*.mp4; do
    python -m inference.sentence_detection --model models/patient.pt --video $v --no-speech --no-window | grep -- '->'
  done
done
```
The GIFs use the best seeds (general: YES GO 2, WHO HELP 4, MOTHER DEAF 1; healthcare:
HEADACHE MEDICINE 5, PAIN HELP DOCTOR 3, BATHROOM PLEASE 5):
```bash
python -m scripts.make_demo_video --words yes go --seed 2
python -m scripts.make_demo_video --words who help --seed 4
python -m scripts.make_demo_video --words mother deaf --seed 1
printf "file 'yes_go.mp4'\nfile 'who_help.mp4'\nfile 'mother_deaf.mp4'\n" > demo/reel.txt
ffmpeg -f concat -safe 0 -i demo/reel.txt -c copy demo/reel.mp4
python -m inference.sentence_detection --model models/combined.pt --video demo/reel.mp4 \
    --no-speech --no-window --skeleton --save demo/reel_skeleton.mp4 --gif docs/demo.gif

python -m scripts.make_demo_video --dataset datasets/ASL_CITIZEN_PATIENT --out demo/patient --words headache medicine --seed 5
python -m scripts.make_demo_video --dataset datasets/ASL_CITIZEN_PATIENT --out demo/patient --words pain help doctor --seed 3
python -m scripts.make_demo_video --dataset datasets/ASL_CITIZEN_PATIENT --out demo/patient --words bathroom please --seed 5
printf "file 'headache_medicine.mp4'\nfile 'pain_help_doctor.mp4'\nfile 'bathroom_please.mp4'\n" > demo/patient/reel.txt
ffmpeg -f concat -safe 0 -i demo/patient/reel.txt -c copy demo/patient/reel.mp4
python -m inference.sentence_detection --model models/patient.pt --video demo/patient/reel.mp4 \
    --no-speech --no-window --skeleton --save demo/patient/reel_skeleton.mp4 --gif docs/patient_demo.gif
```

**Performance and ONNX parity** (README "Performance"; `reports/benchmark/`). Needs the
healthcare demo reel from above; timings depend on the machine and on what else is running:
```bash
make onnx             # python -m scripts.export_onnx → models/patient.onnx, .int8.onnx, .onnx.json
make benchmark        # python -m scripts.benchmark → reports/benchmark/benchmark.json + .md
```

**Confirm mode** (README confirm table; `reports/patient/confirm.json`): lower bound chosen on
validation, then the test split once:
```bash
python -m training.simulate_confirm --model models/patient.pt --reports reports/patient
python -m scripts.confirm_stats      # real answers from logs/confirmations.jsonl, after using confirm mode
```

**Browser demo** (local only; weights not to be shared until the ASL Citizen licence is checked):
```bash
make web              # cd web && npm install; export if needed; python -m scripts.serve_web
```

**Tests** (also run by `.github/workflows/tests.yml` on every push):
```bash
pytest -q -rs        # checkpoint tests skip without models/*.pt, the JS parity test without node
```
