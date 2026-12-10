#  AI Sign Language Translator

Real-time **sign language → English text → speech**, from a normal webcam.

```
Webcam / video
   │  MediaPipe (hands + upper body)            core/landmarks.py
   ▼
Landmarks (T × 147)
   │  body-relative normalisation, hand shape,  core/preprocessing.py
   │  time resampling, augmentation
   ▼
Transformer encoder classifier                  core/model.py
   │
   ▼
Streaming segmenter: one sign = one word        core/recognizer.py
   │  "ME  HAPPY  SEE  YOU"
   ▼
LLM grammar layer (Claude / OpenAI / Groq /     llm_layer/grammar_correction.py
Ollama, offline rule-based fallback)
   │  "I'm happy to see you."
   ▼
Text-to-speech                                  speech/text_to_speech.py
   │
   ▼
OpenCV app · Streamlit dashboard · REST API     inference/ · dashboard/ · api/
```

## Project structure

| Folder | What it does |
|---|---|
| `core/` | config, landmark extraction, features, model, streaming recogniser, pipeline (shared by everything) |
| `data_collection/` | `extract_landmarks.py` (videos → .npy), `record_signs.py` (webcam → .npy), `record_background.py` (you not signing → `_none` clips), `collect_data.py` (webcam → video) |
| `training/` | `train_transformer.py`, `evaluate.py` (held-out test set, confusion matrix, curves) |
| `inference/` | `realtime_detection.py` (words), `sentence_detection.py` (full pipeline with speech) |
| `llm_layer/` | gloss → natural sentence |
| `speech/` | offline + online TTS |
| `dashboard/` | Streamlit web app (live webcam, upload, metrics) |
| `api/` | FastAPI server for apps / websites |
| `scripts/` | model download, synthetic data |
| `tests/` | pytest unit tests |

## Quick start

```bash
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
python -m scripts.download_models    # needed for mediapipe >= 0.10.30 (Tasks API)
python test_mediapipe.py             # check webcam + hand tracking
pytest -q                            # unit tests
make smoke                           # whole train → eval pipeline on synthetic data (no videos needed)
```

### 1. Get data (pick one or both)

**A. WLASL** — put videos as `datasets/WLASL/dataset/SL/<word>/<id>.mp4`
(from the Kaggle "WLASL processed" download this is done with symlinks, no copy), then:
```bash
python -m scripts.prepare_wlasl --src ~/.cache/kagglehub/datasets/risangbaskoro/wlasl-processed/versions/5
python -m data_collection.extract_landmarks --max-classes 50 --workers 4   # → datasets/landmarks/
```

**B. Your own signs** (fastest, best for a live demo):
```bash
python -m data_collection.record_signs --signs hello thanks yes no please sorry help --per-sign 30
```
Clips go to `datasets/own_landmarks/<sign>/` (separate from WLASL, so the benchmark stays clean).
Record with different lighting, distance, clothes and both hands. 30+ clips per sign.

### 2. Train and evaluate
```bash
python -m training.train_transformer   # WLASL only → models/sign_transformer.pt
python -m training.evaluate          # → reports/metrics.json, confusion_matrix.png, ...

# combined model for the live demo (see Results): WLASL + ASL Citizen + background class "_none"
python -m scripts.make_background                     # builds datasets/background_landmarks/_none
python -m data_collection.record_background --seconds 60   # optional: you NOT signing -> more _none clips
python -m training.train_transformer --data datasets/landmarks datasets/asl_citizen_landmarks \
    datasets/background_landmarks --out models/combined.pt --reports reports/combined --robust-framing
python -m training.evaluate --model models/combined.pt --reports reports/combined
```
`--robust-framing` (for webcam models) trains with simulated tight framing (idle hand out of view,
hands below the shoulders cut off, arm points missing) and ignores off-screen arm points. It is
stored in the checkpoint; the WLASL benchmark model does not use it.

### 3. Run it
```bash
python -m inference.realtime_detection      # word level
python -m inference.sentence_detection      # words → sentence → speech
streamlit run dashboard/app.py              # web dashboard
uvicorn api.server:app --port 8000          # REST API → http://localhost:8000/docs
```
All of these load `models/sign_transformer.pt` by default. To use another checkpoint:
```bash
python -m inference.realtime_detection --model models/combined.pt
python -m inference.sentence_detection --model models/combined.pt
SIGN_MODEL_PATH=models/combined.pt streamlit run dashboard/app.py
SIGN_MODEL_PATH=models/combined.pt uvicorn api.server:app --port 8000
```
(`SIGN_MODEL_PATH` may be absolute or relative to the project root.)

**Camera framing matters.** The training videos show the upper body down to about the waist
(shoulders at ~50-75 % of the image height, the resting hand visible). Sit back or lower/tilt the
camera so your chest and resting hands are in view; the live apps show an orange hint when the
view is too tight. The segmentation follows the measured camera frame rate, so 15 fps works too.

**How to sign for the live app:** sign a word, then hold your hands still for ~0.4 s or drop them
out of view, sign the next word. Keep hands down or resting ~1.5 s (or press ENTER) to finish the
sentence. Resting hands (desk, near the face) are ignored.

Live options (both live apps; threshold and margin are also sliders in the dashboard sidebar):
```bash
python -m inference.sentence_detection --model models/combined.pt --threshold 0.8 --margin 0.3 --debug
```
`--threshold` / `--margin`: accept a word only if top-1 >= threshold and top-1 minus top-2 >= margin.
`--debug [DIR]`: save every segment (raw landmarks `.npy` + `.json` with kind, reason, top-3, fps) to
`debug_segments/` (git-ignored), including discarded ones.
Segmentation settings (stillness 0.4 s, minimum hand travel, max length) are in
`InferenceConfig` in `core/config.py`.

### LLM layer (optional)
Works offline with a rule-based fallback. For proper grammar set one of:
```bash
export ANTHROPIC_API_KEY=...        # or OPENAI_API_KEY / GROQ_API_KEY
export SIGN_LLM_PROVIDER=ollama     # free + local, needs `ollama run llama3.1`
```

### Docker
```bash
docker build -t sign-translator .
docker run -p 8000:8000 -v $PWD/models:/app/models sign-translator
```

## Datasets & licenses

| Dataset | Used for | License / terms |
|---|---|---|
| [WLASL](https://dxli94.github.io/WLASL/) (Kaggle "WLASL processed") | benchmark + combined model | Computational Use of Data Agreement (C-UDA): academic, non-commercial use |
| [ASL Citizen](https://www.microsoft.com/en-us/research/project/asl-citizen/) (Microsoft Research) | combined model (webcam signers, official signer-independent splits) | Microsoft Research License: **non-commercial research only**, no redistribution |

- **No videos are redistributed.** Videos, landmarks and checkpoints trained on them stay local (`datasets/` and `models/*.pt` are git-ignored). Only code and aggregate results are published.
- ASL Citizen is fetched with `python -m scripts.prepare_asl_citizen`, which downloads only the videos of the classes you use (not the 46 GB archive). Commercial use requires contacting Microsoft (ASL_Citizen@microsoft.com).
- If you publish results, cite *ASL Citizen: A Community-Sourced Dataset for Advancing Isolated Sign Language Recognition* (Desai et al., 2023) and *Word-level Deep Sign Language Recognition from Video* (Li et al., 2020, WLASL).

## Design decisions

- **Landmarks, not pixels.** 147 numbers per frame instead of a full image: trains on a laptop, robust to background and skin tone, runs in real time on CPU.
- **Hands put in fixed left/right slots** by the nearest pose wrist (MediaPipe's handedness label only as a fallback, it flips on mirrored images), plus upper-body pose, because where a sign happens relative to the body changes its meaning.
- **Body-relative normalisation** (centred on shoulders, scaled by shoulder width), so distance from camera and position in frame don't matter. Covered by a unit test.
- **Augmentation:** speed change, temporal crop, rotation, scale, jitter, left/right mirroring, simulated tracking loss.
- **Motion-aware segmentation** instead of a blind sliding window: a sign ends when the hands leave the view or stay still for ~0.4 s; segments with almost no hand travel or longer than 3 s are discarded without predicting.
- **Strict rejection + background class:** a word needs top-1 >= 0.8 and a 0.3 lead over top-2, and a "_none" class (built from idle frames, held hands, fidgeting and generic movements in the training videos) absorbs non-signs. "_none" is never output.
- **Held-out test split** saved in `reports/split.json`; the reported accuracy is never on training data.

## Results

Numbers from `python -m training.evaluate` on the held-out test split (never trained on).

**WLASL only** (benchmark: no own recordings mixed in)

| Dataset | Classes | Clips (train/val/test) | Test top-1 | Test top-5 | Macro F1 |
|---|---|---|---|---|---|
| WLASL, 50 classes with most videos | 50 | 614 (429/92/93) | 60.2 % | 87.1 % | 0.547 |

Default config (d_model 192, 4 layers, 1.3 M params), best val acc 81.5 % (epoch 100).
Only ~2 test clips per class, so expect a few points of noise.

**Combined model: WLASL + ASL Citizen** (`models/combined.pt`, for the live webcam demo)

Same 50 classes. ASL Citizen adds 2,152 webcam clips from 52 signers for 48 of them (`short`
and `trade` have no ASL Citizen match; `delay` = `POSTPONE`). ASL Citizen uses its official
signer-independent splits, so its **test signers are never seen in training**. The WLASL
train/val/test split is identical to the benchmark above, so the WLASL rows are directly comparable.

| Model | Test set | Clips | Test top-1 | Test top-5 | Macro F1 |
|---|---|---|---|---|---|
| WLASL-only (benchmark) | WLASL | 93 | 60.2 % | 87.1 % | 0.547 |
| WLASL-only (benchmark) | ASL Citizen, unseen signers | 855 | 65.7 % | 83.0 % | 0.638 |
| WLASL-only (benchmark) | overall | 948 | 65.2 % | 83.4 % | 0.638 |
| Combined v1 (no background class) | WLASL | 93 | 72.0 % | 90.3 % | 0.677 |
| Combined v1 (no background class) | ASL Citizen, unseen signers | 855 | 94.4 % | 98.9 % | 0.924 |
| Combined v1 (no background class) | overall | 948 | 92.2 % | 98.1 % | 0.892 |
| Combined v2 (+ `_none`) | WLASL | 93 | 73.1 % | 84.9 % | 0.706 |
| Combined v2 (+ `_none`) | ASL Citizen, unseen signers | 855 | 94.4 % | 98.6 % | 0.917 |
| Combined v2 (+ `_none`) | overall | 948 | 92.3 % | 97.3 % | 0.883 |
| **Combined v3 (+ `--robust-framing`, current)** | WLASL | 93 | 71.0 % | 83.9 % | 0.662 |
| **Combined v3 (+ `--robust-framing`, current)** | ASL Citizen, unseen signers | 855 | **94.7 %** | 99.2 % | 0.913 |
| **Combined v3 (+ `--robust-framing`, current)** | overall | 948 | 92.4 % | 97.7 % | 0.877 |

Tight webcam framing (ASL Citizen test signers with the idle hand removed and hands below a
head-and-shoulders crop line erased, i.e. what a close laptop camera sees): v2 50.2 % top-1 /
34.7 % live correct -> **v3 82.0 % / 61.8 %**.

Top-1 here is the plain argmax on sign clips, as before. **Live behaviour** (each held-out clip
fed through the real streaming recogniser; background = 351 held-out `_none` clips built only
from test videos / test signers):

| Setup | Signs → correct word | Background → any word (false positive) |
|---|---|---|
| v1 + old live pipeline (threshold 0.55, no margin, no stillness/motion rules) | 85.8 % | 74.9 % |
| v1 + new pipeline (0.8 / 0.3, stillness end, motion + length discards) | 80.3 % | 18.2 % |
| v2 + new pipeline | 79.9 % | 6.8 % |
| **v3 + new pipeline (current)** | 78.6 % | **6.6 %** |

v2 false positives by kind: static held hands 0 %, idle edges of videos 1.2 %, slow drifting /
fidgeting 7.5 %, smooth generic movements 25 %. Of the sign clips, 79.9 % give exactly the right
word, 4.9 % the right word plus an extra, 2.5 % a wrong word and 12.8 % nothing (mostly a sign
split by a pause > 0.4 s, or rejected as unsure). The background clips are synthetic/derived, not
real webcam footage of you: record some with `record_background` for a realistic estimate.

```bash
python -m scripts.prepare_asl_citizen --map delay=POSTPONE what=WHAT1+WHAT2   # ~1.1 GB, only these classes
python -m data_collection.extract_landmarks --src datasets/ASL_CITIZEN --out datasets/asl_citizen_landmarks --workers 4
python -m scripts.make_background
python -m training.train_transformer --data datasets/landmarks datasets/asl_citizen_landmarks \
    datasets/background_landmarks --out models/combined.pt --reports reports/combined
python -m training.evaluate --model models/combined.pt --reports reports/combined
# WLASL-only model on the same combined test set:
python -m training.evaluate --split reports/combined/split.json --reports reports/wlasl_model_on_combined_test
```
Folders with the same class name are merged into one class; any folder can be added the same
way (e.g. `datasets/own_landmarks`).

## Limitations / roadmap
- Isolated-sign classifier + segmentation, not true continuous sign language recognition (CSLR, e.g. CTC on How2Sign / PHOENIX).
- No facial expressions yet (important for grammar in ASL); next step is adding face landmarks.
- Indian Sign Language (ISL) support via the INCLUDE dataset.
- Export to ONNX / TFLite for mobile; run MediaPipe in the browser and call `/translate/landmarks`.
