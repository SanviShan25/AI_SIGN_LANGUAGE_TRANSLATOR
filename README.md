#  AI Sign Language Translator

Real-time **sign language → English text → speech**, from a normal webcam.

![Skeleton demo: three ASL sentences recognised word by word](docs/demo.gif)

*Skeleton rendering of the landmarks extracted from **unseen ASL Citizen test-split signers**
(never in training), not a webcam recording of me: no video pixels and no faces are shown, only
the MediaPipe hand/arm points (the circle marks the head position). Clips of three signers were
joined into sentences ("YES GO", "WHO HELP", "MOTHER DEAF") and run through the same pipeline as
the webcam app (`models/combined.pt`, offline rule-based grammar). These are the **best 3 of 18**
generated sentence videos; across all 18, 13 sentences were fully right and 31 of 36 words were
recognised (4 missed, 1 wrong). See [Demo videos](#demo-videos-no-webcam-needed).*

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
| `core/` | config, landmark extraction, features, model, streaming recogniser, pipeline, offline switch (shared by everything) |
| `data_collection/` | `extract_landmarks.py` (videos → .npy), `record_signs.py` (webcam → .npy), `record_background.py` (you not signing → `_none` clips), `collect_data.py` (webcam → video) |
| `training/` | `train_transformer.py`, `tune_thresholds.py` (decision rule chosen on the validation split, stored in the checkpoint), `evaluate.py` (held-out test set, confusion matrix, curves) |
| `inference/` | `realtime_detection.py` (words), `sentence_detection.py` (full pipeline with speech); webcam or `--video` |
| `llm_layer/` | gloss → natural sentence |
| `speech/` | offline + online TTS |
| `dashboard/` | Streamlit web app (live webcam, upload, metrics) |
| `api/` | FastAPI server for apps / websites |
| `scripts/` | model download, dataset preparation, synthetic data, demo sentence videos |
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
python -m inference.sentence_detection --model models/patient.pt --offline   # see Privacy
```
`--threshold` / `--margin`: accept a word only if top-1 >= threshold and top-1 minus top-2 >= margin.
Default: the values tuned for the model and stored in its checkpoint
(`training/tune_thresholds.py`; `models/patient.pt` has 0.7 / 0.6), else 0.8 / 0.3. The flags
override the stored values in the apps and in `training.evaluate`; the dashboard and the API use
the stored values too.
`--debug [DIR]`: save every segment (raw landmarks `.npy` + `.json` with kind, reason, top-3, fps) to
`debug_segments/` (git-ignored), including discarded ones.
Segmentation settings (stillness 0.4 s, minimum hand travel, max length) are in
`InferenceConfig` in `core/config.py`.

### Demo videos (no webcam needed)
Both live apps take a video file instead of the camera. It is processed exactly like the webcam
stream (same recogniser, overlay, LLM and speech) at the video's own frame rate:
```bash
python -m inference.sentence_detection --model models/combined.pt --video demo/who_help.mp4 --loop
python -m inference.realtime_detection --model models/combined.pt --video demo/who_help.mp4
```
`--loop` replays the video; `--save out.mp4` writes the annotated frames (H.264 if ffmpeg is installed);
`--gif docs/demo.gif` also makes a GIF (ffmpeg, shrunk until < 5 MB); `--no-window` processes a
video as fast as possible without a window; `--mirror` / `--no-mirror` (default: mirror only the webcam);
`--skeleton` draws only the landmarks on a dark background (no video pixels, no faces) - use it for
anything you share.

Sentence videos come from ASL Citizen **test-split** clips (signers not in train/val, so never seen
in training), joined with ~1 s of hands-down idle frames between signs:
```bash
python -m scripts.make_demo_video --words mother deaf / who help / yes go     # -> demo/*.mp4 + .json
python -m scripts.make_demo_video --words who help --signer P48 --seed 3       # pick signer / clip
```
One signer per sentence is used when someone signed every word. The `.json` next to each video lists
the clips, signer and timings. `--dataset datasets/ASL_CITIZEN_PATIENT` takes the clips from another
`prepare_asl_citizen` folder (see [Healthcare use case](#healthcare-use-case)). `demo/` is git-ignored:
the videos show real signers' faces and ASL Citizen may not be redistributed, so only skeleton
renderings go into `docs/`. The GIF above was made with:
```bash
python -m scripts.make_demo_video --words yes go --seed 2
python -m scripts.make_demo_video --words who help --seed 4
python -m scripts.make_demo_video --words mother deaf --seed 1
# join demo/yes_go.mp4, who_help.mp4, mother_deaf.mp4 into demo/reel.mp4 (ffmpeg concat), then
python -m inference.sentence_detection --model models/combined.pt --video demo/reel.mp4 \
    --no-speech --no-window --skeleton --save demo/reel_skeleton.mp4 --gif docs/demo.gif
```

### LLM layer (optional)
Works offline with a rule-based fallback. For proper grammar set one of (`SIGN_OFFLINE=1`
allows only the rule-based fallback or a local Ollama):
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
| [ASL Citizen](https://www.microsoft.com/en-us/research/project/asl-citizen/) (Microsoft Research) | combined + healthcare model (webcam signers, official signer-independent splits) | Microsoft Research License: **non-commercial research only**, no redistribution |

- **No videos are redistributed.** Videos, landmarks and checkpoints trained on them stay local (`datasets/`, `demo/` and `models/*.pt` are git-ignored). Only code, aggregate results and the two skeleton GIFs in `docs/` (rendered landmark points of a few test clips: no video pixels, no faces) are published.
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
| WLASL-only (benchmark) | ASL Citizen, unseen signers | 855 | 65.7 % | 83.0 % | 0.664 |
| WLASL-only (benchmark) | overall | 948 | 65.2 % | 83.4 % | 0.638 |
| Combined v1 (no background class) | WLASL | 93 | 72.0 % | 90.3 % | 0.677 |
| Combined v1 (no background class) | ASL Citizen, unseen signers | 855 | 94.4 % | 98.9 % | 0.944 |
| Combined v1 (no background class) | overall | 948 | 92.2 % | 98.1 % | 0.892 |
| Combined v2 (+ `_none`) | WLASL | 93 | 73.1 % | 84.9 % | 0.720 |
| Combined v2 (+ `_none`) | ASL Citizen, unseen signers | 855 | 94.4 % | 98.6 % | 0.955 |
| Combined v2 (+ `_none`) | overall | 948 | 92.3 % | 97.3 % | 0.900 |
| **Combined v3 (+ `--robust-framing`, current)** | WLASL | 93 | 71.0 % | 83.9 % | 0.675 |
| **Combined v3 (+ `--robust-framing`, current)** | ASL Citizen, unseen signers | 855 | **94.7 %** | 99.2 % | 0.951 |
| **Combined v3 (+ `--robust-framing`, current)** | overall | 948 | 92.4 % | 97.7 % | 0.895 |

Macro F1 is averaged over the sign classes of each test set. (Earlier versions of this table also
counted `_none`, or classes without test clips, as an extra F1 = 0 class whenever a sign was predicted
as one of them, which understated macro F1 by up to 0.04; top-1/top-5 are unchanged.)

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

## Healthcare use case

**Patient-to-staff communication** for short, common requests: a Deaf patient signs a few words
("HEADACHE MEDICINE", "BATHROOM PLEASE") and staff see the words and a sentence on screen (and
hear it, if speech is on). It is meant for quick everyday needs while a qualified interpreter is
not in the room yet, **not** for medical conversations (see [Limitations & safe use](#limitations--safe-use)).

![Skeleton demo of the healthcare model: HEADACHE MEDICINE, PAIN HELP DOCTOR, BATHROOM PLEASE](docs/patient_demo.gif)

*Skeleton rendering of the landmarks extracted from **unseen ASL Citizen test-split signers**
(never in training; no video pixels, no faces), run through `models/patient.pt` with its tuned
decision rule and offline rule-based grammar. These are the **best 3 of 18** generated sentence
videos (the same seeds as before the PAIN/HURT merge); across all 18, 9 sentences were fully right
and 32 of 42 words were recognised (10 missed, **0 wrong**).*

`models/patient.pt`: 15 classes + `_none`, from 16 ASL Citizen signs with **PAIN and HURT merged
into one class** (`pain`, shown as **PAIN / HURT**; they are near-identical signs in ASL). ASL
Citizen only, official signer-independent splits, same settings as combined v3 (`--robust-framing`):

PAIN / HURT, DOCTOR, NURSE, MEDICINE, HOSPITAL, SICK, HELP, WATER, BATHROOM, YES, NO, PLEASE,
THANKYOU, HEADACHE, BREATHE (DOCTOR and HOSPITAL include both ASL Citizen variants).
EMERGENCY, FEVER, ALLERGY and NAUSEA are not in ASL Citizen.

```bash
python -m scripts.prepare_asl_citizen --out datasets/ASL_CITIZEN_PATIENT --classes pain hurt doctor nurse \
    medicine hospital sick help water bathroom yes no please thankyou headache breathe      # 553 videos, 0.3 GB
python -m data_collection.extract_landmarks --src datasets/ASL_CITIZEN_PATIENT --out datasets/patient_landmarks --workers 4
python -m scripts.make_background --sources datasets/patient_landmarks --out datasets/patient_background \
    --static 0.18 --drift 0.18 --move 0.11      # ~same background share as combined v3
python -m training.train_transformer --data datasets/patient_landmarks datasets/patient_background \
    --out models/patient.pt --reports reports/patient --robust-framing \
    --merge pain=pain+hurt --display "pain=PAIN / HURT"
python -m training.tune_thresholds --model models/patient.pt --reports reports/patient   # validation only
python -m training.evaluate --model models/patient.pt --reports reports/patient          # test, once
```

Data: 259 / 68 / 225 sign clips (train / val / test, ~16 training clips per sign) + 143 / 31 / 118
`_none` clips. Test = ASL Citizen test signers only (never seen in training).

**Decision rule, chosen on the validation split only.** `training/tune_thresholds.py` runs every
validation clip through the live recogniser and tries threshold 0.30-0.95 x margin 0.00-0.80 (step
0.05). It keeps the pairs with ≤ 2 % wrong words on sign clips and ≤ 10 % false positives on
background clips and picks the one with the most exactly-right words (ties: fewer false positives,
then the stricter rule). Chosen: **threshold 0.70, margin 0.60**, stored in the checkpoint.

| Validation (68 sign + 31 background clips) | Live correct | Wrong word | Missed | Background FP |
|---|---|---|---|---|
| default rule 0.80 / 0.30 | 76.5 % | 0 % | 19.1 % | 0 % |
| tuned rule 0.70 / 0.60 | 82.4 % | 0 % | 13.2 % | 3.2 % |

Then one evaluation on the test split (unseen signers), before and after:

| Test (unseen signers) | Before: 16 classes, 0.8 / 0.3 (`models/patient_16.pt`) | After: PAIN / HURT merged, tuned 0.7 / 0.6 |
|---|---|---|
| Sign clips | 225 | 225 |
| Top-1 / top-5 | 88.0 % / 100 % | **94.2 %** / 100 % |
| Macro F1 | 0.882 | **0.949** |
| Signs → correct word (live) | 55.1 % | **78.7 %** |
| Signs → correct word + a repeat or extra word | 2.2 % | 3.6 % (all repeats of the right word) |
| Signs → wrong word (live) | 1.8 % | **0.9 %** |
| Signs → nothing (live) | 40.9 % | 16.9 % |
| Background → any word (live, 118 clips) | 8.5 % | **7.6 %** (slow drift 13.0 %, smooth moves 14.3 %, static / idle 0 %, edge 0 %) |

Per-class F1 (after): HEADACHE, HOSPITAL, **PAIN / HURT**, PLEASE, SICK, THANKYOU, WATER 1.00 ·
BREATHE, HELP, NO 0.96 · YES 0.95 · BATHROOM 0.92 · NURSE 0.88 · DOCTOR 0.81 · MEDICINE 0.80.
Worst confusions: DOCTOR→MEDICINE 5 of 25, DOCTOR→NURSE 2, then single clips (BATHROOM→HELP,
NURSE→NO, YES→BATHROOM, and three signs read as background). Reports: `reports/patient/`
(incl. `thresholds.json` with the whole validation grid); the 16-class model and its reports are
kept as `models/patient_16.pt` and `reports/patient_16/`. Part of the gain comes from the merge
alone (validation accuracy, background clips included: 0.707 with 16 classes → 0.869 merged) and
part from the tuned rule (table above); the test split was evaluated only once, for the final
model and rule.

Sentence videos (unseen signers, test clips only, seeds 0-5, `scripts/make_demo_video --dataset
datasets/ASL_CITIZEN_PATIENT`), before → after:

| Sentence | Fully right, before | Fully right, after |
|---|---|---|
| HEADACHE MEDICINE | 4/6 | 2/6 (seeds 3, 5) |
| PAIN HELP DOCTOR | 0/6 | **3/6** (seeds 0, 1, 3) |
| BATHROOM PLEASE | 4/6 | 4/6 (seeds 1, 3, 4, 5) |
| Words recognised / missed / wrong | 26 / 16 / 0 of 42 | **32 / 10 / 0** of 42 |

PAIN is now recognised in all 6 videos. MEDICINE got worse in these videos: in 3 of them it was
still the top guess but at only 45-58 % (some of the probability goes to background), below the
0.70 threshold, so the model says nothing rather than guess. In one video (seed 2) neither
sign came through: the first segment ran too long and was discarded, the next one was not
confident enough.

Starting from the combined model's weights (`--init models/combined.pt`) was tried for the
16-class model: 85.3 % top-1, 58.7 % live correct, 5.1 % background false positives
(`reports/patient_ft/`), within the noise of 225 test clips, so it was not pursued.

## Privacy

- **On-device.** Camera frames go to MediaPipe on the same machine and are turned into landmarks
  (147 numbers per frame: hand, arm and shoulder points plus the nose position; no face mesh). The model only ever sees
  those landmarks. Frames are not stored; `--debug` saves landmark segments only, and `--save`
  writes video only when you ask for it.
- **Video never has to leave the device.** The API accepts landmarks
  (`POST /translate/landmarks`, T x 147 numbers), so a client can run MediaPipe locally (app or
  browser) and send only landmarks.
- **Offline mode: one switch, nothing leaves the machine.** Set `SIGN_OFFLINE=1` (or pass
  `--offline` to the live apps):
  ```bash
  python -m inference.sentence_detection --model models/patient.pt --offline
  SIGN_OFFLINE=1 SIGN_MODEL_PATH=models/patient.pt streamlit run dashboard/app.py
  SIGN_OFFLINE=1 SIGN_MODEL_PATH=models/patient.pt uvicorn api.server:app --host 127.0.0.1 --port 8000
  ```
  - grammar: rule-based, or Ollama only if `SIGN_LLM_PROVIDER=ollama` and `OLLAMA_URL` points to
    this machine. Cloud LLMs are never called, even if an API key is set;
  - speech: `pyttsx3` only (on-device), no gTTS fallback. The dashboard speaks on the computer it
    runs on instead of sending text to Google, and `POST /speech` returns 503;
  - API: `POST /translate/video` is refused (403), so only landmarks can be sent; `GET /health`
    reports `"offline": true`;
  - dashboard: the live webcam uses no STUN server (WebRTC stays local);
  - the live apps show **OFFLINE MODE** in the overlay, and the dashboard shows it in the sidebar.
- **Without offline mode** the following can leave the device: the recognised words (to a cloud
  LLM, if `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` / `GROQ_API_KEY` is set), the spoken sentence
  (gTTS: always in the dashboard and `POST /speech`, and in the live apps if `pyttsx3` fails), and
  uploaded videos (`POST /translate/video`, deleted right after processing; don't use it for
  patients).
- The API has no authentication and allows any origin (CORS `*`), even in offline mode: run it on
  `127.0.0.1`, or put it behind authentication and TLS before using it on a network.

## Limitations & safe use

- **Small vocabulary**: 16 healthcare signs in 15 classes (PAIN and HURT are one class, so the
  system cannot tell them apart) / 50 signs (combined model). Anything else is at best
  ignored and at worst read as one of the known signs (the background class only covers non-signs).
- **Not a replacement for a qualified interpreter.** Use it for simple requests while an
  interpreter is being arranged, and get one for anything that matters.
- **Never use it for consent, diagnosis, medication decisions or any clinical record.** Confirm
  anything important another way (write it down, point to a picture, yes/no with a nod).
- **Errors are possible:** on unseen signers ~79 % of healthcare signs come out right through
  the live pipeline, ~1 % come out as a different word, ~17 % produce nothing, and ~8 % of
  non-sign movements produce a word. Results were measured on ASL Citizen webcam clips, not in a
  hospital.
- Isolated signs only, not continuous signing or ASL grammar (CSLR, e.g. CTC on How2Sign / PHOENIX);
  no facial expressions yet, which carry meaning in ASL (questions, negation, intensity).
- Trained on ASL only; other sign languages (BSL, ISL, ...) are different languages.

## Roadmap
- More healthcare signs, and more clips per sign (with recordings from Deaf signers); DOCTOR /
  MEDICINE / NURSE are the weakest classes now.
- Authentication for the API.
- Face landmarks for facial grammar; continuous recognition.
- Indian Sign Language (ISL) support via the INCLUDE dataset.
- Export to ONNX / TFLite for mobile; run MediaPipe in the browser and call `/translate/landmarks`.
