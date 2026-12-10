#  AI Sign Language Translator

[![tests](https://github.com/SanviShan25/AI_SIGN_LANGUAGE_TRANSLATOR/actions/workflows/tests.yml/badge.svg)](https://github.com/SanviShan25/AI_SIGN_LANGUAGE_TRANSLATOR/actions/workflows/tests.yml)

**Deaf patients and hospital staff often have no shared language until an interpreter arrives.**
This prototype recognises 16 ASL healthcare signs (PAIN / HURT, DOCTOR, MEDICINE, BATHROOM, ...) from
an ordinary webcam and shows staff the words and a short English sentence, optionally spoken.
On signers it never saw (ASL Citizen test split): **94.2 %** top-1 · **78.7 %** of signs give the right
word live · **0.9 %** give a wrong word · **offline mode** keeps everything on the device.
For simple requests only, not a replacement for a qualified interpreter ([Limitations](#limitations--safe-use)).

![Skeleton demo of the healthcare model: HEADACHE MEDICINE, PAIN HELP DOCTOR, BATHROOM PLEASE](docs/patient_demo.gif)

*Skeleton rendering of the landmarks extracted from **unseen ASL Citizen test-split signers**
(never in training), not a webcam recording of me: no video pixels and no faces, only the
MediaPipe hand/arm points (the circle marks the head). Run through `models/patient.pt` with
offline rule-based grammar. These are the **best 3 of 18** generated sentence videos; across all 18, 9 sentences were
fully right and 32 of 42 words were recognised (10 missed, **0 wrong**).*

## How it works

```mermaid
flowchart LR
    A["Webcam or video"] --> B["MediaPipe landmarks<br/>147 numbers per frame"]
    B --> C["Segmentation<br/>one sign = one segment"]
    C --> D["Transformer<br/>classifier"]
    D --> E{"Threshold + margin<br/>tuned on validation"}
    E -- "accepted" --> F["Grammar<br/>rule-based or LLM"]
    E -- "unsure / background" --> X["nothing shown"]
    F --> G["Text on screen<br/>+ speech"]
```

Code map, data flow and how to reproduce every number below: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Key engineering decisions

- **Landmarks, not pixels:** the model sees 147 hand/arm/shoulder numbers per frame, so it is small, runs on a CPU and needs no stored video.
- **Signer-independent splits:** ASL Citizen's official splits, so every test number is on people the model never saw in training.
- **`_none` background class:** idle hands, fidgeting and generic movements are learned as "not a sign" and never shown as a word.
- **Thresholds tuned on validation only:** confidence 0.70 / margin 0.60 picked under ≤ 2 % wrong words and ≤ 10 % false positives; the test split was evaluated once.
- **PAIN / HURT merged:** two near-identical ASL signs became one class instead of a coin flip that the decision rule kept rejecting.
- **Offline mode:** one switch (`SIGN_OFFLINE=1` / `--offline`) turns off cloud LLMs, online speech and video upload.
- **Skeleton-only demos:** published GIFs show landmarks on a dark background; the source videos (real faces, non-redistributable dataset) stay local.

## Healthcare use case

**Patient-to-staff communication** for short, common requests: a Deaf patient signs a few words
("HEADACHE MEDICINE", "BATHROOM PLEASE") and staff see the words and a sentence on screen (and
hear it, if speech is on). It is meant for quick everyday needs while a qualified interpreter is
not in the room yet, **not** for medical conversations.

```bash
make patient          # = python -m inference.sentence_detection --model models/patient.pt --offline
SIGN_OFFLINE=1 streamlit run dashboard/app.py     # dashboard; the model dropdown defaults to "patient"
```

`models/patient.pt`: 15 classes + `_none`, from 16 ASL Citizen signs with **PAIN and HURT merged
into one class** (`pain`, shown as **PAIN / HURT**). ASL Citizen only, official signer-independent
splits, `--robust-framing` (same settings as the general model):

PAIN / HURT, DOCTOR, NURSE, MEDICINE, HOSPITAL, SICK, HELP, WATER, BATHROOM, YES, NO, PLEASE,
THANKYOU, HEADACHE, BREATHE (DOCTOR and HOSPITAL include both ASL Citizen variants).
EMERGENCY, FEVER, ALLERGY and NAUSEA are not in ASL Citizen.

Data: 259 / 68 / 225 sign clips (train / val / test, ~16 training clips per sign) + 143 / 31 / 118
`_none` clips. Test = ASL Citizen test signers only.

**Decision rule, chosen on the validation split only** (`training/tune_thresholds.py`): every
validation clip is run through the live recogniser for threshold 0.30-0.95 x margin 0.00-0.80
(step 0.05); among the pairs with ≤ 2 % wrong words on sign clips and ≤ 10 % false positives on
background clips, the one with the most exactly-right words wins (ties: fewer false positives,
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
(incl. `thresholds.json` with the whole validation grid); the 16-class model's reports are in
`reports/patient_16/`. Part of the gain comes from the merge alone (validation accuracy,
background clips included: 0.707 with 16 classes → 0.869 merged) and part from the tuned rule
(table above).

Sentence videos (unseen signers, test clips only, seeds 0-5, see [Demo videos](#demo-videos-no-webcam-needed)), before → after:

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

## Privacy

- **On-device.** Camera frames go to MediaPipe on the same machine and are turned into landmarks
  (147 numbers per frame: hand, arm and shoulder points plus the nose position; no face mesh). The
  model only ever sees those landmarks. Frames are not stored; `--debug` saves landmark segments
  only, and `--save` writes video only when you ask for it.
- **Video never has to leave the device.** The API accepts landmarks
  (`POST /translate/landmarks`, T x 147 numbers), so a client can run MediaPipe locally (app or
  browser) and send only landmarks.
- **Offline mode: one switch, nothing leaves the machine.** Set `SIGN_OFFLINE=1` (or pass
  `--offline` to the live apps):
  ```bash
  python -m inference.sentence_detection --model models/patient.pt --offline
  SIGN_OFFLINE=1 streamlit run dashboard/app.py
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
  system cannot tell them apart) / 50 signs (general model). Anything else is at best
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

## Quick start

```bash
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
python -m scripts.download_models    # MediaPipe model files (Tasks API, mediapipe >= 0.10.30)
python test_mediapipe.py             # check webcam + hand tracking
pytest -q                            # unit tests (no data, models or webcam needed)
make smoke                           # whole train → eval pipeline on synthetic data (no videos needed)
```

The trained checkpoints are not in the repo (they are trained on licensed data); see
[Datasets & licenses](#datasets--licenses) and the commands in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

### Get data (pick one or more)

**A. WLASL**: put videos as `datasets/WLASL/dataset/SL/<word>/<id>.mp4`
(from the Kaggle "WLASL processed" download this is done with symlinks, no copy), then:
```bash
python -m scripts.prepare_wlasl --src ~/.cache/kagglehub/datasets/risangbaskoro/wlasl-processed/versions/5
python -m data_collection.extract_landmarks --max-classes 50 --workers 4   # → datasets/landmarks/
```

**B. ASL Citizen**: `python -m scripts.prepare_asl_citizen` downloads only the classes you use
(commands for the general and the healthcare model in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)).

**C. Your own signs**:
```bash
python -m data_collection.record_signs --signs hello thanks yes no please sorry help --per-sign 30
```
Clips go to `datasets/own_landmarks/<sign>/` (separate from WLASL, so the benchmark stays clean).
Record with different lighting, distance, clothes and both hands. 30+ clips per sign.

### Train and evaluate
```bash
python -m training.train_transformer   # WLASL only → models/sign_transformer.pt
python -m training.evaluate            # → reports/metrics.json, confusion_matrix.png, ...
```
`--data A B C` trains on several folders (same class name = one class); `--robust-framing` (for
webcam models) trains with simulated tight framing (idle hand out of view, hands below the
shoulders cut off, arm points missing); `--merge NEW=A+B` / `--display CLASS=LABEL` merge classes
and set their on-screen label. `training.tune_thresholds` picks a model's decision rule on its
validation split and stores it in the checkpoint.

### Run it
```bash
make patient                                # healthcare model, offline mode
python -m inference.realtime_detection      # word level
python -m inference.sentence_detection      # words → sentence → speech
streamlit run dashboard/app.py              # web dashboard (model dropdown: patient / combined / benchmark)
uvicorn api.server:app --port 8000          # REST API → http://localhost:8000/docs
```
The live apps load `models/sign_transformer.pt` unless you pass `--model models/patient.pt` (or
`combined.pt`); the API uses `SIGN_MODEL_PATH=models/patient.pt` (absolute or relative to the
project root), which the dashboard also adds to its dropdown.

**Camera framing matters.** The training videos show the upper body down to about the waist
(shoulders at ~50-75 % of the image height, the resting hand visible). Sit back or lower/tilt the
camera so your chest and resting hands are in view; the live apps show an orange hint when the
view is too tight. The segmentation follows the measured camera frame rate, so 15 fps works too.

**How to sign for the live app:** sign a word, then hold your hands still for ~0.4 s or drop them
out of view, sign the next word. Keep hands down or resting ~1.5 s (or press ENTER) to finish the
sentence. Resting hands (desk, near the face) are ignored.

Live options: `--threshold` / `--margin` accept a word only if top-1 >= threshold and top-1 minus
top-2 >= margin. Default: the values stored in the checkpoint (`models/patient.pt`: 0.7 / 0.6),
else 0.8 / 0.3; the flags override them, and the dashboard has sliders. `--offline`: see
[Privacy](#privacy). `--debug [DIR]` saves every segment (raw landmarks `.npy` + `.json` with
kind, reason, top-3, fps) to `debug_segments/` (git-ignored), including discarded ones.
Segmentation settings (stillness 0.4 s, minimum hand travel, max length) are in `InferenceConfig`
in `core/config.py`.

**LLM grammar (optional).** Works offline with a rule-based fallback. For proper grammar set
`ANTHROPIC_API_KEY` (or `OPENAI_API_KEY` / `GROQ_API_KEY`), or `SIGN_LLM_PROVIDER=ollama` for a
free local model (`ollama run llama3.1`). With `SIGN_OFFLINE=1` only the rule-based fallback or
a local Ollama is used.

**Docker:**
```bash
docker build -t sign-translator .
docker run -p 8000:8000 -v $PWD/models:/app/models sign-translator
```

## General model: 50 everyday signs

![Skeleton demo: three ASL sentences recognised word by word](docs/demo.gif)

*Skeleton rendering of the landmarks extracted from **unseen ASL Citizen test-split signers**
(never in training), not a webcam recording of me: no video pixels and no faces. Clips of three
signers joined into sentences ("YES GO", "WHO HELP", "MOTHER DEAF") and run through
`models/combined.pt` with offline rule-based grammar. These are the **best 3 of 18** generated
sentence videos; across all 18, 13 sentences were fully right and 31 of 36 words were recognised
(4 missed, 1 wrong).*

Numbers from `python -m training.evaluate` on the held-out test split (never trained on).

**WLASL only** (benchmark: no own recordings mixed in)

| Dataset | Classes | Clips (train/val/test) | Test top-1 | Test top-5 | Macro F1 |
|---|---|---|---|---|---|
| WLASL, 50 classes with most videos | 50 | 614 (429/92/93) | 60.2 % | 87.1 % | 0.547 |

Default config (d_model 192, 4 layers, 1.3 M params), best val acc 81.5 % (epoch 100).
Only ~2 test clips per class, so expect a few points of noise.

**Combined model: WLASL + ASL Citizen** (`models/combined.pt`)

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

**Live behaviour** (each held-out clip fed through the real streaming recogniser; background =
351 held-out `_none` clips built only from test videos / test signers):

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
real webcam footage: record some with `record_background` for a realistic estimate.

## Demo videos (no webcam needed)

Both live apps take a video file instead of the camera. It is processed exactly like the webcam
stream (same recogniser, overlay, LLM and speech) at the video's own frame rate:
```bash
python -m inference.sentence_detection --model models/patient.pt --video demo/patient/reel.mp4 --loop --offline
```
`--loop` replays the video; `--save out.mp4` writes the annotated frames (H.264 if ffmpeg is installed);
`--gif docs/x.gif` also makes a GIF (ffmpeg, shrunk until < 5 MB); `--no-window` processes a
video as fast as possible without a window; `--mirror` / `--no-mirror` (default: mirror only the webcam);
`--skeleton` draws only the landmarks on a dark background (no video pixels, no faces): use it for
anything you share.

Sentence videos come from ASL Citizen **test-split** clips (signers not in train/val, so never seen
in training), joined with ~1 s of hands-down idle frames between signs; one signer per sentence
when someone signed every word, and a `.json` next to each video lists clips, signer and timings:
```bash
python -m scripts.make_demo_video --words mother deaf / who help / yes go     # -> demo/*.mp4 + .json
python -m scripts.make_demo_video --dataset datasets/ASL_CITIZEN_PATIENT --out demo/patient \
    --words headache medicine / pain help doctor / bathroom please --seed 5
```
`demo/` is git-ignored: the videos show real signers' faces and ASL Citizen may not be
redistributed, so only skeleton renderings go into `docs/`. The exact commands behind both GIFs are
in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#reproducing-the-numbers).

## Datasets & licenses

| Dataset | Used for | License / terms |
|---|---|---|
| [WLASL](https://dxli94.github.io/WLASL/) (Kaggle "WLASL processed") | benchmark + general model | Computational Use of Data Agreement (C-UDA): academic, non-commercial use |
| [ASL Citizen](https://www.microsoft.com/en-us/research/project/asl-citizen/) (Microsoft Research) | general + healthcare model (webcam signers, official signer-independent splits) | Microsoft Research License: **non-commercial research only**, no redistribution |

- **No videos are redistributed.** Videos, landmarks and checkpoints trained on them stay local (`datasets/`, `demo/` and `models/*.pt` are git-ignored). Only code, aggregate results and the two skeleton GIFs in `docs/` (rendered landmark points of a few test clips: no video pixels, no faces) are published.
- ASL Citizen is fetched with `python -m scripts.prepare_asl_citizen`, which downloads only the videos of the classes you use (not the 46 GB archive). Commercial use requires contacting Microsoft (ASL_Citizen@microsoft.com).
- If you publish results, cite *ASL Citizen: A Community-Sourced Dataset for Advancing Isolated Sign Language Recognition* (Desai et al., 2023) and *Word-level Deep Sign Language Recognition from Video* (Li et al., 2020, WLASL).

## Roadmap
- More healthcare signs, and more clips per sign (with recordings from Deaf signers); DOCTOR /
  MEDICINE / NURSE are the weakest classes now.
- Authentication for the API.
- Face landmarks for facial grammar; continuous recognition.
- Indian Sign Language (ISL) support via the INCLUDE dataset.
- Export to ONNX / TFLite for mobile; run MediaPipe in the browser and call `/translate/landmarks`.
