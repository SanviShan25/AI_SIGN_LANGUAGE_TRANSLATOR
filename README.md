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
    E -- "accepted or<br/>'did you mean'" --> P["Patient confirms (confirm mode)<br/>top-3 + none of these"]
    E -- "background / too unsure" --> X["nothing shown"]
    P --> F["Grammar<br/>rule-based or LLM"]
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

### Confirm mode: the patient confirms every word

A wrong word in a hospital is worse than no word, so by default (for `models/patient.pt`) nothing
goes into the sentence until the **patient confirms it**. After each sign, the top-3 signs are
shown as big numbered buttons (keys **1 / 2 / 3**) plus **"None of these"** (key **0** / **N**):

- **"You signed PAIN / HURT. Correct?"** when the decision rule accepted the sign;
- **"Did you mean DOCTOR?"** when it was not sure enough (top guess between a lower bound of
  **0.65** and the 0.70 threshold) instead of silently dropping it;
- nothing when the top guess is the background class or below 0.65.

Only confirmed words go into the sentence that staff see. Both live apps have it
(`make patient`; `--no-confirm` turns it off, `--lower-bound` changes the bound), and so do the
dashboard (sidebar toggle) and the browser demo. Every answer can be logged to
`logs/confirmations.jsonl` (git-ignored; model labels, probabilities and the choice only, never
video or landmarks); `python -m scripts.confirm_stats` summarises it, so accuracy with
confirmation can be measured in real use.

**Simulated on the test split** (`training/simulate_confirm.py`; unseen signers, assuming the
patient picks the right sign when it is among the 3 options and "none of these" otherwise; the
lower bound was chosen on the validation split, max correct with ≤ 10 % of background clips
asking a question):

| Test (225 sign + 118 background clips) | Without confirm | Confirm only | Confirm + "Did you mean" |
|---|---|---|---|
| Signs → correct word in the sentence | 78.7 % | 83.1 % | **85.8 %** |
| Signs → wrong word in the sentence | 0.9 % | 0 % | **0 %** (only confirmed words) |
| Signs with no question asked | | 16.9 % | 13.8 % |
| Taps per sign (extra taps beyond one) | 0 | 0.87 (0.04) | **0.91 (0.05)** |
| Background clips that ask a question | 7.6 % show a word | 7.6 % | 9.3 % |

The right sign was option 1 in 98.5 % of the questions, option 2 or 3 in 1 %. Confirming
removes wrong words (under the assumption above) and also keeps signs that the plain pipeline
got only partly right (the right word plus a repeat or an extra word, or the right sign as the
second or third guess); "Did you mean" adds 2.7 points for 0.04 more taps per sign. A lower bound of
0.30 would reach 97 % on validation, but a quarter of the background clips would then ask a
question, so it was not chosen. This is a simulation, not a study with patients.

### Staff side: the "Patient conversation" page

`streamlit run dashboard/app.py` (with `SIGN_OFFLINE=1` for offline mode) opens on a page for a
patient and a member of staff at one screen:

- **"PATIENT SAYS"** card: the patient's last sentence in very large white-on-black text, with
  the signed words underneath; the patient signs on the webcam (or a recorded clip is uploaded)
  and confirms each sign with the big buttons;
- **"STAFF SAYS"** card: the staff reply in very large black-on-white text, typed in a reply box
  or picked from quick replies (**Yes**, **No**, **Wait please**, **Interpreter is coming**,
  **Point to where it hurts**);
- a **Yes / No board** (👍 ✓ YES / 👎 ✗ NO) the patient can tap or point to when signing fails;
- the **conversation history**, kept in the browser session only (never written to disk), with
  a **Clear conversation** button.

Accessibility: who is speaking is written out ("Patient says" / "Staff says"), not shown by
colour alone; large buttons with a visible keyboard focus ring; the cards are ARIA live regions
for screen readers. It works in offline mode (no cloud LLM, no online speech, no STUN server).

## Performance

`python -m scripts.benchmark` on a **MacBook Air (Apple M4, 16 GB), macOS 27.2.1**, Python
3.12, PyTorch 2.15, ONNX Runtime 1.32 (full results: `reports/benchmark/`):

| Measure | Result |
|---|---|
| MediaPipe landmarks (hands + pose, CPU) | 40.0 ms/frame median (p95 72.8) |
| Preprocessing (features) | 0.32 ms per sign |
| Model, PyTorch CPU / PyTorch MPS | 1.66 / 4.44 ms per sign |
| Model, ONNX fp32 / ONNX int8 (CPU) | 2.88 / 2.25 ms per sign |
| End of sign → word on screen (demo video, MPS) | 139 ms median (p95 446), of which compute 54 ms |
| Model size: `.pt` / `.onnx` / int8 `.onnx` | 5.19 / 5.23 / **1.47 MB** |
| Parameters | 1.29 M |
| Peak RAM, whole live pipeline, PyTorch CPU | 1087 MB |
| Peak RAM, whole live pipeline, ONNX int8 (no PyTorch loaded) | 943 MB |

- **The bottleneck is MediaPipe, not the model:** the classifier takes 2-4 ms per sign, while
  landmarks take 20-40 ms per frame (the Python Tasks API has no GPU delegate on macOS). On the
  GPU (MPS) this small model is slower than on the CPU, because of the launch overhead.
- **Latency** is measured from the end of each sign clip in the demo reel to the frame where
  the word appears, plus the compute time spent on that frame. Most of it is the segmentation
  rule waiting to be sure the sign has ended (hands still 0.4 s or out of view), not computation.
- **Timings depend on what else is running.** This run had other apps busy in the background;
  an earlier run on a quieter machine gave 18.9 ms/frame for MediaPipe, ~1 ms per sign for the
  model and 94 ms median end-to-end. Peak RAM varies by ~100 MB between runs (median of 3).
- **ONNX parity on the test split** (unseen signers; must match PyTorch within 0.5 points):

  | Backend | Top-1 | Live correct | Wrong word | Background FP |
  |---|---|---|---|---|
  | PyTorch (`patient.pt`) | 94.2 % | 78.7 % | 0.9 % | 7.6 % |
  | ONNX fp32 | 94.2 % | 78.7 % | 0.9 % | 7.6 % |
  | ONNX int8 | 94.7 % | 78.7 % | 0.9 % | 7.6 % |

  fp32 gives identical results; int8 gets one more test clip right (+0.44 points, within the
  tolerance) and the same live numbers. Export: `make onnx` (`models/patient.onnx`,
  `models/patient.int8.onnx` and `models/patient.onnx.json` with classes, labels and the tuned
  rule; all git-ignored). The apps take an `.onnx` path in `--model` too.

## Browser demo (local only)

`web/` runs the whole pipeline **in the browser tab**: MediaPipe Tasks JS for landmarks,
onnxruntime-web (WebAssembly) for `models/patient.onnx`, the same segmentation, decision rule
and confirm mode, rule-based grammar and the browser's on-device voices. There is no server-side
processing and no upload: the page's Content-Security-Policy only allows connections back to
the local server, which hands out static files only.

```bash
make web        # npm install (first time), exports the ONNX model if missing, serves http://127.0.0.1:8080
```

The preprocessing is a JavaScript port of `core/preprocessing.py` (`web/features.js`);
`tests/test_web_parity.py` checks with Node that it gives the same features, segmentation
events and model outputs as Python on saved landmark clips (skipped when `node` is not installed).
Tested in headless Chrome with a demo video as a fake camera: the three healthcare sentences
came out right through the confirm prompts. Not benchmarked for speed. That test uses a
self-test mode (starts at once, picks option 1 for every prompt), which only switches on when
the page is opened from localhost with `?selftest` **and** the server was started with
`SIGN_WEB_SELFTEST=1` by the test runner; otherwise `?selftest` is ignored (`web/selftest.js`,
`tests/test_selftest_gate.py`).

> **Not for publishing yet. Do NOT commit the .onnx file: the weights are trained on ASL
> Citizen data and the license must be checked before sharing them.** `models/*.onnx` is in
> `.gitignore`, and `scripts/serve_web.py` only listens on localhost (127.0.0.1 / ::1) and only
> serves the page, the JS libraries, `patient.onnx` and the MediaPipe model files.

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
- **Confirmation log:** confirm mode appends to `logs/confirmations.jsonl` on this machine
  (sign labels, probabilities and the choice; no video or landmarks). The confirmed words are in
  it, so treat the file as patient data; turn it off with `--no-log` or the dashboard toggle. The dashboard conversation history is kept in the browser
  session only.
- **Browser demo** (`make web`): MediaPipe and the model run in the tab; nothing is uploaded.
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
  non-sign movements produce a word. Confirm mode (on by default) lets the patient catch these:
  ~86 % right in simulation, but only if the patient checks each word, and ~9 % of non-sign
  movements still ask a question. Results were measured on ASL Citizen webcam clips, not in a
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
make patient                                # healthcare model, offline mode, confirm mode
make web                                    # browser demo on http://127.0.0.1:8080 (local only)
make benchmark                              # speed / size / RAM / ONNX parity -> reports/benchmark/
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
- A mobile / tablet app (TFLite or ONNX on-device); share the browser demo once the ASL Citizen licence allows it.
