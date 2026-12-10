// Browser demo: webcam -> MediaPipe Tasks JS -> features.js (same rules as Python) ->
// onnxruntime-web (models/patient.onnx) -> confirm prompts -> sentence. All in this tab.
import { FilesetResolver, HandLandmarker, PoseLandmarker } from "./node_modules/@mediapipe/tasks-vision/vision_bundle.mjs";
import * as ort from "./node_modules/onnxruntime-web/dist/ort.wasm.min.mjs";
import { ConfirmSession, FpsMeter, NONE_CHOICE, StreamingRecognizer, frameVector, rawToFeatures, ruleBased } from "./features.js";
import { selftestEnabled } from "./selftest.js";

const $ = (id) => document.getElementById(id);
const video = $("video"), canvas = $("overlay"), ctx = canvas.getContext("2d");
const HAND_EDGES = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [0, 17], [17, 18], [18, 19], [19, 20]];

let meta, session, hands, pose, rec, confirm, display, lastTime = -1;
const meter = new FpsMeter();
// Self-test (automated checks with a fake camera only): start at once, answer option 1, collect
// the sentences in window.selftest. Off unless selftest.js allows it (?selftest + loopback host +
// server started with SIGN_WEB_SELFTEST=1); otherwise ignored, nothing shown.
let SELFTEST = false;
const status = (t) => { $("status").textContent = t; };

async function load() {
  SELFTEST = await selftestEnabled(location, fetch);
  if (SELFTEST) window.selftest = { sentences: [], prompts: 0 };
  meta = await (await fetch("models/patient.onnx.json")).json();
  display = (w) => (w ? meta.display[w] ?? w.toUpperCase() : "");
  ort.env.wasm.wasmPaths = new URL("node_modules/onnxruntime-web/dist/", location.href).href;
  ort.env.wasm.numThreads = 1;
  session = await ort.InferenceSession.create("models/patient.onnx", { executionProviders: ["wasm"] });
  const fileset = await FilesetResolver.forVisionTasks("./node_modules/@mediapipe/tasks-vision/wasm");
  const common = { runningMode: "VIDEO" };
  hands = await HandLandmarker.createFromOptions(fileset, { ...common, numHands: 2,
    baseOptions: { modelAssetPath: "models/mediapipe/hand_landmarker.task", delegate: "CPU" },
    minHandDetectionConfidence: 0.5, minHandPresenceConfidence: 0.5, minTrackingConfidence: 0.5 });
  pose = await PoseLandmarker.createFromOptions(fileset, { ...common, numPoses: 1,
    baseOptions: { modelAssetPath: "models/mediapipe/pose_landmarker_lite.task", delegate: "CPU" },
    minPoseDetectionConfidence: 0.5, minTrackingConfidence: 0.5 });
  const cfg = { ...meta.segmentation, confidence_threshold: meta.inference.confidence_threshold ?? 0.8,
                margin: meta.inference.margin ?? 0.3 };
  rec = new StreamingRecognizer(predict, cfg);
  confirm = new ConfirmSession(meta.confirm_lower_bound ?? 0.65, cfg);
  $("info").textContent = `${meta.classes.length - 1} signs · threshold ${cfg.confidence_threshold} · margin ${cfg.margin}` +
    ` · model ${meta.source_checkpoint} (ONNX, WebAssembly)`;
  $("start").disabled = false;
  status("Ready. Press Start camera.");
  if (SELFTEST) await start();
}

async function predict(seg) {
  const f = rawToFeatures(seg, meta.features.seq_len, meta.features.drop_offscreen_arms);
  if (!f) return [];
  const out = await session.run({ features: new ort.Tensor("float32", f, [1, meta.features.seq_len, meta.feature_dim]) });
  const p = Array.from(out.probs.data);
  return p.map((v, i) => [meta.classes[i], v]).sort((a, b) => b[1] - a[1]).slice(0, 4);
}

async function start() {
  const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 }, audio: false });
  video.srcObject = stream;
  await video.play();
  canvas.width = video.videoWidth; canvas.height = video.videoHeight;
  $("start").disabled = true;
  status("Camera on (frames stay in this tab).");
  requestAnimationFrame(loop);
}

async function loop() {
  if (video.currentTime !== lastTime) {
    lastTime = video.currentTime;
    const ts = performance.now();
    const pr = pose.detectForVideo(video, ts), hr = hands.detectForVideo(video, ts);
    const vec = frameVector(pr, hr);
    rec.fps = meter.tick(ts / 1000);
    for (const ev of await rec.push(vec)) handle(ev);
    if ($("confirm").checked && confirm.confirmed.length && !confirm.pending.length && rec.sentencePause()) finish(confirm.takeSentence());
    draw(pr, hr);
    render();
  }
  requestAnimationFrame(loop);
}

function handle(ev) {
  if ($("confirm").checked) {
    if (ev.kind === "word" || ev.kind === "rejected") {
      rec.words = [];
      if (confirm.offer(ev.topK) && SELFTEST) { window.selftest.prompts++; confirm.answer(1); }
    }
    return;
  }
  if (ev.kind === "sentence_end" && ev.words.length) finish(ev.words);
}

function finish(words) {
  const sentence = ruleBased(words.map((w) => w.toUpperCase()));
  $("sentence").textContent = sentence;
  if (SELFTEST) window.selftest.sentences.push(sentence);
  if ($("speak").checked) say(sentence);
}

function say(text) {  // on-device voices only: some browser voices send the text to a server
  const voice = speechSynthesis.getVoices().find((v) => v.localService && v.lang.startsWith("en"));
  if (!voice) { status("No on-device voice available: not speaking."); return; }
  const u = new SpeechSynthesisUtterance(text);
  u.voice = voice;
  speechSynthesis.speak(u);
}

function answer(choice) {
  confirm.answer(choice);
  render();
}

let shownPrompt = null;
function render() {
  const words = $("confirm").checked ? confirm.confirmed : rec.words;
  $("gloss").textContent = words.map(display).join(" · ");
  const p = $("confirm").checked ? confirm.current : null;
  $("prompt").hidden = !p;
  if (!p || p.id === shownPrompt) return;
  shownPrompt = p.id;
  $("question").textContent = (p.kind === "did_you_mean" ? `Did you mean ${display(p.options[0][0])}?`
    : `You signed ${display(p.options[0][0])}. Correct?`) + (confirm.pending.length > 1 ? ` (+${confirm.pending.length - 1} more)` : "");
  const box = $("options");
  box.replaceChildren();
  p.options.forEach(([label, prob], i) => {
    const b = document.createElement("button");
    b.textContent = `${i + 1} · ${display(label)}   (${Math.round(prob * 100)}%)`;
    if (i === 0) b.className = "primary";
    b.onclick = () => answer(i + 1);
    box.append(b);
  });
  const none = document.createElement("button");
  none.textContent = "✗ None of these";
  none.onclick = () => answer(NONE_CHOICE);
  box.append(none);
  box.firstChild.focus();
}

function draw(pr, hr) {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.lineWidth = 3;
  for (const lm of hr.landmarks || []) {
    ctx.strokeStyle = "#ffd000";
    for (const [a, b] of HAND_EDGES) {
      ctx.beginPath();
      ctx.moveTo(lm[a].x * canvas.width, lm[a].y * canvas.height);
      ctx.lineTo(lm[b].x * canvas.width, lm[b].y * canvas.height);
      ctx.stroke();
    }
  }
  const p = pr.landmarks?.[0];
  if (p) {
    ctx.strokeStyle = "#7cff7c";
    for (const [a, b] of [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16]]) {
      ctx.beginPath();
      ctx.moveTo(p[a].x * canvas.width, p[a].y * canvas.height);
      ctx.lineTo(p[b].x * canvas.width, p[b].y * canvas.height);
      ctx.stroke();
    }
  }
}

document.addEventListener("keydown", (e) => {
  if (!confirm?.current) return;
  const k = { 1: 1, 2: 2, 3: 3, 0: NONE_CHOICE, n: NONE_CHOICE, N: NONE_CHOICE }[e.key];
  if (k !== undefined) { e.preventDefault(); answer(k); }
});
$("start").onclick = () => start().catch((e) => status(`Camera error: ${e.message}`));
$("confirm").onchange = () => { confirm.clear(); rec.words = []; render(); };
load().catch((e) => status(`Could not load: ${e.message}. Run \`make web\` (it exports the model and installs the libraries).`));
