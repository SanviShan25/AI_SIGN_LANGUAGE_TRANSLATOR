// Browser port of the Python pipeline, kept line-for-line close to it so both give the same
// result (tests/test_web_parity.py runs both on the same landmarks):
//   core/config.py         layout (147 numbers per frame)
//   core/landmarks.py      putHand: hand -> LEFT/RIGHT slot by nearest pose wrist
//   core/preprocessing.py  rawToFeatures
//   core/motion.py         bodyScale, frameMotion, handTravel
//   core/recognizer.py     decide, StreamingRecognizer
//   core/confirm.py        promptKind, signOptions, ConfirmSession
//   llm_layer/grammar_correction.py  ruleBased (offline grammar fallback)
// No DOM and no network: runs in the browser and in Node.

export const HAND_POINTS = 21;
export const POSE_IDS = [0, 11, 12, 13, 14, 15, 16];
export const N_POSE = POSE_IDS.length;
export const LEFT = [0, 63];
export const RIGHT = [63, 126];
export const POSE = [126, 147];
export const RAW_DIM = 147;
export const FEATURE_DIM = 275;
export const BACKGROUND_LABEL = "_none";
const ARM_POSE = [3, 4, 5, 6];
const REFERENCE_FPS = 30.0;

const anyNonZero = (a, s = 0, e = a.length) => { for (let i = s; i < e; i++) if (a[i] !== 0) return true; return false; };
const hypot2 = (dx, dy) => Math.sqrt(dx * dx + dy * dy);
const hasHand = (v) => anyNonZero(v, ...LEFT) || anyNonZero(v, ...RIGHT);

/** Python's round(): halves go to the even neighbour. */
export function pyRound(x) {
  const f = Math.floor(x), d = x - f;
  if (Math.abs(d - 0.5) < 1e-12) return f % 2 === 0 ? f : f + 1;
  return Math.round(x);
}

function median(xs) {
  const s = [...xs].sort((a, b) => a - b), n = s.length;
  return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
}

// ------------------------------------------------------------ landmarks.py
/** Mirrors LandmarkExtractor._put_hand: arr = 63 numbers, label = "Left" / "Right". */
export function putHand(vec, label, arr) {
  if (isDuplicate(vec, arr)) return;
  const wrists = poseWrists(vec);
  let slot;
  if (wrists === null) {
    slot = label.toLowerCase().startsWith("left") ? LEFT : RIGHT;
    if (anyNonZero(vec, ...slot)) slot = other(slot);
  } else {
    const d = wristDists(arr, wrists);
    slot = d[0] <= d[1] ? LEFT : RIGHT;
    if (anyNonZero(vec, ...slot)) {
      const old = vec.slice(slot[0], slot[1]);
      const od = wristDists(old, wrists);
      const [i, j] = slot === LEFT ? [0, 1] : [1, 0];
      if (d[i] + od[j] < od[i] + d[j]) vec.set(old, other(slot)[0]);
      else slot = other(slot);
    }
  }
  vec.set(arr, slot[0]);
}

function isDuplicate(vec, arr) {
  for (const sl of [LEFT, RIGHT]) {
    if (!anyNonZero(vec, ...sl)) continue;
    const o = sl[0];
    const size = Math.max(hypot2(vec[o + 27] - vec[o], vec[o + 28] - vec[o + 1]), 1e-3);
    let mean = 0;
    for (let p = 0; p < HAND_POINTS; p++) mean += hypot2(arr[3 * p] - vec[o + 3 * p], arr[3 * p + 1] - vec[o + 3 * p + 1]);
    if (mean / HAND_POINTS < 0.3 * size) return true;
  }
  return false;
}

const other = (slot) => (slot === LEFT ? RIGHT : LEFT);

function poseWrists(vec) {
  if (!anyNonZero(vec, ...POSE)) return null;
  const p = POSE[0];
  return [[vec[p + 15], vec[p + 16]], [vec[p + 18], vec[p + 19]]];
}

function wristDists(hand, wrists) {
  return [hypot2(hand[0] - wrists[0][0], hand[1] - wrists[0][1]), hypot2(hand[0] - wrists[1][0], hand[1] - wrists[1][1])];
}

/** One frame from MediaPipe Tasks JS results -> Float32Array(147), like LandmarkExtractor.process. */
export function frameVector(poseResult, handResult) {
  const vec = new Float32Array(RAW_DIM);
  const pose = poseResult?.landmarks?.[0];
  if (pose) POSE_IDS.forEach((id, k) => vec.set([pose[id].x, pose[id].y, pose[id].z], POSE[0] + 3 * k));
  (handResult?.landmarks || []).forEach((lm, i) => {
    const arr = new Float32Array(lm.flatMap((p) => [p.x, p.y, p.z]));
    putHand(vec, handResult.handedness[i][0].categoryName, arr);
  });
  return vec;
}

// -------------------------------------------------------- preprocessing.py
function dropOffscreenArms(raw) {
  return raw.map((f) => {
    const out = Float32Array.from(f);
    for (const k of ARM_POSE) {
      const o = POSE[0] + 3 * k, x = out[o], y = out[o + 1];
      if (x < 0 || x > 1 || y < 0 || y > 1) out[o] = out[o + 1] = out[o + 2] = 0;
    }
    return out;
  });
}

function trim(raw) {
  const idx = raw.map((f, i) => (hasHand(f) ? i : -1)).filter((i) => i >= 0);
  return idx.length ? raw.slice(idx[0], idx[idx.length - 1] + 1) : [];
}

function bodyFrame(raw) {
  const p = POSE[0];
  const centre = [0, 0, 0];
  let scale = 0, n = 0;
  for (const f of raw) {
    const ls = [f[p + 3], f[p + 4], f[p + 5]], rs = [f[p + 6], f[p + 7], f[p + 8]];
    if (!(ls.some((v) => v !== 0) && rs.some((v) => v !== 0))) continue;
    for (let d = 0; d < 3; d++) centre[d] += (ls[d] + rs[d]) / 2;
    scale += hypot2(ls[0] - rs[0], ls[1] - rs[1]);
    n++;
  }
  if (n > 0) {
    for (let d = 0; d < 3; d++) centre[d] /= n;
    scale /= n;
  } else {
    const pts = [];
    for (const f of raw) for (let q = 0; q < 2 * HAND_POINTS; q++) {
      const pt = [f[3 * q], f[3 * q + 1], f[3 * q + 2]];
      if (pt.some((v) => v !== 0)) pts.push(pt);
    }
    if (!pts.length) return [[0, 0, 0], 1.0];
    for (const pt of pts) for (let d = 0; d < 3; d++) centre[d] += pt[d];
    for (let d = 0; d < 3; d++) centre[d] /= pts.length;
    const xs = pts.map((q) => q[0]), ys = pts.map((q) => q[1]);
    scale = Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys)) * 2;
  }
  centre[2] = 0;
  return [centre, Math.max(scale, 1e-3)];
}

function handShape(f, sl, out, at) {
  const o = sl[0];
  if (!anyNonZero(f, o, o + 63)) return; // stays zero
  const wx = f[o], wy = f[o + 1], wz = f[o + 2];
  const size = Math.max(hypot2(f[o + 27] - wx, f[o + 28] - wy), 1e-3);
  for (let q = 0; q < HAND_POINTS; q++) {
    out[at + 3 * q] = (f[o + 3 * q] - wx) / size;
    out[at + 3 * q + 1] = (f[o + 3 * q + 1] - wy) / size;
    out[at + 3 * q + 2] = (f[o + 3 * q + 2] - wz) / size;
  }
}

function resample(seq, length) {
  const t = seq.length;
  if (t === length) return seq;
  if (t === 1) return Array.from({ length }, () => seq[0]);
  const out = [];
  for (let i = 0; i < length; i++) {
    const src = (i * (t - 1)) / (length - 1);
    const lo = Math.floor(src), hi = Math.min(lo + 1, t - 1), w = src - lo;
    const row = new Float32Array(seq[0].length);
    for (let k = 0; k < row.length; k++) row[k] = (1 - w) * seq[lo][k] + w * seq[hi][k];
    out.push(row);
  }
  return out;
}

/** raw: array of 147-number frames -> Float32Array(seqLen * 275), or null if no hand frames. */
export function rawToFeatures(raw, seqLen, dropOffscreen = false) {
  let r = raw.map((f) => Float32Array.from(f));
  if (dropOffscreen) r = dropOffscreenArms(r);
  r = trim(r);
  if (!r.length) return null;
  const [c, s] = bodyFrame(r);
  const feats = r.map((f) => {
    const row = new Float32Array(FEATURE_DIM);
    for (let q = 0; q < RAW_DIM / 3; q++) {
      const x = f[3 * q], y = f[3 * q + 1], z = f[3 * q + 2];
      if (x === 0 && y === 0 && z === 0) continue;
      row[3 * q] = (x - c[0]) / s;
      row[3 * q + 1] = (y - c[1]) / s;
      row[3 * q + 2] = (z - c[2]) / s;
    }
    handShape(f, LEFT, row, RAW_DIM);
    handShape(f, RIGHT, row, RAW_DIM + 63);
    row[RAW_DIM + 126] = anyNonZero(f, ...LEFT) ? 1 : 0;
    row[RAW_DIM + 127] = anyNonZero(f, ...RIGHT) ? 1 : 0;
    return row;
  });
  const res = resample(feats, seqLen);
  const out = new Float32Array(seqLen * FEATURE_DIM);
  res.forEach((row, i) => out.set(row, i * FEATURE_DIM));
  return out;
}

// --------------------------------------------------------------- motion.py
export function bodyScale(v) {
  const p = POSE[0];
  const ls = [v[p + 3], v[p + 4]], rs = [v[p + 6], v[p + 7]];
  if (ls.some((x) => x !== 0) && rs.some((x) => x !== 0)) {
    const d = hypot2(ls[0] - rs[0], ls[1] - rs[1]);
    if (d > 1e-3) return d;
  }
  for (const sl of [LEFT, RIGHT]) {
    if (anyNonZero(v, ...sl)) {
      const o = sl[0], d = hypot2(v[o + 27] - v[o], v[o + 28] - v[o + 1]);
      if (d > 1e-3) return 4.0 * d;
    }
  }
  return null;
}

export function frameMotion(prev, cur) {
  const moves = [];
  for (const sl of [LEFT, RIGHT]) {
    if (!(anyNonZero(prev, ...sl) && anyNonZero(cur, ...sl))) continue;
    let m = 0;
    for (let q = 0; q < HAND_POINTS; q++) {
      const o = sl[0] + 3 * q;
      m += hypot2(cur[o] - prev[o], cur[o + 1] - prev[o + 1]);
    }
    moves.push(m / HAND_POINTS);
  }
  if (!moves.length) return null;
  const scale = bodyScale(cur) || bodyScale(prev);
  return scale ? Math.max(...moves) / scale : null;
}

export function handTravel(raw) {
  const scales = raw.map(bodyScale).filter((s) => s);
  if (!scales.length) return 0;
  const scale = median(scales);
  let best = 0;
  for (const sl of [LEFT, RIGHT]) {
    const h = raw.filter((f) => { for (let q = 0; q < HAND_POINTS; q++) { const o = sl[0] + 3 * q; if (f[o] !== 0 || f[o + 1] !== 0) return true; } return false; });
    if (h.length < 3) continue;
    let ext = 0;
    for (let q = 0; q < HAND_POINTS; q++) {
      const o = sl[0] + 3 * q;
      let mnx = Infinity, mny = Infinity, mxx = -Infinity, mxy = -Infinity;
      for (let t = 0; t + 2 < h.length; t++) {
        const x = (h[t][o] + h[t + 1][o] + h[t + 2][o]) / 3, y = (h[t][o + 1] + h[t + 1][o + 1] + h[t + 2][o + 1]) / 3;
        mnx = Math.min(mnx, x); mxx = Math.max(mxx, x); mny = Math.min(mny, y); mxy = Math.max(mxy, y);
      }
      ext += hypot2(mxx - mnx, mxy - mny);
    }
    best = Math.max(best, ext / HAND_POINTS / scale);
  }
  return best;
}

// ----------------------------------------------------------- recognizer.py
export function decide(topK, cfg) {
  if (!topK || !topK.length) return [false, "no prediction"];
  const [label, p1] = topK[0];
  const p2 = topK.length > 1 ? topK[1][1] : 0;
  if (label === BACKGROUND_LABEL) return [false, "background"];
  if (p1 < cfg.confidence_threshold) return [false, "low confidence"];
  if (p1 - p2 < cfg.margin) return [false, "ambiguous"];
  return [true, "ok"];
}

export class FpsMeter {
  constructor(window = 30) { this.window = window; this.times = []; }
  tick(now = performance.now() / 1000) {
    this.times.push(now);
    if (this.times.length > this.window) this.times.shift();
    if (this.times.length < 5) return null;
    const span = this.times[this.times.length - 1] - this.times[0];
    return span > 0 ? (this.times.length - 1) / span : null;
  }
}

/** Same rules as core/recognizer.py StreamingRecognizer. predictFn(rawFrames) -> [[label, prob], ...]
 *  (may return a Promise, so push() is async). */
export class StreamingRecognizer {
  constructor(predictFn, cfg) {
    this.predictFn = predictFn;
    this.cfg = cfg;
    this._fps = REFERENCE_FPS;
    this.reset();
  }
  get fps() { return this._fps; }
  set fps(v) { if (v) this._fps = Math.min(Math.max(v, 5), 60); }
  _n(frames30) { return Math.max(1, pyRound((frames30 * this._fps) / REFERENCE_FPS)); }
  reset() {
    this.segment = []; this.idle = 0; this.stillRun = 0; this.inSign = false; this.words = [];
    this.lastTopK = []; this.lastEvent = null; this.motion = null; this._prev = null; this._preRoll = [];
  }
  get state() { return this.inSign ? "signing" : this._prev && hasHand(this._prev) ? "resting" : "waiting"; }
  _pushPreRoll(v) { this._preRoll.push(v); while (this._preRoll.length > Math.max(1, this.cfg.pre_roll_frames)) this._preRoll.shift(); }
  sentencePause() { return !this.inSign && this.idle >= this._n(this.cfg.idle_frames_to_end_sentence); }

  async push(vec) {
    const cfg = this.cfg, events = [];
    const hand = hasHand(vec);
    const prev = this._prev;
    this._prev = vec;
    if (!hand) {
      this.motion = null; this._preRoll = []; this.idle += 1;
      if (this.inSign) {
        this.segment.push(vec);
        if (this.idle >= this._n(cfg.idle_frames_to_end_sign)) events.push(...(await this._finish("hands left")));
      } else if (this.words.length && this.idle >= this._n(cfg.idle_frames_to_end_sentence)) events.push(this.endSentence());
      return events;
    }
    const m = prev !== null ? frameMotion(prev, vec) : null;
    let still;
    if (m === null) { this.motion = null; still = false; } else {
      const a = cfg.motion_smoothing;
      this.motion = this.motion === null ? m : a * m + (1 - a) * this.motion;
      still = this.motion < (cfg.still_motion * REFERENCE_FPS) / this._fps;
    }
    if (!this.inSign) {
      if (still) {
        this._pushPreRoll(vec); this.idle += 1;
        if (this.words.length && this.idle >= this._n(cfg.idle_frames_to_end_sentence)) events.push(this.endSentence());
        return events;
      }
      this.inSign = true; this.stillRun = 0; this.idle = 0;
      this.segment = [...this._preRoll]; this._preRoll = [];
    }
    this.idle = 0;
    this.segment.push(vec);
    this.stillRun = still ? this.stillRun + 1 : 0;
    if (this.stillRun >= this._n(cfg.still_frames_to_end_sign)) {
      const keep = this.segment.length - this.stillRun + Math.min(3, this.stillRun);
      this.segment = this.segment.slice(0, keep);
      events.push(...(await this._finish("hands still")));
      // as in recognizer.py: _finish() has already reset stillRun, so this sets idle to 0
      // (kept identical on purpose; changing it would change the measured live behaviour)
      this.idle = this.stillRun;
    } else if (this.segment.length >= this._n(cfg.max_sign_frames)) events.push(...(await this._finish("too long")));
    return events;
  }

  async _finish(why) {
    const cfg = this.cfg, seg = this.segment;
    this.segment = []; this.inSign = false; this.stillRun = 0; this._preRoll = [];
    if (!seg.length) return [];
    const handFrames = seg.filter(hasHand).length;
    const meta = { frames: seg.length, fps: this._fps };
    let ev;
    if (why === "too long") ev = { kind: "discarded", reason: "too long", ...meta };
    else if (handFrames < this._n(cfg.min_sign_frames)) ev = { kind: "discarded", reason: "too short", ...meta };
    else if (handTravel(seg) < cfg.min_hand_travel) ev = { kind: "discarded", reason: "too little motion", ...meta };
    else {
      const top = await this.predictFn(seg);
      this.lastTopK = top;
      const [ok, reason] = decide(top, cfg);
      const [label, conf] = top.length ? top[0] : [null, 0];
      if (ok) {
        if (!this.words.length || this.words[this.words.length - 1] !== label) this.words.push(label);
        ev = { kind: "word", label, confidence: conf, topK: top, reason: why, ...meta };
      } else ev = { kind: "rejected", label, confidence: conf, topK: top, reason, ...meta };
    }
    this.lastEvent = ev;
    return [ev];
  }
  endSentence() { const ev = { kind: "sentence_end", words: [...this.words] }; this.words = []; return ev; }
  async flush() {
    const events = this.segment.length ? await this._finish("end of input") : [];
    if (this.words.length) events.push(this.endSentence());
    return events;
  }
}

// --------------------------------------------------------------- confirm.py
export const NONE_CHOICE = 0;
export const signOptions = (topK, n = 3) => topK.filter(([l]) => l !== BACKGROUND_LABEL).slice(0, n);

export function promptKind(topK, cfg, lowerBound) {
  if (!topK || !topK.length || topK[0][0] === BACKGROUND_LABEL) return null;
  if (decide(topK, cfg)[0]) return "confirm";
  return topK[0][1] >= lowerBound ? "did_you_mean" : null;
}

export class ConfirmSession {
  constructor(lowerBound, cfg) { this.lowerBound = lowerBound; this.cfg = cfg; this.pending = []; this.confirmed = []; this.nextId = 0; }
  offer(topK) {
    const kind = promptKind(topK, this.cfg, this.lowerBound);
    if (!kind) return null;
    const prompt = { id: ++this.nextId, kind, options: signOptions(topK) };
    this.pending.push(prompt);
    return prompt;
  }
  get current() { return this.pending[0] || null; }
  answer(choice) {
    const prompt = this.pending.shift();
    if (!prompt) return null;
    const word = choice >= 1 && choice <= prompt.options.length ? prompt.options[choice - 1][0] : null;
    if (word && this.confirmed[this.confirmed.length - 1] !== word) this.confirmed.push(word);
    return word;
  }
  takeSentence() { const w = this.confirmed; this.confirmed = []; return w; }
  clear() { this.pending = []; this.confirmed = []; }
}

// ---------------------------------------------------- grammar_correction.py
const PRONOUNS = { me: "I", i: "I", you: "you", he: "he", she: "she", we: "we", they: "they" };
const BE = { I: "am", you: "are", we: "are", they: "are", he: "is", she: "is" };
const ADJ = new Set(["happy", "sad", "hungry", "tired", "fine", "good", "bad", "sick", "ready", "busy", "sorry"]);
const FUTURE = new Set(["tomorrow", "later", "will", "future"]);
const WH = ["what", "where", "who", "why", "how", "when"];

export function ruleBased(words) {
  const w = words.filter((x) => x).map((x) => x.toLowerCase().replaceAll("_", " "));
  if (!w.length) return "";
  let out = w.map((x) => PRONOUNS[x] ?? x);
  if (out.length >= 2 && out[0] in BE && ADJ.has(out[1])) out.splice(1, 0, BE[out[0]]);
  else if (out.length >= 2 && out[0] in BE && w.some((x) => FUTURE.has(x))) out.splice(1, 0, "will");
  let end;
  if ([...WH, "which"].includes(w[w.length - 1])) { out = [out[out.length - 1], ...out.slice(0, -1)]; end = "?"; }
  else end = WH.includes(w[0]) ? "?" : ".";
  const s = out.join(" ");
  return s[0].toUpperCase() + s.slice(1) + end;
}
