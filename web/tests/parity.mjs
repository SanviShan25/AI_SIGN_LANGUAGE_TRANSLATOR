// Used by tests/test_web_parity.py: reads a JSON job from argv[2], prints JSON results.
//   {"clips": [[[147 numbers], ...], ...], "seq_len": 48, "drop": true,
//    "stream": [[147 numbers], ...], "fps": 30, "cfg": {...InferenceConfig...},
//    "hands": [{"vec": [147], "label": "Left", "arr": [63]}, ...], "words": [["ME", "HAPPY"], ...],
//    "onnx": "path/to/model.onnx" (optional)}
import { readFileSync } from "node:fs";
import { rawToFeatures, handTravel, frameMotion, StreamingRecognizer, putHand, ruleBased, RAW_DIM } from "../features.js";

const job = JSON.parse(readFileSync(process.argv[2], "utf8"));
const out = {};
out.features = job.clips.map((c) => { const f = rawToFeatures(c, job.seq_len, job.drop); return f ? Array.from(f) : null; });
out.travel = job.clips.map((c) => handTravel(c.map((f) => Float32Array.from(f))));
out.motion = job.clips.map((c) => c.slice(1).map((f, i) => frameMotion(Float32Array.from(c[i]), Float32Array.from(f))));

// segmentation with a dummy predictor (same one on the Python side): label from segment length
const dummy = (seg) => [[`len${seg.length}`, 0.9], ["_none", 0.05]];
const rec = new StreamingRecognizer(dummy, job.cfg);
rec.fps = job.fps;
const events = [];
for (const f of job.stream) for (const e of await rec.push(Float32Array.from(f))) events.push(e);
events.push(...(await rec.flush()));
out.events = events.map((e) => [e.kind, e.reason ?? "", e.frames ?? 0, e.label ?? null, e.words ?? null]);

out.hands = job.hands.map((h) => { const v = Float32Array.from(h.vec); putHand(v, h.label, Float32Array.from(h.arr)); return Array.from(v); });
out.sentences = job.words.map(ruleBased);

if (job.onnx) {
  const ort = await import("onnxruntime-web");
  ort.env.wasm.numThreads = 1;
  const session = await ort.InferenceSession.create(readFileSync(job.onnx));
  out.probs = [];
  for (const f of out.features) {
    if (!f) { out.probs.push(null); continue; }
    const r = await session.run({ features: new ort.Tensor("float32", Float32Array.from(f), [1, job.seq_len, f.length / job.seq_len]) });
    out.probs.push(Array.from(r.probs.data));
  }
}
console.log(JSON.stringify(out));
void RAW_DIM;
