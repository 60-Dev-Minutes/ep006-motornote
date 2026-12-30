// Model loading and the assessment rule. Shared by live updates, saved clips and imports.
import * as ort from "./vendor/ort.wasm.min.mjs";
import { cut, starts, logMel, quality, treble, MELS, FRAMES, WIN } from "./dsp.js";
ort.env.wasm.numThreads = 1; ort.env.wasm.wasmPaths = new URL("./vendor/", import.meta.url).href;
let M;
export async function load() {
  if (M) return M;
  const get = async f => { const r = await fetch("./model/" + f); if (!r.ok) throw new Error("Missing model file " + f); return r.arrayBuffer(); };
  const [c, k, a, b] = await Promise.all(["config.json", "frontend.bin", "classifier.onnx", "gate.onnx"].map(get));
  const o = { executionProviders: ["wasm"] };
  return M = { cfg: JSON.parse(new TextDecoder().decode(c)), consts: new Float32Array(k), cls: await ort.InferenceSession.create(a, o), gate: await ort.InferenceSession.create(b, o) };
}
/** One 2 s window: class probabilities, engine-presence probability and treble balance. */
export async function windowAt(x, start) {
  const m = await load(), mel = logMel(cut(x, start), m.consts), t = { log_mel: new ort.Tensor("float32", mel, [1, MELS, FRAMES]) };
  const p = (await m.cls.run(t)).probabilities.data, g = (await m.gate.run(t)).engine.data[0];
  return { start, p: Array.from(p), engine: g, treble: treble(mel) };
}
export async function analyse(x) { const W = []; for (const s of starts(x.length)) W.push(await windowAt(x, s)); return { windows: W, ...assess(W, quality(x), (await load()).cfg) }; }

/** Order matters: recording problems first, then "is it an engine", then the classifier. */
export function assess(W, q, cfg) {
  const n = W.length || 1, mean = f => W.reduce((s, w) => s + f(w), 0) / n;
  const p = [0, 1, 2].map(i => mean(w => w.p[i])), engine = mean(w => w.engine), hi = mean(w => w.treble), top = p.indexOf(Math.max(...p));
  const base = { p, engine, treble: hi, quality: q }, no = reason => ({ ...base, verdict: "insufficient", reason });
  if (q.seconds < cfg.min_seconds) return no("short");
  if (q.level < cfg.min_level_db) return no("quiet");
  if (q.clipped > cfg.max_clipped) return no("clipped");
  if (engine < cfg.engine_threshold) return no("no_engine");
  if (hi < cfg.min_treble) return no("narrowband");
  if (p[top] < cfg.min_top) return no("unclear");
  return { ...base, verdict: cfg.labels[top], reason: null };
}
