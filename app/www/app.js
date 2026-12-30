import { Resampler, quantise, wavEncode, wavDecode, SR, WIN, HOP, db } from "./dsp.js";
import { load, windowAt, analyse, assess } from "./engine.js";
const $ = id => document.getElementById(id), MAX = 30 * SR;
const NAMES = { healthy: "Healthy", engine_knock: "Knock", misfire: "Misfire" };
const COPY = {
  healthy: ["No knock or misfire heard", "This sounds closest to ordinary engines. That does not rule out a fault: 8 of 80 knock recordings in our tests also got this result."],
  engine_knock: ["Sounds like engine knock", "This is close to recordings labelled as knock. It can be a false alarm: 16 of 161 ordinary engine recordings in our tests also got this result. Record again, and ask a mechanic if it repeats."],
  misfire: ["Sounds like a misfire", "This is close to recordings labelled as misfire. It can be a false alarm: 4 of 24 healthy phone recordings in our tests also got this result. Record again, and ask a mechanic if it repeats."],
  short: ["Recording too short", "Record at least 6 seconds of steady engine sound."],
  quiet: ["Recording too quiet", "Move closer to the engine and try again."],
  clipped: ["Recording overloaded", "The sound was too loud for the microphone. Move further away and try again."],
  no_engine: ["Couldn't hear an engine clearly", "Wind, rain and voices can hide it. Try somewhere sheltered, closer to the engine."],
  narrowband: ["Missing high-pitched detail", "The recording sounds muffled. Disconnect any Bluetooth headset and keep the microphone uncovered."],
  unclear: ["No clear match", "The sound didn't match one group well enough. Try another recording with the engine at steady idle."],
};
const key = r => r.verdict === "insufficient" ? r.reason : r.verdict;
const colour = k => getComputedStyle(document.documentElement).getPropertyValue("--" + (NAMES[k] ? k : "none")).trim();
const show = id => { for (const s of ["home", "live", "result"]) $(s).hidden = s !== id; $("history").hidden = id !== "home"; scrollTo(0, 0); };
const fail = m => { show("home"); $("error").textContent = m; $("error").hidden = false; };

/* storage */
const dbp = new Promise((ok, no) => { const q = indexedDB.open("motornote", 1); q.onupgradeneeded = () => q.result.createObjectStore("clips", { keyPath: "id" }); q.onsuccess = () => ok(q.result); q.onerror = () => no(q.error); });
const store = async (mode, f) => { const d = await dbp; return new Promise((ok, no) => { const t = d.transaction("clips", mode), q = f(t.objectStore("clips")); t.oncomplete = () => ok(q.result); t.onerror = t.onabort = () => no(t.error); }); };
const put = c => store("readwrite", s => s.put(c)), all = () => store("readonly", s => s.getAll());

async function refresh() {
  const c = (await all()).sort((a, b) => b.id - a.id); $("empty").hidden = c.length > 0;
  $("list").replaceChildren(...c.map(r => {
    const li = document.createElement("li"), b = document.createElement("button"), i = document.createElement("i"), s = document.createElement("span"), t = document.createElement("b"), m = document.createElement("small");
    i.style.background = colour(r.summary); t.textContent = COPY[r.summary][0]; m.textContent = [r.vehicle, new Date(r.id).toLocaleString([], { dateStyle: "medium", timeStyle: "short" })].filter(Boolean).join(", ");
    s.append(t, m); b.append(i, s); b.onclick = () => open(r).catch(e => fail("Couldn't open this recording. " + e.message)); li.append(b); return li;
  }));
}

/* waveform coloured by what each second sounded like */
const windowKey = (w, cfg) => w.engine < cfg.engine_threshold ? "none" : cfg.labels[w.p.indexOf(Math.max(...w.p))];
function draw(cv, x, W, cfg, span) {
  const r = devicePixelRatio || 1, w = cv.clientWidth, h = +cv.getAttribute("height"), g = cv.getContext("2d"); cv.width = w * r; cv.style.height = h + "px"; if (cv._h !== h * r) { cv.height = h * r; cv.setAttribute("height", h); cv._h = h; }
  const H = cv.height, n = Math.floor(w / 5), per = span / n; g.clearRect(0, 0, cv.width, H);
  for (let i = 0; i < n; i++) {
    const a = Math.floor(i * per), b = Math.min(x.length, Math.floor((i + 1) * per)); if (a >= x.length) break;
    let s = 0; for (let j = a; j < b; j++) s += x[j] * x[j];
    const l = Math.max(.03, Math.min(1, (db(s / Math.max(1, b - a)) + 60) / 55)), hit = W.filter(q => q.start <= a && q.start + WIN > a).pop();
    g.fillStyle = colour(hit ? windowKey(hit, cfg) : "none"); const bh = l * H * .95; g.fillRect(i * 5 * r, (H - bh) / 2, 3 * r, bh);
  }
}

/* recording */
let R = null;
class Tape { // grows as audio arrives; same quantised samples are used live and when saved
  constructor(rate) { this.rs = new Resampler(rate); this.x = new Float32Array(MAX + SR); this.n = 0; }
  add(c, last) { const y = quantise(this.rs.push(c, last)), k = Math.min(y.length, MAX - this.n); this.x.set(y.subarray(0, k), this.n); this.n += k; }
  get data() { return this.x.subarray(0, this.n); }
}
async function start() {
  $("error").hidden = true; $("rec").disabled = true; let stream, ctx;
  try {
    const { cfg } = await load();
    stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: 1 } });
    ctx = new AudioContext(); await ctx.audioWorklet.addModule("worklet.js"); await ctx.resume();
    const src = ctx.createMediaStreamSource(stream), node = new AudioWorkletNode(ctx, "tap", { numberOfOutputs: 0, channelCount: 1, channelCountMode: "explicit" });
    const me = R = { stream, ctx, node, tape: new Tape(ctx.sampleRate), W: [], next: 0, busy: false, done: false, cfg };
    node.port.onmessage = e => { if (me.done) return; me.tape.add(e.data); if (me.tape.n >= MAX) stop(); };
    stream.getAudioTracks()[0].onended = () => { if (!me.done) stop(); };
    src.connect(node); show("live"); $("liveText").textContent = "Listening…"; tick(me);
  } catch (e) {
    stream?.getTracks().forEach(t => t.stop()); ctx?.close(); R = null;
    fail(e.name === "NotAllowedError" ? "Microphone access is off. Allow it in your settings, or open an audio file instead." : e.name === "NotFoundError" ? "No microphone found. You can open an audio file instead." : "Couldn't start recording. " + e.message);
  } finally { $("rec").disabled = false; }
}
function tick(me) {
  if (me.done) return;
  $("clock").firstChild.data = (me.tape.n / SR).toFixed(1); draw($("liveWave"), me.tape.data, me.W, me.cfg, Math.max(15 * SR, me.tape.n));
  if (!me.busy && me.next + WIN <= me.tape.n) {
    me.busy = true; windowAt(me.tape.data, me.next).then(w => { me.W.push(w); me.next += HOP; me.busy = false; if (me.done) return;
      const s = Math.ceil(6 - me.tape.n / SR), a = assess(me.W, { seconds: 99, level: 0, clipped: 0 }, me.cfg), k = key(a);
      const now = NAMES[k] ? (k === "healthy" ? "So far: no knock or misfire" : "So far: sounds like " + (k === "misfire" ? "a misfire" : "knock")) : COPY[k][0];
      $("liveText").textContent = s > 0 ? `${now}. Keep going for ${s} s.` : now + ".";
    }).catch(e => { release(me); fail("Analysis failed. " + e.message); });
  }
  requestAnimationFrame(() => tick(me));
}
function release(me) { me.done = true; me.stream.getTracks().forEach(t => t.stop()); me.ctx.close(); R = null; }
async function stop() { const me = R; if (!me || me.done) return; release(me); me.tape.add(new Float32Array(0), true); await keep(me.tape.data.slice()); }
async function keep(x) {
  if (x.length < SR / 2) return fail("That was too short to save.");
  try { const a = await analyse(x), c = { id: Date.now(), wav: wavEncode(x), summary: key(a), model: (await load()).cfg.model, vehicle: "", state: "", outcome: "", notes: "" }; await put(c); navigator.storage?.persist?.(); await refresh(); await open(c, a); }
  catch (e) { fail("Couldn't save this recording. " + e.message); }
}

/* result */
let cur = null, url = null;
async function open(c, a) {
  const x = wavDecode(c.wav).samples, { cfg } = await load(); a = a || await analyse(x); cur = c; const k = key(a), [t, d] = COPY[k];
  show("result"); $("verdict").className = NAMES[k] ? k : ""; $("verdict").children[0].textContent = t; $("verdict").children[1].textContent = d;
  draw($("wave"), x, a.windows, cfg, x.length);
  const seen = [...new Set(a.windows.map(w => windowKey(w, cfg)))], label = q => q === "none" ? "No clear engine" : q === "healthy" ? "Healthy-like" : NAMES[q] + "-like";
  $("wave").setAttribute("aria-label", "Waveform, " + (x.length / SR).toFixed(1) + " seconds. Heard: " + seen.map(label).join(", "));
  $("legend").replaceChildren(...seen.map(q => { const s = document.createElement("span"), i = document.createElement("i"); i.style.background = colour(q); s.append(i, label(q)); return s; }));
  $("match").hidden = !(NAMES[k] || k === "unclear");
  $("bars").replaceChildren(...cfg.labels.map((l, i) => { const r = document.createElement("div"), n = document.createElement("span"), b = document.createElement("div"), f = document.createElement("i"), v = document.createElement("span"); r.className = "bar"; n.textContent = NAMES[l]; v.textContent = Math.round(a.p[i] * 100) + "%"; f.style.width = a.p[i] * 100 + "%"; f.style.background = colour(l); b.append(f); r.append(n, b, v); return r; }));
  if (url) URL.revokeObjectURL(url); $("audio").src = url = URL.createObjectURL(new Blob([c.wav], { type: "audio/wav" }));
  for (const f of ["vehicle", "state", "outcome", "notes"]) $("details").elements[f].value = c[f] || ""; $("saved").textContent = ""; $("verdict").focus();
}
$("details").addEventListener("change", async e => { const c = cur; c[e.target.name] = e.target.value; try { await put(c); $("saved").textContent = "Saved"; refresh(); } catch { $("saved").textContent = "Couldn't save. Storage may be full."; } });
$("details").addEventListener("submit", e => e.preventDefault());
$("share").onclick = async () => {
  const c = cur, n = "motornote-" + new Date(c.id).toISOString().slice(0, 19).replace(/[:T]/g, "-");
  const text = [COPY[c.summary][0] + " (experimental sound comparison, not a diagnosis)", c.vehicle, c.state, c.notes].filter(Boolean).join("\n");
  if (window.MotorNoteHost) { let s = ""; const b = new Uint8Array(c.wav); for (let i = 0; i < b.length; i += 8192) s += String.fromCharCode(...b.subarray(i, i + 8192)); return window.MotorNoteHost.share(n + ".wav", btoa(s), text); }
  const f = new File([c.wav], n + ".wav", { type: "audio/wav" });
  if (navigator.canShare?.({ files: [f] })) { try { await navigator.share({ files: [f], text }); } catch (e) { if (e.name !== "AbortError") $("saved").textContent = "Couldn't share. " + e.message; } return; }
  const a = document.createElement("a"); a.href = url; a.download = n + ".wav"; a.click();
};
$("del").onclick = async () => { if (!confirm("Delete this recording? This can't be undone.")) return; await store("readwrite", s => s.delete(cur.id)); $("audio").removeAttribute("src"); await refresh(); show("home"); };
$("back").onclick = () => { $("audio").pause(); show("home"); };
$("rec").onclick = start; $("stop").onclick = stop; $("cancel").onclick = () => { if (R) release(R); show("home"); };
$("import").onclick = () => $("file").click();
$("file").onchange = async e => {
  const f = e.target.files[0]; e.target.value = ""; if (!f) return; $("error").hidden = true;
  try {
    if (f.size > 50 * 2 ** 20) throw new Error("The file is over 50 MB.");
    const b = await f.arrayBuffer(); let d = wavDecode(b);
    if (!d) { const c = new AudioContext(); try { const q = await c.decodeAudioData(b), m = new Float32Array(q.length); for (let i = 0; i < q.numberOfChannels; i++) { const s = q.getChannelData(i); for (let j = 0; j < m.length; j++) m[j] += s[j] / q.numberOfChannels; } d = { rate: q.sampleRate, samples: m }; } finally { c.close(); } }
    if (!(d.rate >= 8000 && d.rate <= 192000)) throw new Error("Unsupported sample rate.");
    const t = new Tape(d.rate); t.add(d.samples.subarray(0, 31 * d.rate), true); await keep(t.data.slice());
  } catch (x) { fail("Couldn't open that file. " + (x.message || "The format isn't supported.")); }
};
document.addEventListener("visibilitychange", () => { if (document.hidden) stop(); });
window.motornoteBack = () => { if (!$("home").hidden) return false; if (R) release(R); $("audio").pause(); show("home"); return true; };
if ("serviceWorker" in navigator && !window.MotorNoteHost) navigator.serviceWorker.register("sw.js").catch(() => {});
refresh().catch(e => fail("Couldn't open saved recordings. " + e.message)); load().catch(e => fail("The sound model didn't load. " + e.message));
