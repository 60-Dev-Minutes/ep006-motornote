// Port of frontend.py. Every step must match Python; see app/parity_test.py.
export const SR = 16000, WIN = 32000, HOP = 16000, FRAME = 400, STEP = 160, NFFT = 512, MELS = 64, FRAMES = 198;

/** Streaming windowed-sinc resampler to 16 kHz. Output depends only on sample index, never on chunk size. */
export class Resampler {
  constructor(rate) {
    this.rate = rate; this.cut = Math.min(1, SR / rate) * 0.96; this.half = Math.ceil(40 / this.cut);
    this.buf = new Float32Array(0); this.base = 0; this.n = 0; this.out = 0; this.k = new Map();
  }
  kernel(num) { // num/16000 = fractional input position
    let k = this.k.get(num); if (k) return k;
    const h = this.half, f = num / SR; k = new Float64Array(2 * h); let s = 0;
    for (let i = 0; i < 2 * h; i++) {
      const x = i - h + 1 - f, u = x / h, a = Math.PI * x * this.cut;
      k[i] = Math.abs(u) >= 1 ? 0 : (Math.abs(a) < 1e-9 ? 1 : Math.sin(a) / a) * (0.42 + 0.5 * Math.cos(Math.PI * u) + 0.08 * Math.cos(2 * Math.PI * u)); s += k[i];
    }
    for (let i = 0; i < k.length; i++) k[i] /= s;
    this.k.set(num, k); return k;
  }
  push(chunk, last = false) {
    if (this.rate === SR) return Float32Array.from(chunk);
    const b = new Float32Array(this.buf.length + chunk.length); b.set(this.buf); b.set(chunk, this.buf.length); this.buf = b; this.n += chunk.length;
    const out = [], h = this.half;
    for (;;) {
      const p = this.out * this.rate, i0 = Math.floor(p / SR);
      if (last ? i0 >= this.n : i0 + h >= this.n) break;
      const k = this.kernel(p % SR); let s = 0;
      for (let i = 0; i < 2 * h; i++) { const j = i0 - h + 1 + i - this.base; if (j >= 0 && j < b.length) s += k[i] * b[j]; }
      out.push(s); this.out++;
    }
    const keep = Math.max(0, Math.floor(this.out * this.rate / SR) - h - this.base); this.buf = b.slice(keep); this.base += keep;
    return Float32Array.from(out);
  }
}
export const quantise = x => Float32Array.from(x, v => Math.max(-32768, Math.min(32767, Math.round(v * 32768))) / 32768);

export function starts(n) {
  if (n <= WIN) return [0];
  const s = []; for (let i = 0; i + WIN <= n; i += HOP) s.push(i);
  if (s[s.length - 1] !== n - WIN) s.push(n - WIN);
  return s;
}
export function cut(x, s) {
  const w = new Float32Array(WIN), v = x.subarray(s, s + WIN); let m = 0; for (const a of v) m += a; m /= v.length || 1;
  for (let i = 0; i < v.length; i++) w[i] = v[i] - m;
  return w;
}

const cosT = new Float64Array(NFFT / 2), sinT = new Float64Array(NFFT / 2), rev = new Uint16Array(NFFT);
for (let i = 0; i < NFFT / 2; i++) { cosT[i] = Math.cos(2 * Math.PI * i / NFFT); sinT[i] = -Math.sin(2 * Math.PI * i / NFFT); }
for (let i = 0; i < NFFT; i++) { let r = 0; for (let b = 0; b < 9; b++) r |= ((i >> b) & 1) << (8 - b); rev[i] = r; }
function fft(re, im) {
  for (let i = 0; i < NFFT; i++) if (rev[i] > i) { const a = re[i]; re[i] = re[rev[i]]; re[rev[i]] = a; }
  for (let L = 2; L <= NFFT; L <<= 1) for (let i = 0, h = L >> 1, q = NFFT / L; i < NFFT; i += L) for (let j = 0; j < h; j++) {
    const c = cosT[j * q], s = sinT[j * q], a = i + j, b = a + h, x = re[b] * c - im[b] * s, y = re[b] * s + im[b] * c;
    re[b] = re[a] - x; im[b] = im[a] - y; re[a] += x; im[a] += y;
  }
}
/** consts = mel matrix (64 x 257) followed by the 400-sample window, float32. Returns [mel][frame], flat. */
export function logMel(w, consts) {
  const B = NFFT / 2 + 1, out = new Float32Array(MELS * FRAMES), re = new Float64Array(NFFT), im = new Float64Array(NFFT), P = new Float64Array(B), win = consts.subarray(MELS * B);
  for (let t = 0; t < FRAMES; t++) {
    re.fill(0); im.fill(0); for (let i = 0; i < FRAME; i++) re[i] = w[t * STEP + i] * win[i];
    fft(re, im); for (let i = 0; i < B; i++) P[i] = re[i] * re[i] + im[i] * im[i];
    for (let m = 0; m < MELS; m++) { let s = 0; for (let i = 0, o = m * B; i < B; i++) s += consts[o + i] * P[i]; out[m * FRAMES + t] = Math.log(Math.max(s, 1e-6)); }
  }
  return out;
}

export const db = p => 10 * Math.log10(p + 1e-12);
/** Recording-quality measurements over the whole clip. */
export function quality(x) {
  const F = 800, L = []; let clip = 0;
  for (let i = 0; i < x.length; i++) if (Math.abs(x[i]) >= 0.995) clip++;
  for (let i = 0; i + F <= x.length; i += F) { let s = 0; for (let j = i; j < i + F; j++) s += x[j] * x[j]; L.push(db(s / F)); }
  const s = L.slice().sort((a, b) => a - b);
  return { seconds: x.length / SR, clipped: clip / Math.max(1, x.length), level: s.length ? s[s.length >> 1] : -120 };
}
/** Treble minus mid level in natural-log mel units; strongly negative for phone-call or Bluetooth headset audio. */
export function treble(mel) {
  const avg = (a, b) => { let s = 0; for (let m = a; m < b; m++) for (let t = 0; t < FRAMES; t++) s += mel[m * FRAMES + t]; return s / ((b - a) * FRAMES); };
  return avg(50, 60) - avg(22, 40);
}

export function wavEncode(x) {
  const b = new DataView(new ArrayBuffer(44 + x.length * 2)), s = (o, t) => [...t].forEach((c, i) => b.setUint8(o + i, c.charCodeAt(0)));
  s(0, "RIFF"); b.setUint32(4, 36 + x.length * 2, true); s(8, "WAVEfmt "); b.setUint32(16, 16, true); b.setUint16(20, 1, true); b.setUint16(22, 1, true);
  b.setUint32(24, SR, true); b.setUint32(28, SR * 2, true); b.setUint16(32, 2, true); b.setUint16(34, 16, true); s(36, "data"); b.setUint32(40, x.length * 2, true);
  for (let i = 0; i < x.length; i++) b.setInt16(44 + i * 2, Math.max(-32768, Math.min(32767, Math.round(x[i] * 32768))), true);
  return b.buffer;
}
/** PCM16 WAV only; returns null for anything else so the caller can fall back to the browser decoder. */
export function wavDecode(buf) {
  const b = new DataView(buf), id = o => String.fromCharCode(b.getUint8(o), b.getUint8(o + 1), b.getUint8(o + 2), b.getUint8(o + 3));
  if (buf.byteLength < 44 || id(0) !== "RIFF" || id(8) !== "WAVE") return null;
  let o = 12, ch, rate, ok = false;
  while (o + 8 <= buf.byteLength) {
    const n = b.getUint32(o + 4, true), k = id(o); o += 8;
    if (k === "fmt ") { ok = b.getUint16(o, true) === 1 && b.getUint16(o + 14, true) === 16; ch = b.getUint16(o + 2, true); rate = b.getUint32(o + 4, true); }
    if (k === "data") {
      if (!ok || !ch) return null;
      const m = Math.floor(Math.min(n, buf.byteLength - o) / 2 / ch), x = new Float32Array(m);
      for (let i = 0; i < m; i++) { let s = 0; for (let c = 0; c < ch; c++) s += b.getInt16(o + (i * ch + c) * 2, true); x[i] = s / ch / 32768; }
      return { rate, samples: x };
    }
    o += n + (n & 1);
  }
  return null;
}
