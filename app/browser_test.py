"""Numerical parity (24 synthetic vectors) and end-to-end flow in real Chrome with a fake microphone. usage: browser_test.py [screenshot dir]"""
import sys, json, base64, threading, wave, tempfile, os, numpy as np, torch
from pathlib import Path
sys.path[:0] = [str(Path(__file__).parents[1]), str(Path(__file__).parent)]
import motornote as m, v2; from gate import Gate; from frontend import *; from serve import server
from playwright.sync_api import sync_playwright
shots = Path(sys.argv[1]) if len(sys.argv) > 1 else None
c = v2.restore(json.loads(v2.FZ.read_text())["variant"]); s = torch.load("runs/gate.pt", weights_only=False); g = Gate(s["big"]); g.load_state_dict(s["net"]); g.to(m.DEV).eval()
def vec(i):
    r = np.random.default_rng(i); n = int(r.integers(8000, 160000)); t = np.arange(n) / SR; f = r.uniform(12, 60)
    x = sum(np.sin(2*np.pi*f*k*t + r.uniform(0, 6)) / k for k in range(1, 30)) * .05 + r.standard_normal(n) * 10 ** r.uniform(-3.5, -1) + (np.sin(2*np.pi*f/2*t) > .98) * r.standard_normal(n) * r.uniform(0, .4) + r.uniform(-.05, .05)
    return (np.clip(np.round(x * 32768), -32768, 32767) / 32768).astype(np.float32)
def wav(x):
    p = tempfile.mktemp(suffix=".wav"); w = wave.open(p, "wb"); w.setparams((1, 2, SR, 0, "NONE", "")); w.writeframes((x * 32768).round().clip(-32768, 32767).astype("<i2").tobytes()); w.close(); return p
JS = """async b=>{const E=await import('./engine.js');const x=new Float32Array(Uint8Array.from(atob(b),c=>c.charCodeAt(0)).buffer);const r=await E.analyse(x);return [...r.p,r.engine]}"""
srv = server(8607); threading.Thread(target=srv.serve_forever, daemon=True).start(); U = "http://localhost:8607/index.html"
R, X = m.load("validation"); P = m.predict(c, X)
def pick(l): return next(x for r, x, p in zip(R, X, P) if r["label"] == l and p.argmax() == m.LABELS.index(l) and p.max() > .75 and r["source_dataset"] != "revix" and len(x) > 6.5 * SR)
with sync_playwright() as pw:
    b = pw.chromium.launch(channel="chrome"); pg = b.new_page(); pg.goto(U); err = []; same = True
    for i in range(24):
        x = vec(i); q = np.array(pg.evaluate(JS, base64.b64encode(x.tobytes()).decode()))
        with torch.no_grad(): w = torch.from_numpy(windows(x)).to(m.DEV); y = np.append(c(w).softmax(1).mean(0).cpu().numpy(), g(w).sigmoid().mean().item())
        err.append(np.abs(q - y).max()); same &= q[:3].argmax() == y[:3].argmax()
    print("parity max error", max(err), "labels equal", same); assert max(err) <= 1e-3 and same
    e = pg.evaluate("""async()=>{const {Resampler}=await import('./dsp.js');const o={};for(const r of [44100,48000,96000]){const x=Float32Array.from({length:r*2},(_,i)=>.5*Math.sin(2*Math.PI*3000*i/r));const a=new Resampler(r),y=a.push(x,true),c=new Resampler(r);let z=[];for(let i=0;i<x.length;i+=128)z.push(...c.push(x.subarray(i,i+128)));z.push(...c.push(new Float32Array(0),true));let m=0,d=0;for(let i=500;i<y.length-500;i++)m=Math.max(m,Math.abs(y[i]-.5*Math.sin(2*Math.PI*3000*i/16000)));for(let i=0;i<y.length;i++)d=Math.max(d,Math.abs(y[i]-z[i]));
      const al=Float32Array.from({length:r},(_,i)=>Math.sin(2*Math.PI*(r==44100?10000:11000)*i/r)),q=new Resampler(r).push(al,true);let p=0;for(let i=500;i<q.length-500;i++)p=Math.max(p,Math.abs(q[i]));o[r]=[y.length,z.length,m,d,p]}return o}""")
    print("resampler [len, chunked len, sine error, chunk diff, alias]", e); assert all(v[0] == v[1] == 32000 and v[2] < 2e-3 and v[3] == 0 and v[4] < 2e-3 for v in e.values())
    b.close()
    sp = m.read(sorted(Path("external/libri/LibriSpeech/dev-clean").rglob("*.flac"))[5])
    for name, x, want in (("knock", pick("engine_knock"), "Sounds like engine knock"), ("misfire", pick("misfire"), "Sounds like a misfire"), ("healthy", pick("healthy"), "No knock or misfire heard"), ("speech", np.tile(sp, 3)[:12*SR], "Couldn't hear an engine clearly"), ("silence", np.zeros(10*SR, np.float32), "Recording too quiet")):
        p = wav(x); b = pw.chromium.launch(channel="chrome", args=["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream", f"--use-file-for-fake-audio-capture={p}"])
        k = b.new_context(viewport=dict(width=390, height=844), device_scale_factor=2, permissions=["microphone"], color_scheme="dark" if name == "misfire" else "light"); pg = k.new_page(); logs = []; pg.on("pageerror", lambda e: logs.append(str(e))); pg.goto(U)
        if shots and name == "knock": pg.wait_for_timeout(500); pg.screenshot(path=shots / "home.png", full_page=True)
        pg.click("#rec"); pg.wait_for_selector("#live:not([hidden])"); pg.wait_for_timeout(8500); live = pg.inner_text("#liveText")
        if shots and name == "knock": pg.screenshot(path=shots / "live.png")
        pg.click("#stop"); pg.wait_for_selector("#result:not([hidden])", timeout=20000); got = pg.inner_text("#verdict h2"); mic = got
        if shots: pg.screenshot(path=shots / f"{name}.png", full_page=True)
        pg.fill("[name=vehicle]", "Test car"); pg.dispatch_event("[name=vehicle]", "change"); pg.wait_for_function("document.getElementById('saved').textContent==='Saved'")
        pg.reload(); pg.wait_for_selector("#list button"); pg.click("#list button"); pg.wait_for_selector("#result:not([hidden])"); assert pg.inner_text("#verdict h2") == mic and pg.input_value("[name=vehicle]") == "Test car"
        pg.click("#back"); pg.set_input_files("#file", p); pg.wait_for_selector("#result:not([hidden])"); imp = pg.inner_text("#verdict h2")
        pg.on("dialog", lambda d: d.accept()); pg.click("#del"); pg.wait_for_selector("#home:not([hidden])"); n = pg.locator("#list li").count()
        print(f"{name:8s} live: {live!r} | mic: {mic!r} | file: {imp!r} | after delete {n} clip | errors {logs}"); os.remove(p)
        assert imp == want and n == 1 and not logs, name
        b.close()
    b = pw.chromium.launch(channel="chrome"); pg = b.new_page(); pg.goto(U); pg.evaluate("()=>{navigator.mediaDevices.getUserMedia=async()=>{throw new DOMException('x','NotAllowedError')}}"); pg.click("#rec"); pg.wait_for_selector("#error:not([hidden])"); print("denied:", pg.inner_text("#error")); b.close()
print("ALL PASSED")
