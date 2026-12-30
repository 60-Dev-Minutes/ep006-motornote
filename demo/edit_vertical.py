"""Vertical cut (1080x1920, under 60 s) of the same take: demo/MotorNote-short.mp4"""
import json, subprocess, numpy as np, soundfile as sf, imageio_ffmpeg
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
H = Path(__file__).parent; FF = imageio_ffmpeg.get_ffmpeg_exe(); FPS, W, HT, PW, PH = 30, 1080, 1920, 640, 1316; PX, PY = (W - PW) // 2, 470
E = json.load(open(H / "events.json")); BG, INK, SOFT, AMB = (20, 24, 27), (238, 240, 238), (165, 173, 177), (242, 177, 52)
font = lambda s, b=False: ImageFont.truetype("C:/Windows/Fonts/" + ("segoeuib.ttf" if b else "segoeui.ttf"), s)
at = lambda k, c=None: next(e["t"] for e in E if e["kind"] == k and (c is None or e.get("clip") == c))
stop = lambda c: next(e["t"] for e in E if e["kind"] == "tap" and e["t"] > at("record", c)); pick = [e["t"] for e in E if e["kind"] == "tap" and at("details") < e["t"] < at("history")][-2]
S = [(4.4, 6.9, "Tap record", "No internet permission, so recordings stay on the phone.")]   # start, end, headline, line
for c, h, s, h2, s2, a, b in (("speech", "Test 1: someone talking", "There's no engine here. Will it notice?", "No engine, no verdict", "It checks for an engine first.", 3.4, 3.4),
    ("diesel", "Test 2: a diesel idling", "Our first model was 99% sure this was knock.", "Now: closest to healthy", "Version 2 also learned from ordinary cars. It can still miss a fault.", 4.6, 4.4),
    ("triumph", "Test 3: a Triumph", "Nobody told us what condition it's in.", "It says knock. Is it right?", "Maybe not. 16 of 161 ordinary engine recordings still got this result.", 4.6, 5)):
    S += [(at("record", c), at("record", c) + a, h, s), (stop(c) - .6, at("result", c), h, s), (at("result", c), at("result", c) + b, h2, s2)]
S += [(pick - 1.2, pick + 3, "Add what the mechanic found", "Example entry. Real answers are what a better model needs."), (at("history"), at("history") + 2.6, "Every recording is kept", "Replay it or share it with a workshop.")]
def para(d, y, t, f, col, lh, w=940, cx=W // 2):
    L, c = [], ""
    for q in t.split():
        if d.textlength((c + " " + q).strip(), font=f) > w: L.append(c); c = q
        else: c = (c + " " + q).strip()
    for l in L + [c]: d.text((cx, y), l, font=f, fill=col, anchor="ma"); y += lh
    return y
def base(h, s):
    im = Image.new("RGB", (W, HT), BG); d = ImageDraw.Draw(im); y = para(d, 130, h, font(62, True), INK, 76); para(d, y + 10, s, font(38), SOFT, 50)
    para(d, 412, "Real app on an Android emulator. Clips fed into its microphone input.", font(25), SOFT, 32, 1000)
    d.rounded_rectangle((PX - 10, PY - 10, PX + PW + 9, PY + PH + 9), 40, fill=(52, 60, 65)); return im
def card(parts):
    im = Image.new("RGB", (W, HT), BG); d = ImageDraw.Draw(im)
    for y, t, s, b, c in parts: para(d, y, t, font(s, b), c, int(s * 1.36), 860)
    return im
TITLE = card([(640, "MotorNote", 128, True, AMB), (850, "Can a phone hear what's wrong with an engine?", 62, False, INK), (1060, "Prototype demo, version 2", 40, False, SOFT)])
END = card([(230, "Better, not finished", 84, True, AMB), (410, "Model tests, ordinary engines called faulty: 94 of 161 with version 1, 19 of 161 with version 2.", 48, False, INK), (640, "The cost: it finds fewer real knocks, 55 of 80 instead of 69.", 48, False, INK), (810, "Not tested on a real phone beside a real car. It can't diagnose a fault or say a car is safe to drive.", 48, False, INK),
    (1160, "Sounds, looped and level-adjusted: \"Diesel_start_idle2\" by phenoxy (Freesound 195451, CC BY). \"Triumph start and idle\" by lonemonk (107228, CC BY). Both via ESC-50. Speech: LibriSpeech (CC BY 4.0).", 28, False, SOFT)])
subprocess.run([FF, "-v", "error", "-i", str(H / "take.mp4"), "-vf", f"fps={FPS},scale={PW}:{PH}", "-f", "rawvideo", "-pix_fmt", "rgb24", str(H / "raw.rgb"), "-y"], check=True)
V = np.memmap(H / "raw.rgb", np.uint8, "r").reshape(-1, PH, PW, 3); m = V[:, PH // 2, PW // 2].astype(int); f0 = int(np.flatnonzero((m[:, 0] > 200) & (m[:, 1] < 80) & (m[:, 2] > 200))[0])
TS, ES, sr = 2.2, 7.0, 48000; full = np.zeros(int((at("end") + 5) * sr), np.float32)
for k in ("speech", "diesel", "triumph"):
    x, _ = sf.read(H / f"{k}.wav", dtype="float32"); a = at("record", k); x = x[:int((stop(k) - a) * 16000)]; x = np.interp(np.arange(len(x) * 3) / 3, np.arange(len(x)), x).astype(np.float32); x *= min(.09 / x.std(), .9 / abs(x).max()); i = int(a * sr); full[i:i + len(x)] += x
A = [np.zeros(int(TS * FPS) * sr // FPS, np.float32)]; N = [round((b - a) * FPS) for a, b, *_ in S]
for (a, *_), n in zip(S, N): c = full[int(a * sr):int(a * sr) + n * sr // FPS].copy(); f = np.linspace(0, 1, 1200); c[:1200] *= f; c[-1200:] *= f[::-1]; A.append(c)
A.append(np.zeros(int(ES * FPS) * sr // FPS, np.float32)); sf.write(H / "mix.wav", np.concatenate(A), sr); O = H / "MotorNote-short.mp4"
out = subprocess.Popen([FF, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{HT}", "-r", str(FPS), "-i", "-", "-i", str(H / "mix.wav"), "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(O)], stdin=subprocess.PIPE)
put = lambda im, n=1: [out.stdin.write(im.tobytes()) for _ in range(n)]
mask = Image.new("L", (PW, PH), 0); ImageDraw.Draw(mask).rounded_rectangle((0, 0, PW - 1, PH - 1), 32, fill=255); put(TITLE, int(TS * FPS))
for (a, b, h, s), n in zip(S, N):
    B = base(h, s)
    for i in range(n):
        t = a + i / FPS; im = B.copy(); p = Image.fromarray(np.asarray(V[min(len(V) - 1, f0 + round(t * FPS))]))
        for e in E:
            u = t - e["t"]
            if e["kind"] == "tap" and -.12 < u < .45:
                k = max(0, u) / .45; x, y, r = e["x"] * PW / 1080, e["y"] * PH / 2220, 20 + 32 * k; o = Image.new("RGBA", p.size); ImageDraw.Draw(o).ellipse((x - r, y - r, x + r, y + r), fill=(30, 110, 240, int(150 * (1 - k))), outline=(255, 255, 255, int(255 * (1 - k))), width=3); p = Image.alpha_composite(p.convert("RGBA"), o).convert("RGB")
        im.paste(p, (PX, PY), mask); put(im)
put(END, int(ES * FPS)); out.stdin.close(); out.wait(); V._mmap.close(); (H / "raw.rgb").unlink(); (H / "mix.wav").unlink()
print("seconds", TS + sum(N) / FPS + ES); c = [1] + list(TS + (np.cumsum(N) - np.array(N) * .3) / FPS) + [TS + sum(N) / FPS + 3]; sh = Image.new("RGB", (7 * 324, 2 * 576))
for i, t in enumerate(c): subprocess.run([FF, "-v", "error", "-y", "-ss", f"{t:.2f}", "-i", str(O), "-frames:v", "1", "-s", "324x576", str(H / "check.png")]); sh.paste(Image.open(H / "check.png"), (i % 7 * 324, i // 7 * 576))
sh.save(H / "check.png")
