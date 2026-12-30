"""Edit demo/take.mp4 into demo/MotorNote-demo.mp4 (1920x1080, 30 fps)."""
import json, subprocess, textwrap, numpy as np, soundfile as sf, imageio_ffmpeg
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
H = Path(__file__).parent; FF = imageio_ffmpeg.get_ffmpeg_exe(); FPS, W, HT = 30, 1920, 1080; PW, PH = 486, 1000; PX, PY = 190, 40
E = json.load(open(H / "events.json")); BG, INK, SOFT, AMB = (20, 24, 27), (238, 240, 238), (165, 173, 177), (242, 177, 52)
font = lambda s, b=False: ImageFont.truetype("C:/Windows/Fonts/" + ("segoeuib.ttf" if b else "segoeui.ttf"), s)
at = lambda k, c=None: next(e["t"] for e in E if e["kind"] == k and (c is None or e.get("clip") == c))
CAP = [(-9, "Open the app and tap record", "It needs the microphone. The app has no internet permission, so recordings stay on the phone."),
 (at("record", "speech"), "Test 1: someone talking", "No engine here. A good app should refuse to judge it."),
 (at("result", "speech"), "No engine, no verdict", "A separate check looks for an engine first. It rejected all 160 speech clips in testing."),
 (at("record", "diesel"), "Test 2: a diesel idling", "Our first model was 99% sure this was engine knock."),
 (at("result", "diesel"), "Now: closest to healthy", "Version 2 also learned from ordinary cars. This still doesn't rule out a fault, and the app says so."),
 (at("record", "idling"), "Test 3: a car idling", "The first model called this one knock too."),
 (at("result", "idling"), "No knock, but only just", "Just 52% healthy. Another recording of this car could go the other way."),
 (at("record", "triumph"), "Test 4: a Triumph", "An ordinary recording. Nobody told us what condition it was in."),
 (at("result", "triumph"), "It says knock. Is it right?", "Maybe not. 16 of 161 ordinary engine recordings still got this result in our tests."),
 (at("details"), "Add what the mechanic found", "Example entry. Confirmed answers like this are what a better model needs to learn from."),
 (at("history"), "Every recording is kept", "Replay it, compare it later or share it with a workshop.")]
def wrap(d, t, f, w):
    L, c = [], ""
    for q in t.split():
        if d.textlength((c + " " + q).strip(), font=f) > w: L.append(c); c = q
        else: c = (c + " " + q).strip()
    return L + [c]
def text(d, x, y, t, f, col, w, lh):
    for l in wrap(d, t, f, w): d.text((x, y), l, font=f, fill=col); y += lh
    return y
def base(h, s):
    im = Image.new("RGB", (W, HT), BG); d = ImageDraw.Draw(im); X = 840; d.text((X, 70), "MotorNote", font=font(34, True), fill=AMB)
    n = len(wrap(d, h, font(76, True), 940)); y = text(d, X, 400 - n * 45, h, font(76, True), INK, 940, 90); text(d, X, y + 26, s, font(40), SOFT, 900, 56)
    text(d, X, 940, "Real app on an Android emulator. Sound clips are fed into its microphone input.", font(25), SOFT, 1000, 36)
    d.rounded_rectangle((PX - 10, PY - 10, PX + PW + 9, PY + PH + 9), 34, fill=(52, 60, 65)); return im
def card(lines):
    im = Image.new("RGB", (W, HT), BG); d = ImageDraw.Draw(im); y = 0
    for t, size, bold, col, y in lines: text(d, 190, y, t, font(size, bold), col, 1540, int(size * 1.35))
    return im
TITLE = card([("MotorNote", 130, True, AMB, 330), ("Can a phone hear what's wrong with an engine?", 60, False, INK, 530), ("Prototype demo, version 2", 40, False, SOFT, 640)])
END = card([("Better, not finished", 96, True, AMB, 90),
 ("Model tests, ordinary engines called faulty: 94 of 161 with version 1, 19 of 161 with version 2.", 46, False, INK, 250),
 ("The cost: it finds fewer real knocks, 55 of 80 instead of 69.", 46, False, INK, 410),
 ("Not yet tested on a real phone beside a real car. It cannot diagnose a fault or tell you a car is safe to drive.", 46, False, INK, 510),
 ("Sounds, looped and level-adjusted: \"Diesel_start_idle2\" by phenoxy (Freesound 195451, CC BY). \"Car Engine Idling\" by jpkweli (154758, CC0). \"Triumph start and idle\" by lonemonk (107228, CC BY). All via ESC-50. Speech from LibriSpeech (CC BY 4.0).", 28, False, SOFT, 850)])
raw = subprocess.run([FF, "-v", "error", "-i", str(H / "take.mp4"), "-vf", f"fps={FPS},scale={PW}:{PH}", "-f", "rawvideo", "-pix_fmt", "rgb24", str(H / "raw.rgb"), "-y"], check=True)
V = np.memmap(H / "raw.rgb", np.uint8, "r").reshape(-1, PH, PW, 3); m = V[:, PH // 2, PW // 2].astype(int); f0 = int(np.flatnonzero((m[:, 0] > 200) & (m[:, 1] < 80) & (m[:, 2] > 200))[0]); print("frames", len(V), "sync frame", f0)
START, STOP, TS, ES = 1.5, at("end"), 3.5, 9.0
mask = Image.new("L", (PW, PH), 0); ImageDraw.Draw(mask).rounded_rectangle((0, 0, PW - 1, PH - 1), 26, fill=255); B = [base(h, s) for _, h, s in CAP]
sr = 48000; A = np.zeros(int((TS + STOP - START + ES) * sr) + sr, np.float32)
for k in ("speech", "diesel", "idling", "triumph"):
    x, _ = sf.read(H / f"{k}.wav", dtype="float32"); a = at("record", k); b = next(e["t"] for e in E if e["kind"] == "tap" and e["t"] > a); x = x[:int((b - a) * 16000)]; x = np.interp(np.arange(len(x) * 3) / 3, np.arange(len(x)), x).astype(np.float32)
    x *= min(.09 / x.std(), .9 / abs(x).max()); f = np.linspace(0, 1, 7200); x[:7200] *= f; x[-7200:] *= f[::-1]; i = int((TS + a - START) * sr); A[i:i + len(x)] += x
sf.write(H / "mix.wav", A, sr)
out = subprocess.Popen([FF, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{HT}", "-r", str(FPS), "-i", "-", "-i", str(H / "mix.wav"), "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(H / "MotorNote-demo.mp4")], stdin=subprocess.PIPE)
put = lambda im: out.stdin.write(im.tobytes())
for i in range(int(TS * FPS)): put(TITLE)
for i in range(int((STOP - START) * FPS)):
    t = START + i / FPS; c = max(j for j, q in enumerate(CAP) if q[0] <= t); im = B[c].copy()
    if 0 < t - CAP[c][0] < .3 and c: im = Image.blend(B[c - 1], B[c], (t - CAP[c][0]) / .3)
    p = Image.fromarray(np.asarray(V[min(len(V) - 1, f0 + round(t * FPS))]))
    for e in E:
        u = t - e["t"]
        if e["kind"] == "tap" and -.12 < u < .45:
            x, y = e["x"] * PW / 1080, e["y"] * PH / 2220; r = 16 + 26 * max(0, u) / .45; o = Image.new("RGBA", p.size); ImageDraw.Draw(o).ellipse((x - r, y - r, x + r, y + r), fill=(30, 110, 240, int(150 * (1 - max(0, u) / .45))), outline=(255, 255, 255, int(255 * (1 - max(0, u) / .45))), width=3); p = Image.alpha_composite(p.convert("RGBA"), o).convert("RGB")
    im.paste(p, (PX, PY), mask); put(im)
for i in range(int(ES * FPS)): put(END)
out.stdin.close(); out.wait(); V._mmap.close(); (H / "raw.rgb").unlink()
r = subprocess.run([FF, "-i", str(H / "MotorNote-demo.mp4")], capture_output=True, text=True).stderr; print(*[l.strip() for l in r.splitlines() if "Duration" in l or "Stream" in l], sep="\n")
T = lambda t: TS + t - START; S = [1] + [T(q[0] + 3) for q in CAP[1:]] + [T(at("bars") + 2), T(STOP) + 3]; sh = Image.new("RGB", (4 * 640, 4 * 360))
for i, t in enumerate(S):
    subprocess.run([FF, "-v", "error", "-y", "-ss", str(t), "-i", str(H / "MotorNote-demo.mp4"), "-frames:v", "1", "-s", "640x360", str(H / "f.png")]); sh.paste(Image.open(H / "f.png"), (i % 4 * 640, i // 4 * 360))
sh.save(H / "sheet.png"); (H / "f.png").unlink()
