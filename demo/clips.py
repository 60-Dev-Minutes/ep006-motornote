"""Four openly licensed clips, looped with a crossfade to 14 s, written to demo/*.wav, with the expected offline verdict."""
import sys, numpy as np, soundfile as sf
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1])); import json, motornote as m, v2
E = m.ROOT / "external/esc50/ESC-50-master/audio"; L = m.ROOT / "external/libri/LibriSpeech/dev-clean/1272/128104"
def loop(x, n=14 * 16000, f=1600):
    y = x.copy(); r = np.sin(np.linspace(0, np.pi / 2, f)).astype(np.float32)
    while len(y) < n: y[-f:] = y[-f:] * r[::-1] + x[:f] * r; y = np.concatenate([y, x[f:]])
    return y[:n]
net = v2.restore(json.loads(v2.FZ.read_text())["variant"]); old = m.restore("C-res-s606")[0]
for k, x in dict(speech=np.concatenate([m.read(L / f"1272-128104-000{i}.flac") for i in range(4)]), diesel=m.read(E / "4-195451-A-44.wav"), idling=m.read(E / "3-154758-A-44.wav"), triumph=m.read(E / "2-107228-A-44.wav")).items():
    x = loop(x); x = x * min(1, .7 / abs(x).max()); sf.write(m.ROOT / f"demo/{k}.wav", x, 16000, subtype="PCM_16"); print(k, "v1", m.predict(old, [x[:9 * 16000]])[0].round(2), "v2", m.predict(net, [x[:9 * 16000]])[0].round(2), "peak", abs(x).max().round(2))
