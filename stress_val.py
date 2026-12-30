"""Validation-only stress tests: matched duration, recording quality, source confusion. usage: stress_val.py RUN..."""
import sys, json, collections, numpy as np
from scipy.signal import butter, sosfilt, resample_poly
import motornote as m
R, X = m.load("validation"); ix = [i for i, r in enumerate(R) if r["clean"]]; R = [R[i] for i in ix]; X = [X[i] for i in ix]
def noise(x, snr, i):
    z = np.random.default_rng([606, i]).standard_normal(len(x)).astype(np.float32); return x + z * np.sqrt((x**2).mean() + 1e-12) * 10 ** (-snr / 20)
lp = butter(6, 3400, fs=16000, output="sos"); hp = butter(2, 300, "high", fs=16000, output="sos")
C = {"original": lambda x, i: x, "centre 2 s only": lambda x, i: x[max(0, len(x)//2 - 16000):][:32000], "gain -20 dB": lambda x, i: x * .1,
     "noise 20 dB SNR": lambda x, i: noise(x, 20, i), "noise 10 dB SNR": lambda x, i: noise(x, 10, i),
     "low-pass 3.4 kHz": lambda x, i: sosfilt(lp, x).astype(np.float32), "phone band 300-3400": lambda x, i: sosfilt(hp, sosfilt(lp, x)).astype(np.float32)}
out = {}
for run in sys.argv[1:]:
    n, _ = m.restore(run); o = out[run] = {}
    for k, f in C.items():
        P = m.predict(n, [f(x, i) for i, x in enumerate(X)]); s = m.f1(R, P); o[k] = dict(macro_f1=s["macro_f1"], rows=s["actual_rows"])
        if k == "original":
            c = collections.Counter((r["source_dataset"], r["label"], m.LABELS[p.argmax()]) for r, p in zip(R, P)); o["by_source"] = {" / ".join(q): v for q, v in sorted(c.items())}
            h = [i for i, r in enumerate(R) if r["source_dataset"] == "huggingface"]; o["hf_healthy_vs_misfire_balanced_acc"] = float(np.mean([np.mean([P[i].argmax() == m.LABELS.index(l) for i in h if R[i]["label"] == l]) for l in ("healthy", "misfire")]))
    print(run, {k: round(v["macro_f1"], 3) for k, v in o.items() if isinstance(v, dict) and "macro_f1" in v}, "HF balanced acc", round(o["hf_healthy_vs_misfire_balanced_acc"], 3))
json.dump(out, open("reports/stress_validation.json", "w"), indent=1)
