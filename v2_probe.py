"""After the freeze; nothing is tuned on this. Held-out fault clips mixed into held-out garage cars: is the fault still heard on that recorder,
or did the model just learn 'garage microphone = healthy'?"""
import json, numpy as np, motornote as m, v2, external_data as X
from benchmark import audit
z = json.loads(v2.FZ.read_text()); rows, _ = audit("data/manifest.csv"); G = [m.read(p) for _, _, p in X.garage()["test"]]; G = [g for g in G if len(g) >= 4 * m.SR]; rng = np.random.default_rng(606); out = {}
nets = dict(v1=(m.restore("C-res-s606")[0], .6), v2=(v2.restore(z["variant"]), z["fault_threshold"]))
for lab, i in (("engine_knock", 1), ("misfire", 2)):
    F = [m.read(m.ROOT / "data_sealed" / r["file_name"]) for r in rows if r["split"] in ("test", "real_test") and r["synthetic"] == "False" and r["label"] == lab]
    for snr in (10, 0, -10):
        M = []
        for f in F: g = G[rng.integers(len(G))]; k = min(len(f), len(g)); a, b = f[:k] / (f[:k].std() + 1e-6), g[:k] / (g[:k].std() + 1e-6); w = a * 10 ** (snr / 20) + b; M.append((w / np.abs(w).max() * .5).astype(np.float32))
        for v, (n, t) in nets.items(): c = v2.call(m.predict(n, M), t); out[f"{v} {lab} {snr:+d} dB"] = f"right fault {int((c == i).sum())}/{len(M)}, healthy {int((c == 0).sum())}, unclear {int((c == -1).sum())}"
print(json.dumps(out, indent=1)); json.dump(out, open("reports/v2_probe.json", "w"), indent=1)
