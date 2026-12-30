"""Build app/www/model from local checkpoints and calibrate the app rule on validation audio only."""
import json, collections, numpy as np, torch, torch.nn as nn
from scipy.signal import butter, sosfilt
from pathlib import Path
import motornote as m, v2
from gate import Gate
from frontend import *
O = Path("app/www/model"); O.mkdir(parents=True, exist_ok=True); D = m.DEV
s = torch.load("runs/gate.pt", weights_only=False); g = Gate(s["big"]); g.load_state_dict(s["net"]); g.to(D).eval(); Z = json.loads(v2.FZ.read_text()); c = v2.restore(Z["variant"]); G = json.load(open("reports/gate.json"))
class Core(nn.Module):
    def __init__(q): super().__init__(); q.g = g.f; q.register_buffer("m", g.fe.mean[:, None].clone()); q.register_buffer("s", g.fe.std[:, None].clone())
    def forward(q, x): return q.g((x - q.m) / q.s).sigmoid()[:, 0]
torch.onnx.export(Core().cpu().eval(), torch.zeros(1, 64, 198), O / "gate.onnx", input_names=["log_mel"], output_names=["engine"], dynamic_axes={"log_mel": {0: "b"}, "engine": {0: "b"}}, opset_version=17); g.to(D)
class Cls(nn.Module):
    def __init__(q): super().__init__(); q.n = c.net; q.register_buffer("m", c.fe.mean[:, None].clone()); q.register_buffer("s", c.fe.std[:, None].clone())
    def forward(q, x): return q.n((x - q.m) / q.s).softmax(1)
torch.onnx.export(Cls().cpu().eval(), torch.zeros(1, 64, 198), O / "classifier.onnx", input_names=["log_mel"], output_names=["probabilities"], dynamic_axes={"log_mel": {0: "b"}, "probabilities": {0: "b"}}, opset_version=17); c.to(D)
np.concatenate([mel_matrix().ravel(), hann()]).astype("<f4").tofile(O / "frontend.bin")
@torch.no_grad()
def feats(x):
    w = torch.from_numpy(windows(x)).to(D); r = c.fe.raw(w); return c(w).softmax(1).mean(0).cpu().numpy(), g(w).sigmoid().mean().item(), (r[:, 50:60].mean((1, 2)) - r[:, 22:40].mean((1, 2))).mean().item()
R, X = m.load("validation"); lp = butter(8, 3400, fs=16000, output="sos"); F = [feats(x) for x in X]; N = [feats(sosfilt(lp, x).astype(np.float32)) for x in X]
hi, lo = np.array([f[2] for f in F]), np.array([f[2] for f in N])
print("treble original", np.quantile(hi, [0, .02, .05, .5]).round(2), "| 3.4 kHz low-passed", np.quantile(lo, [.05, .5, .95, 1]).round(2))
cut_ = min(np.linspace(-14, 0, 141), key=lambda t: (hi < t).mean() * 2 + (lo >= t).mean())
cfg = dict(model="v2-" + Z["variant"], labels=list(m.LABELS), engine_threshold=G["threshold"], min_treble=round(float(cut_), 1), min_top=Z["fault_threshold"], min_seconds=6, min_level_db=-55, max_clipped=0.002)
json.dump(cfg, open(O / "config.json", "w"), indent=1); rep = dict(config=cfg, narrowband_flagged=f"{int((lo < cut_).sum())}/{len(lo)}", originals_flagged=f"{int((hi < cut_).sum())}/{len(hi)}")
for src in ("all", "huggingface", "audioset", "revix"):
    T = collections.Counter()
    for r, (p, e, t) in zip(R, F):
        if src in ("all", r["source_dataset"]): T["abstain" if e < cfg["engine_threshold"] or t < cut_ or p.max() < cfg["min_top"] else "right" if m.LABELS[p.argmax()] == r["label"] else "wrong"] += 1
    rep[src] = dict(T)
miss = [m.LABELS[p.argmax()] for r, (p, e, t) in zip(R, F) if r["label"] != "healthy" and not (e < cfg["engine_threshold"] or t < cut_ or p.max() < cfg["min_top"])]
rep["fault_tagged_shown_as_healthy"] = f"{miss.count('healthy')}/{sum(r['label'] != 'healthy' for r in R)}"
json.dump(rep, open("reports/app_rule_validation.json", "w"), indent=1); print(json.dumps(rep, indent=1))
# the app's real use case: phone recordings of idling engines (Hugging Face source)
t = collections.Counter()
for r, (p, e, q) in zip(R, F):
    if r["source_dataset"] == "huggingface": t[r["label"] + " -> " + ("abstain" if e < cfg["engine_threshold"] or q < cut_ or p.max() < cfg["min_top"] else m.LABELS[p.argmax()])] += 1
rep["phone_recordings"] = dict(sorted(t.items())); json.dump(rep, open("reports/app_rule_validation.json", "w"), indent=1); print(rep["phone_recordings"])
