"""The complete app rule (gate, treble, v2 classifier; length rule ignored) on the final test sets. Descriptive; nothing tuned here."""
import csv, json, collections, numpy as np, torch, motornote as m, v2, external_data as X
from gate import Gate
from benchmark import audit
from frontend import windows
K = json.load(open("app/www/model/config.json")); s = torch.load("runs/gate.pt", weights_only=False); g = Gate(s["big"]); g.load_state_dict(s["net"]); g.to(m.DEV).eval(); c = v2.restore(json.loads(v2.FZ.read_text())["variant"])
def verdict(x):
    w = torch.from_numpy(windows(x)).to(m.DEV)
    with torch.no_grad(): L = c.fe.raw(w); p = c(w).softmax(1).mean(0).cpu().numpy(); e = g(w).sigmoid().mean().item()
    t = (L[:, 50:60].mean((1, 2)) - L[:, 22:40].mean((1, 2))).mean().item()
    return "no_engine" if e < K["engine_threshold"] else "muffled" if t < K["min_treble"] else "unclear" if p.max() < K["min_top"] else m.LABELS[p.argmax()]
rows, _ = audit("data/manifest.csv"); E = X.X / "esc50/ESC-50-master"; S = {"garage cars": [m.read(p) for _, _, p in X.garage()["test"]], "fsd50k engines": v2.ordinary("test")["fsd"], "esc50 engines": [m.read(E / "audio" / r["filename"]) for r in csv.DictReader(open(E / "meta/esc50.csv")) if r["category"] == "engine"]}
for l in m.LABELS: S["kwerimoto test " + l] = [m.read(m.ROOT / "data_sealed" / r["file_name"]) for r in rows if r["split"] == "test" and r["label"] == l and r["synthetic"] == "False"]
S["kwerimoto test healthy, phone source only"] = [m.read(m.ROOT / "data_sealed" / r["file_name"]) for r in rows if r["split"] == "test" and r["label"] == "healthy" and r["source_dataset"] == "huggingface"]
S["extra knock"] = [m.read(m.ROOT / "data_sealed" / r["file_name"]) for r in rows if r["split"] == "real_test"]
out = {k: dict(n=len(v), **collections.Counter(map(verdict, v))) for k, v in S.items()}; print(json.dumps(out, indent=0)); json.dump(out, open("reports/app_check_v2.json", "w"), indent=1)
