"""App rule on the 40 ESC-50 'engine' clips (Freesound; outside the classifier's data; engine health unknown).
Clips are under 6 s, so the app's length rule is ignored. Gate folds 1-3 were gate training data; classifier never saw any of them."""
import csv, json, collections, numpy as np, torch, motornote as m
from gate import Gate
from frontend import windows
s = torch.load("runs/gate.pt", weights_only=False); g = Gate(s["big"]); g.load_state_dict(s["net"]); g.to(m.DEV).eval(); c, _ = m.restore("C-res-s606")
K = json.load(open("app/www/model/config.json")); E = m.ROOT / "external/esc50/ESC-50-master"; T = collections.Counter(); D = []
for r in csv.DictReader(open(E / "meta/esc50.csv")):
    if r["category"] != "engine": continue
    x = m.read(E / "audio" / r["filename"]); w = torch.from_numpy(windows(x)).to(m.DEV)
    with torch.no_grad(): L = c.fe.raw(w); p = c(w).softmax(1).mean(0).cpu().numpy(); e = g(w).sigmoid().mean().item()
    t = (L[:, 50:60].mean((1, 2)) - L[:, 22:40].mean((1, 2))).mean().item()
    v = "no_engine" if e < K["engine_threshold"] else "narrowband" if t < K["min_treble"] else "unclear" if p.max() < K["min_top"] else m.LABELS[p.argmax()]
    T[v] += 1; D.append(dict(file=r["filename"], verdict=v, p=[round(float(q), 3) for q in p]))
json.dump(dict(note=__doc__, counts=T, clips=D), open("reports/external_engine_check.json", "w"), indent=1); print(dict(T))
