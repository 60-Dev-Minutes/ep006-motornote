"""Descriptive metrics from the frozen one-shot predictions. No model is run or chosen here."""
import csv, json, collections, math, random, numpy as np
from benchmark import LABELS, audit, score
rows, _ = audit("data/manifest.csv"); by = {r["file_name"]: r for r in rows}; A = json.load(open("reports/leakage_audit.json"))
rd = lambda p: {r["file_name"]: np.array([float(r[l]) for l in LABELS]) for r in csv.DictReader(open(p))}
def wilson(k, n, z=1.96): p = k / n; c = p + z*z/2/n; h = z * math.sqrt(p*(1-p)/n + z*z/4/n/n); return [round((c-h)/(1+z*z/n), 3), round((c+h)/(1+z*z/n), 3)]
out = {}; Pm = {}
for k in ("baseline", "candidate"):
    P = rd(f"results/{k}.csv"); Pm[k] = P; y = [LABELS.index(by[f]["label"]) for f in P]; p = [int(v.argmax()) for v in P.values()]; s = score(y, p); m = s["actual_rows"]
    pr = np.stack(list(P.values())); conf = pr.max(1); ok = np.array(y) == np.array(p); b = np.minimum((conf * 10).astype(int), 9)
    rt = rd(f"results/{k}_real_test38.csv"); hit = sum(v.argmax() == 1 for v in rt.values()); mx = rd(f"results/{k}_mixed154.csv")
    out[k] = dict(balanced_accuracy=float(np.mean([c["recall"] for c in s["by_label"].values()])), healthy_false_alert=f"{53-m[0][0]}/53", knock_called_healthy=f"{m[1][0]}/42", misfire_called_healthy=f"{m[2][0]}/16",
        ece10=float(sum(abs(conf[b == i].mean() - ok[b == i].mean()) * (b == i).mean() for i in range(10) if (b == i).any())), log_loss=float(-np.log(pr[range(len(y)), y] + 1e-12).mean()),
        real_test_knock=dict(hits=int(hit), of=38, wilson95=wilson(hit, 38)), mixed154_macro_f1=score([LABELS.index(by[f]["label"]) for f in mx], [int(v.argmax()) for v in mx.values()])["macro_f1"],
        by_source={" / ".join(q): n for q, n in sorted(collections.Counter((by[f]["source_dataset"], by[f]["label"], LABELS[v.argmax()]) for f, v in P.items()).items())})
F = list(Pm["baseline"]); y = [LABELS.index(by[f]["label"]) for f in F]
out["source_only_rule"] = score(y, [{"revix": 0, "audioset": 1, "huggingface": 2}[by[f]["source_dataset"]] for f in F])
# bootstrap again after merging test clips the audit found related
g = {f: by[f]["group"] for f in F}
for m in A["groups"].values():
    t = [f for f in m if f in g]
    for f in t: g[f] = g[t[0]]
bl = collections.defaultdict(list); [bl[g[f]].append(i) for i, f in enumerate(F)]; bl = list(bl.values()); rng = random.Random(606); d = []
q = {k: [int(Pm[k][f].argmax()) for f in F] for k in Pm}
for _ in range(5000):
    ix = [i for b in rng.choices(bl, k=len(bl)) for i in b]; yy = [y[i] for i in ix]
    if len(set(yy)) == 3: d.append(score(yy, [q["candidate"][i] for i in ix])["macro_f1"] - score(yy, [q["baseline"][i] for i in ix])["macro_f1"])
out["ci95_with_audited_groups"] = [round(float(v), 4) for v in np.quantile(d, [.025, .975])]; out["groups"] = len(bl)
json.dump(out, open("results/extra_metrics.json", "w"), indent=1); print(json.dumps(out, indent=1))
