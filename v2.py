"""Reliability retrain (v2). PROTOCOL, fixed before any v2 model was trained:
- Training adds ordinary engines as 'healthy' (weak label: nobody inspected them): garage block 1 and FSD50K uploaders in the train share.
- Selection score S = mean(macro F1 on the 103 clean KweriMoto validation clips, share of garage validation not called a fault, share of FSD validation
  not called a fault). Seed 606. At most 5 variants. The fault threshold is then set on validation only: smallest t with <=5% ordinary false alarms.
- Final tests, opened once after freezing: garage block 3 (80 cars), FSD test uploaders, all 40 ESC-50 engines (their uploaders never train), and for lost
  sensitivity the KweriMoto test and 38 extra knocks. KweriMoto test was already opened for v1, so its v2 result is descriptive and earns no medal.
usage: v2.py train VARIANT... | v2.py freeze VARIANT | v2.py test"""
import sys, json, re, csv, copy, hashlib, collections, time, numpy as np, torch, torch.nn.functional as F
import motornote as m, external_data as X
from benchmark import audit
from frontend import *
D = m.DEV; ROOT = m.ROOT; OUT = ROOT / "runs/v2"; FZ = ROOT / "reports/v2_freeze.json"
BASE = dict(arch="res", mix=0.0, band=False, epochs=50, steps=40, lr=1e-3, wd=1e-2, ema=.99)
VAR = {"data": {}, "mix": dict(mix=.6), "mix-band": dict(mix=.6, band=True), "mix-band-ds": dict(mix=.6, band=True, arch="ds"), "mix-band-r18": dict(mix=.6, band=True, arch="resnet18", lr=3e-4)}
FAULTY = re.compile(r"knock|misfir|broken|fault|dying|failed|backfir|refriger|fridge|dishwash|drill|weed|washer|sewing", re.I)
def fsd():
    esc = {l.split(") by ")[-1].rsplit(" [", 1)[0].strip().lower() for l in open(X.X / "esc50/ESC-50-master/LICENSE", encoding="utf-8") if ") by " in l}; I = {}; S = collections.defaultdict(list)
    for s in ("dev", "eval"): I |= json.load(open(X.X / f"fsd/{s}_clips_info_FSD50K.json", encoding="utf-8"))
    for r in X.fsd_rows():
        L = set(r["labels"])
        if not L & {"Idling", "Engine_starting", "Car"} or L & {"Car_passing_by", "Accelerating_and_revving_and_vroom", "Race_car_and_auto_racing", "Traffic_noise_and_roadway_noise", "Animal", "Mechanisms", "Domestic_sounds_and_home_sounds", "Vehicle_horn_and_car_horn_and_honking", "Tools"}: continue
        if FAULTY.search(r["title"] + " " + I[r["id"]].get("description", "") + " ".join(I[r["id"]].get("tags", []))): continue
        h = int(hashlib.sha256(r["user"].lower().encode()).hexdigest(), 16) % 100; k = "train" if h < 60 else "validation" if h < 75 else "test"
        if k != "test" and r["user"].lower() in esc: continue
        S[k].append(X.X / f"fsd/clips/{r['id']}.wav")
    return S
def ordinary(split): return dict(garage=[m.read(p) for _, _, p in X.garage()[split]], fsd=[m.read(p)[:30 * SR] for p in fsd()[split]])
def bandlimit(w, rng):
    B = len(w); S = torch.fft.rfft(w); k = torch.fft.rfftfreq(WIN, 1 / SR).to(w)
    lo = torch.tensor(rng.uniform(20, 200, (B, 1)), device=w.device); hi = torch.tensor(np.where(rng.random((B, 1)) < .4, rng.uniform(3500, 7800, (B, 1)), 9000), device=w.device)
    return torch.fft.irfft(S / (1 + (lo / k.clamp(min=1)) ** 4).sqrt() / (1 + (k / hi) ** 12).sqrt(), WIN).float()
def spec(P): return float((P.argmax(1) == 0).mean())
def train(name):
    c = BASE | VAR[name]; torch.manual_seed(606); t0 = time.time(); R, T = m.load("train"); VR, VX = m.load("validation"); keep = [i for i, r in enumerate(VR) if r["clean"]]; VR = [VR[i] for i in keep]; VX = [VX[i] for i in keep]
    O, V = ordinary("train"), ordinary("validation"); H = {s: [x for r, x in zip(R, T) if r["label"] == "healthy" and r["source_dataset"] == s] for s in ("revix", "huggingface")} | O; H = [v for v in H.values()]
    K, Z = [[x for r, x in zip(R, T) if r["label"] == l] for l in ("engine_knock", "misfire")]; print(name, "healthy pools", [len(h) for h in H], "knock", len(K), "misfire", len(Z), "val", len(V["garage"]), len(V["fsd"]), flush=True)
    n = m.Net(c["arch"]).to(D); A = [x for h in H for x in h] + K + Z; q = [n.fe.raw(torch.from_numpy(windows(x)).to(D)).cpu() for x in A[::2]]; q = torch.cat(q); n.fe.mean.copy_(q.mean((0, 2))); n.fe.std.copy_(q.std((0, 2)))
    e = copy.deepcopy(n); opt = torch.optim.AdamW(n.parameters(), c["lr"], weight_decay=c["wd"]); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, c["epochs"]); best = (-1,); y = torch.tensor([0] * 24 + [1] * 12 + [2] * 12, device=D); hist = []
    for ep in range(1, c["epochs"] + 1):
        rng = np.random.default_rng([606, ep]); torch.manual_seed(606000 + ep); n.train(); pick = lambda L: L[rng.integers(len(L))]; crop = lambda x: cut(x, int(rng.integers(0, max(1, len(x) - WIN + 1)))); norm = lambda x: x / (x.std() + 1e-5)
        for _ in range(c["steps"]):
            W = [crop(pick(H[j % len(H)])) for j in range(24)] + [crop(pick(K)) for _ in range(12)] + [crop(pick(Z)) for _ in range(12)]
            for j in range(48):  # ordinary-engine background under every class, so the recording chain no longer reveals the label
                if rng.random() < c["mix"]: g = W[j].std() + 1e-5; w = norm(W[j]) + norm(crop(pick(pick(H)))) * 10 ** (-rng.uniform(0, 15) / 20); W[j] = norm(w) * g
            w = m.augment(torch.from_numpy(np.stack(W).astype(np.float32)).to(D), rng); w = bandlimit(w, rng) if c["band"] else w
            loss = F.cross_entropy(n.net(m.mask(n.fe(w), rng)), y, label_smoothing=.05); opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                for a, b in zip(e.state_dict().values(), n.state_dict().values()): a.lerp_(b, 1 - c["ema"]) if a.is_floating_point() else a.copy_(b)
        sch.step()
        if ep % 2 == 0:
            P, G, Q = m.predict(e, VX), m.predict(e, V["garage"]), m.predict(e, V["fsd"]); f = m.f1(VR, P); s = (f["macro_f1"] + spec(G) + spec(Q)) / 3; hist.append((ep, s))
            if s > best[0]: best = (s, ep, f["macro_f1"], spec(G), spec(Q), f["actual_rows"]); OUT.mkdir(exist_ok=True); torch.save(dict(cfg=c, net=e.state_dict()), OUT / f"{name}.pt")
    r = dict(run="v2-" + name, S=best[0], epoch=best[1], km_val_f1=best[2], garage_ok=best[3], fsd_ok=best[4], km_rows=best[5], seconds=round(time.time() - t0), cfg=c); print(json.dumps(r), flush=True)
    with open(ROOT / "reports/v2_ledger.jsonl", "a") as fh: fh.write(json.dumps(r) + "\n")
def restore(name): k = torch.load(OUT / f"{name}.pt", weights_only=False, map_location=D); n = m.Net(k["cfg"]["arch"], False).to(D); n.load_state_dict(k["net"]); return n.eval()
def call(P, t): return np.where(P[:, 1:].max(1) >= t, P[:, 1:].argmax(1) + 1, np.where(P[:, 0] >= .5, 0, -1))  # -1 = no clear match
def freeze(name):
    assert not FZ.exists(); n = restore(name); V = ordinary("validation"); O = m.predict(n, V["garage"] + V["fsd"]); VR, VX = m.load("validation"); P = m.predict(n, VX); t = next(t for t in np.arange(.5, 1, .01) if (O[:, 1:].max(1) >= t).mean() <= .05); y = np.array([m.LABELS.index(r["label"]) for r in VR]); k = call(P, t)
    r = dict(variant=name, frozen_at=m.now(), sha256=m.sha(OUT / f"{name}.pt"), fault_threshold=round(float(t), 2), validation=dict(ordinary_false_alarms=f"{int((call(O, t) > 0).sum())}/{len(O)}", knock=f"{int((k[y == 1] == 1).sum())}/{(y == 1).sum()}", misfire=f"{int((k[y == 2] == 2).sum())}/{(y == 2).sum()}", healthy_called_fault=f"{int((k[y == 0] > 0).sum())}/{(y == 0).sum()}")); FZ.write_text(json.dumps(r, indent=1)); print(json.dumps(r, indent=1))
def test():
    z = json.loads(FZ.read_text()); o = ROOT / "reports/v2_test.json"; assert not o.exists(), "already opened"; assert m.sha(OUT / f"{z['variant']}.pt") == z["sha256"]
    rows, _ = audit(ROOT / "data/manifest.csv"); R = [r for r in rows if r["split"] in ("test", "real_test") and r["synthetic"] == "False"]; KX = [m.read(ROOT / "data_sealed" / r["file_name"]) for r in R]; G = X.garage()["test"]
    E = X.X / "esc50/ESC-50-master"; S = {"garage petrol": [m.read(p) for _, f, p in G if f == "Petrol"], "garage diesel": [m.read(p) for _, f, p in G if f == "Diesel"], "fsd50k": ordinary("test")["fsd"], "esc50": [m.read(E / "audio" / r["filename"]) for r in csv.DictReader(open(E / "meta/esc50.csv")) if r["category"] == "engine"]}; res = {}
    for name, n, t in (("v1", m.restore("C-res-s606")[0], .6), ("v2", restore(z["variant"]), z["fault_threshold"])):
        q = res[name] = {}
        for k, x in S.items(): c = call(m.predict(n, x), t); q[k] = dict(n=len(x), knock=int((c == 1).sum()), misfire=int((c == 2).sum()), healthy=int((c == 0).sum()), unclear=int((c == -1).sum()))
        P = m.predict(n, KX); c = call(P, t); y = np.array([m.LABELS.index(r["label"]) for r in R]); a = np.array([r["split"] == "test" for r in R])
        q["kwerimoto test argmax"] = m.f1([r for r in R if r["split"] == "test"], P[a]); q["kwerimoto test rule rows (healthy,knock,misfire,unclear)"] = [[int(((c == j) & (y == i) & a).sum()) for j in (0, 1, 2, -1)] for i in range(3)]; q["extra knock"] = f"{int((c[~a] == 1).sum())}/38, called healthy {int((c[~a] == 0).sum())}"
    o.write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
if __name__ == "__main__": {"train": lambda: [train(v) for v in sys.argv[2:]], "freeze": lambda: freeze(sys.argv[2]), "test": test}[sys.argv[1]]()
