"""MotorNote EP006 research CLI: prepare | train | freeze | evaluate | export. Run `python motornote.py -h`."""
import argparse, csv, datetime, hashlib, json, os, time
from pathlib import Path
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np, soundfile as sf, torch, torch.nn as nn, torch.nn.functional as F
from benchmark import LABELS, audit, score
from frontend import LogMel, WIN, SR, windows, cut
from models import build
ROOT = Path(__file__).parent; DEV = "cuda" if torch.cuda.is_available() else "cpu"
CODE = ["frontend.py", "models.py", "motornote.py", "benchmark.py", "audit_data.py", "fetch.py"]
now = lambda: datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
torch.backends.cudnn.benchmark = False; torch.use_deterministic_algorithms(True, warn_only=True)

BASE = dict(arch="b0", aug=False, synth=0.0, lr=1e-3, wd=1e-4, epochs=40, patience=8, warm_freeze=0, cosine=False, smooth=0.0, mixup=0.0, ema=0.0)
ARMS = {  # each entry: controlled change against its parent
    "B0": {},
    "A": dict(aug=True, epochs=80, patience=16),
    "B": dict(aug=True, epochs=80, patience=16, synth=0.25),
    "C-res": dict(arch="res", aug=True, epochs=80, patience=16),
    "C-res-att": dict(arch="res:att", aug=True, epochs=80, patience=16),
    "C-res-top": dict(arch="res:top", aug=True, epochs=80, patience=16),
    "C-ds": dict(arch="ds", aug=True, epochs=80, patience=16),
    "D-mnv3": dict(arch="mnv3s", aug=True, epochs=60, patience=16, lr=5e-4, wd=1e-2, warm_freeze=3, cosine=True),
    "D-r18": dict(arch="resnet18", aug=True, epochs=60, patience=16, lr=3e-4, wd=1e-2, warm_freeze=3, cosine=True),
    # final four fits, chosen after the first eight validation results
    "F-res-ema": dict(arch="res", aug=True, epochs=100, patience=30, cosine=True, wd=1e-2, ema=0.98),
    "F-res-ema-mix": dict(arch="res", aug=True, epochs=100, patience=30, cosine=True, wd=1e-2, ema=0.98, mixup=0.3),
    "F-res-ema-mix-syn": dict(arch="res", aug=True, epochs=100, patience=30, cosine=True, wd=1e-2, ema=0.98, mixup=0.3, synth=0.25),
    "F-r18-ema-mix": dict(arch="resnet18", aug=True, epochs=60, patience=20, lr=3e-4, wd=1e-2, warm_freeze=3, cosine=True, ema=0.98, mixup=0.3),
}

def load(split, synthetic=False):
    """Visible splits only; sealed audio is reachable solely through evaluate()."""
    assert split in ("train", "validation")
    rows, _ = audit(ROOT / "data/manifest.csv"); A = json.loads((ROOT / "reports/leakage_audit.json").read_text())
    drop = set(A["purge_train"]) if split == "train" else set()
    R = [r for r in rows if r["split"] == split and (r["synthetic"] == "True") == synthetic and r["file_name"] not in drop]
    rel = set(A["validation_related_to_test"])
    for r in R: r["clean"] = r["file_name"] not in rel
    return R, [read(ROOT / "data" / r["file_name"]) for r in R]

def read(p):
    x, sr = sf.read(p, dtype="float32", always_2d=True); x = x.mean(1)
    if sr != SR:
        from scipy.signal import resample_poly; g = np.gcd(sr, SR); x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    assert np.isfinite(x).all(); return x

def augment(w, rng):
    """Waveform augmentation on GPU: room response, coloured noise, gain. No pitch or speed change."""
    B, n = w.shape; g = torch.Generator(device=w.device).manual_seed(int(rng.integers(2**31)))
    t = torch.arange(3200, device=w.device) / SR
    rt = torch.from_numpy(rng.uniform(.03, .15, (B, 1)).astype(np.float32)).to(w)
    ir = torch.randn(B, 3200, generator=g, device=w.device) * torch.exp(-t * 6.9 / rt) * torch.from_numpy(rng.uniform(0, .3, (B, 1)).astype(np.float32)).to(w)
    ir[:, 0] = 1; ir[torch.from_numpy(rng.random(B) < .5).to(w.device), 1:] = 0
    N = n + 4096; w2 = torch.fft.irfft(torch.fft.rfft(w, N) * torch.fft.rfft(ir, N), N)[:, :n]
    k = torch.fft.rfftfreq(n, 1 / SR).to(w).clamp(min=30); tilt = torch.from_numpy(rng.uniform(0, 1, (B, 1)).astype(np.float32)).to(w)
    z = torch.fft.irfft(torch.fft.rfft(torch.randn(B, n, generator=g, device=w.device)) * k[None] ** (-tilt), n)
    rms = lambda q: q.pow(2).mean(1, keepdim=True).sqrt() + 1e-8
    snr = torch.from_numpy(rng.uniform(5, 40, (B, 1)).astype(np.float32)).to(w)
    w2 = w2 + z / rms(z) * rms(w2) * 10 ** (-snr / 20) * torch.from_numpy((rng.random((B, 1)) < .5).astype(np.float32)).to(w)
    # gentle random spectral tilt/EQ imitates different microphones and recording chains
    eq = torch.from_numpy(rng.uniform(-6, 6, (B, 6)).astype(np.float32)).to(w)
    curve = F.interpolate(eq[:, None], size=n // 2 + 1, mode="linear", align_corners=True)[:, 0]
    w2 = torch.fft.irfft(torch.fft.rfft(w2) * 10 ** (curve / 20), n)
    return w2 * torch.from_numpy(10 ** (rng.uniform(-12, 6, (B, 1)) / 20).astype(np.float32)).to(w)

def mask(m, rng):
    for b in range(len(m)):
        for _ in range(2):
            f, s = int(rng.integers(0, 9)), int(rng.integers(0, 56)); m[b, s:s + f] = 0
    return m

class Net(nn.Module):
    def __init__(self, arch, pretrained=True): super().__init__(); self.fe = LogMel(); self.net = build(arch, pretrained)
    def forward(self, w): return self.net(self.fe(w))

@torch.no_grad()
def predict(net, X):
    """Clip probabilities = mean of window softmax."""
    net.eval(); W = [windows(x) for x in X]; n = [len(w) for w in W]; W = np.concatenate(W)
    P = torch.cat([net(torch.from_numpy(W[i:i + 128]).to(DEV)).softmax(1).double().cpu() for i in range(0, len(W), 128)]).numpy()
    e = np.cumsum([0] + n); return np.stack([P[a:b].mean(0) for a, b in zip(e, e[1:])])

def f1(R, P, keep=None):
    ix = [i for i, r in enumerate(R) if keep is None or keep(r)]
    return score([LABELS.index(R[i]["label"]) for i in ix], [int(P[i].argmax()) for i in ix])

def train(run, cfg, seed, log=True):
    d = ROOT / "runs" / f"{run}-s{seed}"; d.mkdir(parents=True, exist_ok=True)
    if (d / "result.json").exists(): return json.loads((d / "result.json").read_text())
    t0 = time.time(); torch.manual_seed(seed); np.random.seed(seed)
    R, X = load("train"); VR, VX = load("validation"); y = np.array([LABELS.index(r["label"]) for r in R])
    SX = load("train", True)[1] if cfg["synth"] else []
    net = Net(cfg["arch"]).to(DEV)
    M = torch.cat([net.fe.raw(torch.from_numpy(windows(x)).to(DEV)) for x in X]); net.fe.mean.copy_(M.mean((0, 2))); net.fe.std.copy_(M.std((0, 2))); del M
    cw = torch.tensor(len(y) / (3 * np.bincount(y, minlength=3)), dtype=torch.float32, device=DEV)
    opt = torch.optim.AdamW(net.parameters(), cfg["lr"], weight_decay=cfg["wd"])
    import copy; ema = copy.deepcopy(net) if cfg.get("ema") else None
    st = dict(epoch=0, best=-1., best_ep=0, hist=[], secs=0.)
    if (d / "last.pt").exists():
        s = torch.load(d / "last.pt", weights_only=False); net.load_state_dict(s["net"]); opt.load_state_dict(s["opt"]); st = s["st"]
        if ema: ema.load_state_dict(s["ema"])
    (d / "config.json").write_text(json.dumps(dict(run=run, seed=seed, **cfg, code={c: sha(ROOT / c) for c in CODE[:3]}, train=len(R), synthetic=len(SX)), indent=1))
    torch.cuda.reset_peak_memory_stats() if DEV == "cuda" else None
    nb = 32 - round(32 * cfg["synth"])
    while st["epoch"] < cfg["epochs"] and st["epoch"] - st["best_ep"] < cfg["patience"]:
        ep = st["epoch"] + 1; rng = np.random.default_rng([seed, ep]); torch.manual_seed(seed * 1000 + ep)  # stateless RNG => exact resume
        if cfg["cosine"]:
            for g in opt.param_groups: g["lr"] = cfg["lr"] * .5 * (1 + np.cos(np.pi * (ep - 1) / cfg["epochs"]))
        fz = ep <= cfg["warm_freeze"]
        for n, p in net.net.named_parameters(): p.requires_grad_(not fz or n.startswith(("head", "p.")))
        net.train(); net.net.f.eval() if fz else None
        o = rng.permutation(len(X)); L = []
        crop = lambda x: cut(x, int(rng.integers(0, max(1, len(x) - WIN + 1))))
        for i in range(0, len(o), nb):
            b = o[i:i + nb]
            if len(b) < 2: continue
            w = [crop(X[j]) for j in b]; t = list(y[b])
            if SX:
                q = rng.choice(len(SX), max(1, len(b) * (32 - nb) // nb), replace=False); w += [crop(SX[j]) for j in q]; t += [1] * len(q)
            w = torch.from_numpy(np.stack(w)).to(DEV); t = torch.tensor(np.array(t), device=DEV)
            m = net.fe(augment(w, rng) if cfg["aug"] else w)
            if cfg["aug"]: m = mask(m, rng)
            if cfg["mixup"]:
                lam = float(rng.beta(cfg["mixup"], cfg["mixup"])); q = torch.from_numpy(rng.permutation(len(t))).to(DEV); m = lam * m + (1 - lam) * m[q]
                t = F.one_hot(t, 3).float(); t = lam * t + (1 - lam) * t[q]
            loss = F.cross_entropy(net.net(m), t, weight=cw, label_smoothing=cfg["smooth"])
            assert torch.isfinite(loss); opt.zero_grad(); loss.backward(); opt.step(); L.append(loss.item())
            if ema:
                with torch.no_grad():
                    for a, b_ in zip(ema.state_dict().values(), net.state_dict().values()):
                        if a.is_floating_point(): a.lerp_(b_, 1 - cfg["ema"])
                        else: a.copy_(b_)
        ev = ema or net; P = predict(ev, VX); c = f1(VR, P, lambda r: r["clean"]); a = f1(VR, P)
        st["epoch"] = ep; st["hist"].append(dict(epoch=ep, loss=float(np.mean(L)), val=c["macro_f1"], val_all=a["macro_f1"]))
        if c["macro_f1"] > st["best"]: st["best"], st["best_ep"] = c["macro_f1"], ep; torch.save(dict(cfg=cfg, net=ev.state_dict(), epoch=ep), d / "best.pt")
        st["secs"] += time.time() - t0; t0 = time.time(); torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), st=st, ema=ema.state_dict() if ema else None), d / "last.pt")
    net.load_state_dict(torch.load(d / "best.pt", weights_only=False)["net"]); P = predict(net, VX); c = f1(VR, P, lambda r: r["clean"]); a = f1(VR, P)
    hf = f1(VR, P, lambda r: r["source_dataset"] == "huggingface")
    res = dict(run=run, seed=seed, val=c["macro_f1"], val_worst_recall=min(m["recall"] for m in c["by_label"].values()), val_all=a["macro_f1"],
               val_recall={k: round(m["recall"], 3) for k, m in c["by_label"].items()}, val_matrix=c["actual_rows"],
               within_hf_healthy_vs_misfire=hf["actual_rows"], best_epoch=st["best_ep"], epochs=st["epoch"], params=sum(p.numel() for p in net.net.parameters()),
               seconds=round(st["secs"], 1), peak_vram_mb=round(torch.cuda.max_memory_allocated() / 2**20) if DEV == "cuda" else None, checkpoint_sha256=sha(d / "best.pt"), hist=st["hist"], finished=now())
    (d / "result.json").write_text(json.dumps(res, indent=1)); (d / "last.pt").unlink()
    with open(ROOT / "reports/run_ledger.jsonl", "a") as fh: fh.write(json.dumps({k: v for k, v in res.items() if k != "hist"} | {"cfg": cfg}) + "\n")
    if log: print(f"{run:12s} s{seed} val {res['val']:.4f} (all111 {res['val_all']:.4f}) recall {res['val_recall']} HF {hf['actual_rows'][0]}/{hf['actual_rows'][2]} ep{res['best_epoch']} {res['params']/1e3:.0f}k {res['seconds']}s", flush=True)
    return res

def restore(run):
    c = torch.load(ROOT / "runs" / run / "best.pt", weights_only=False, map_location=DEV); n = Net(c["cfg"]["arch"], False).to(DEV); n.load_state_dict(c["net"]); return n.eval(), c["cfg"]

FREEZE = ROOT / "reports/freeze_manifest.json"
def freeze(candidate):
    assert not FREEZE.exists(), "Already frozen"
    ent = lambda r: dict(run=r, sha256=sha(ROOT / f"runs/{r}/best.pt"), cfg=restore(r)[1], validation=json.loads((ROOT / f"runs/{r}/result.json").read_text())["val"])
    FREEZE.write_text(json.dumps(dict(frozen_at=now(), baseline=ent("B0-s606"), candidate=ent(candidate), manifest_sha256=sha(ROOT / "data/manifest.csv"),
        audit_sha256=sha(ROOT / "reports/leakage_audit.json"), code={c: sha(ROOT / c) for c in CODE}, labels=LABELS,
        preprocessing="frontend.py; per-model mean/std stored in checkpoint", aggregation="mean softmax over 2 s windows, 1 s hop, argmax", calibration="none"), indent=1)); print(FREEZE.read_text())

def evaluate():
    M = json.loads(FREEZE.read_text()); lock = ROOT / "reports/evaluation_started.txt"
    assert not lock.exists(), "Primary test already opened; one-shot rule"
    for c, h in M["code"].items(): assert sha(ROOT / c) == h, f"{c} changed after freeze"
    for k in ("baseline", "candidate"): assert sha(ROOT / f"runs/{M[k]['run']}/best.pt") == M[k]["sha256"]
    lock.write_text(now()); rows, _ = audit(ROOT / "data/manifest.csv"); (ROOT / "results").mkdir(exist_ok=True)
    R = [r for r in rows if r["split"] in ("test", "real_test")]; X = [read(ROOT / "data_sealed" / r["file_name"]) for r in R]
    for k in ("baseline", "candidate"):
        P = predict(restore(M[k]["run"])[0], X)
        for name, keep in (("", lambda r: r["split"] == "test" and r["synthetic"] == "False"), ("_mixed154", lambda r: r["split"] == "test"), ("_real_test38", lambda r: r["split"] == "real_test")):
            with open(ROOT / f"results/{k}{name}.csv", "w", newline="") as fh:
                w = csv.writer(fh); w.writerow(["file_name", *LABELS]); w.writerows([r["file_name"], *map(repr, map(float, p))] for r, p in zip(R, P) if keep(r))
    print("wrote results/")

def export(run):
    net, cfg = restore(run); net = net.cpu(); d = ROOT / "export"; d.mkdir(exist_ok=True); fe = net.fe
    # network only: the log-mel frontend is reimplemented natively, so its constants are exported as arrays
    class Core(nn.Module):
        def __init__(s): super().__init__(); s.n = net.net; s.register_buffer("m", fe.mean[:, None].clone()); s.register_buffer("s", fe.std[:, None].clone())
        def forward(s, x): return s.n((x - s.m) / s.s).softmax(1)
    torch.onnx.export(Core().eval(), torch.zeros(1, 64, 198), d / "motornote.onnx", input_names=["log_mel"], output_names=["probabilities"], dynamic_axes={"log_mel": {0: "batch"}, "probabilities": {0: "batch"}}, opset_version=17)
    np.savez(d / "frontend_constants.npz", mel=fe.mel, window=fe.win, mean=fe.mean, std=fe.std); print(d / "motornote.onnx", (d / "motornote.onnx").stat().st_size / 2**20, "MiB")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); s = ap.add_subparsers(dest="cmd", required=True)
    t = s.add_parser("train"); t.add_argument("runs", nargs="+", help="arm names: " + ", ".join(ARMS)); t.add_argument("--seed", type=int, default=606)
    f = s.add_parser("freeze"); f.add_argument("candidate"); s.add_parser("evaluate"); e = s.add_parser("export"); e.add_argument("run")
    a = ap.parse_args()
    if a.cmd == "train":
        for r in a.runs: train(r, BASE | ARMS[r], a.seed)
    elif a.cmd == "freeze": freeze(a.candidate)
    elif a.cmd == "evaluate": evaluate()
    else: export(a.run)
