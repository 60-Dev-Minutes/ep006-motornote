"""Engine-presence gate (separate from the frozen classifier). Research only: ESC-50 is CC BY-NC.
Positives: purged real train clips + ESC-50 'engine' folds 1-3. Negatives: other ESC-50 folds 1-3, LibriSpeech speakers, silence, noise, tones.
Fold 4 + car validation choose the threshold. Fold 5 + unseen speakers are the held-out test."""
import csv, glob, json, collections, numpy as np, soundfile as sf, torch, torch.nn as nn, torch.nn.functional as F
from pathlib import Path
import motornote as m
from frontend import *
from models import DS, Res, Small
E = Path("external/esc50/ESC-50-master"); D = m.DEV
class Gate(nn.Module):
    def __init__(s, big=True):
        super().__init__(); s.fe = LogMel(); c = (24, 48, 96, 128) if big else (24, 48, 96, 160); s.f = Small(Res if big else DS, "mean", c); s.f.head = nn.Linear(c[-1], 1)
    def core(s, x): return s.f(x)[:, 0]
    def forward(s, w): return s.core(s.fe(w))
def trim(x):
    nz = np.flatnonzero(np.abs(x) > 1e-4); return x[nz[0]:nz[-1] + 1] if len(nz) else x[:0]
def esc():
    out = []
    for r in csv.DictReader(open(E / "meta/esc50.csv")):
        x = trim(m.read(E / "audio" / r["filename"]))   # digital-zero padding would be a shortcut
        if len(x) > 8000: out.append((int(r["fold"]), r["category"], x))
    return out
def speech():
    sp = sorted(p for p in Path("external/libri/LibriSpeech/dev-clean").iterdir()); o = []
    for k, s in enumerate(sp):
        for f in sorted(s.rglob("*.flac"))[:20]: o.append(("train" if k < 24 else "val" if k < 32 else "test", m.read(f)[:160000]))
    return o
def synth(rng):
    n = WIN; k = rng.integers(3); t = np.arange(n) / SR
    if k == 0: return (rng.standard_normal(n) * 10 ** rng.uniform(-5, -3)).astype(np.float32)
    if k == 1:
        f = np.fft.rfftfreq(n, 1 / SR); f[0] = 1; z = np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) * f ** -rng.uniform(0, 1), n); return (z / z.std() * 10 ** rng.uniform(-3, -.8)).astype(np.float32)
    return (sum(np.sin(2 * np.pi * rng.uniform(100, 4000) * t) * rng.uniform(.01, .1) for _ in range(rng.integers(1, 4)))).astype(np.float32)
@torch.no_grad()
def prob(n, X): n.eval(); return np.array([n(torch.from_numpy(windows(x)).to(D)).sigmoid().mean().item() for x in X])
def main(name, big, revix, final):
    torch.manual_seed(606); ES, SP = DATA; TR, TX = m.load("train"); VR, VX = m.load("validation")
    car = [x for r, x in zip(TR, TX) if revix or r["source_dataset"] != "revix"]  # Revix "Car" clips are often street ambience
    pe = [x for f, c, x in ES if f <= 3 and c == "engine"]; ne = [x for f, c, x in ES if f <= 3 and c != "engine"]; ns = [x for s, x in SP if s == "train"]
    n = Gate(big).to(D); M = torch.cat([n.fe.raw(torch.from_numpy(windows(x)).to(D)) for x in car + pe + ne[::3]]); n.fe.mean.copy_(M.mean((0, 2))); n.fe.std.copy_(M.std((0, 2)))
    epochs = 60; opt = torch.optim.AdamW(n.parameters(), 1e-3, weight_decay=1e-2); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for ep in range(epochs):
        rng = np.random.default_rng([606, ep]); n.train(); pick = lambda L: L[rng.integers(len(L))]; crop = lambda x: cut(x, int(rng.integers(0, max(1, len(x) - WIN + 1))))
        def neg():
            u = rng.random()
            if u < .5: return crop(pick(ne))
            if u < .75: return crop(pick(ns))
            if u < .87: a, b = crop(pick(ne)), crop(pick(ns)); return a / (a.std() + 1e-6) * .03 + b / (b.std() + 1e-6) * .03 * 10 ** rng.uniform(-.5, .5)
            return synth(rng)
        for _ in range(60):
            w = np.stack([crop(pick(car)) if rng.random() < .75 else crop(pick(pe)) for _ in range(32)] + [neg() for _ in range(32)]).astype(np.float32); t = torch.tensor([1.] * 32 + [0.] * 32, device=D)
            w = m.augment(torch.from_numpy(w).to(D), rng)
            S = torch.fft.rfft(w); k = torch.fft.rfftfreq(WIN, 1 / SR).to(D)  # random band limits hide recording-chain signatures
            lo = torch.tensor(rng.uniform(20, 250, (64, 1)), device=D); hi = torch.tensor(np.where(rng.random((64, 1)) < .5, rng.uniform(3000, 7800, (64, 1)), 9000), device=D)
            w = torch.fft.irfft(S / (1 + (lo / k.clamp(min=1)) ** 4).sqrt() / (1 + (k / hi) ** 12).sqrt(), WIN).float()
            loss = F.binary_cross_entropy_with_logits(n.core(m.mask(n.fe(w), rng)), t); opt.zero_grad(); loss.backward(); opt.step()
        sch.step()
    pv = prob(n, VX); use = np.array([revix or r["source_dataset"] != "revix" for r in VR]); thr = max(.5, float(np.floor(np.quantile(pv[use], .05) * 100) / 100))
    R = dict(threshold=thr, epochs=epochs, params=sum(p.numel() for p in n.parameters()))
    R["accept_car_validation"] = {f"{s}/{l}": f"{int((pv[ix] >= thr).sum())}/{len(ix)}" for s, l in sorted({(r['source_dataset'], r['label']) for r in VR}) for ix in [[i for i, r in enumerate(VR) if (r['source_dataset'], r['label']) == (s, l)]]}
    for tag, fold, s in ((("tuning_fold4", 4, "val"), ("heldout_fold5", 5, "test")) if final else (("tuning_fold4", 4, "val"),)):
        q = [(c, x) for f, c, x in ES if f == fold]; p = prob(n, [x for _, x in q]); en = np.array([c == "engine" for c, _ in q]); ps = prob(n, [x for k, x in SP if k == s])
        R[tag] = dict(engine_accepted=f"{int((p[en] >= thr).sum())}/{en.sum()}", other_accepted=f"{int((p[~en] >= thr).sum())}/{(~en).sum()}", speech_accepted=f"{int((ps >= thr).sum())}/{len(ps)}",
                       worst=collections.Counter(c for (c, _), v in zip(q, p) if v >= thr and c != "engine").most_common(8))
    r = np.random.default_rng(1); R["synthetic_accepted"] = f"{int((prob(n, [synth(r) for _ in range(200)]) >= thr).sum())}/200"
    R["variant"] = dict(name=name, big=big, revix_positives=revix)
    if final: torch.save(dict(net=n.state_dict(), big=big), "runs/gate.pt"); json.dump(R, open("reports/gate.json", "w"), indent=1)
    print(json.dumps(R), flush=True)
VARIANTS = {"ds-revix": (False, True), "ds": (False, False), "res-revix": (True, True), "res": (True, False)}
if __name__ == "__main__":
    import sys; DATA = esc(), speech()
    if len(sys.argv) > 1: main(sys.argv[1], *VARIANTS[sys.argv[1]], True)   # final: also opens fold 5
    else: [main(k, *v, False) for k, v in VARIANTS.items()]
