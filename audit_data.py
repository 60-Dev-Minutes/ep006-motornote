"""Isolated integrity + leakage audit over ALL splits.
For sealed files only relations, exclusion IDs and integrity counts are written.
Overlap detector: whitened (PHAT) cross-correlation of every pair, 150-7500 Hz.
Two clips sharing a fraction f of the same recording peak near f; unrelated ones stay near the noise floor."""
import json, hashlib, collections, math
from pathlib import Path, PurePosixPath
import numpy as np, soundfile as sf, torch
from benchmark import audit
ROOT = Path(__file__).parent
SEALED = ("test", "real_test")
CAND, MIN_OVERLAP, MIN_WIN, CONSIST, MEDCORR = 0.02, 1.5, 4, 0.9, 0.12
# Confirmation rule: at the best lag, >=90% of 0.25 s windows share one correlation sign with median |r| >= 0.12.
# Exact copies satisfy it trivially; two phones recording one engine simultaneously satisfy it too.
def path_of(r):
    p = PurePosixPath(r["file_name"])
    assert not p.is_absolute() and ".." not in p.parts and p.parts[0] == "prepared", r["file_name"]
    return ROOT / ("data_sealed" if r["split"] in SEALED else "data") / p

def main():
    rows, counts = audit(ROOT / "data/manifest.csv")
    N = 1 << 19; dev = "cuda"
    X, pcm, bad, stats = [], [], [], collections.Counter()
    k = torch.fft.rfftfreq(N, 1 / 16000); band = ((k > 150) & (k < 7500)).to(dev)
    for i, r in enumerate(rows):
        x, sr = sf.read(path_of(r), dtype="float32", always_2d=True)
        stats[f"sr={sr},ch={x.shape[1]}"] += 1
        x = x[:, 0]
        if not np.isfinite(x).all() or abs(len(x) / sr - float(r["duration_s"])) > 0.01 or np.abs(x).max() < 1e-4:
            bad.append(r["file_name"])
        pcm.append(hashlib.sha256((x * 32768).round().astype("<i2").tobytes()).hexdigest())
        F = torch.fft.rfft(torch.from_numpy(x).to(dev), N)
        # smooth-whiten: divide by magnitude, drop bins with negligible energy
        m = F.abs(); W = torch.where((m > 1e-3 * m.max() / 10) & band, F / (m + 1e-9), torch.zeros_like(F))
        X.append((W / W.abs().pow(2).sum().sqrt()).to(torch.complex64).cpu())
    X = torch.stack(X); n = len(rows)
    S = np.zeros((n, n), np.float32)
    for i in range(n):
        a = X[i].to(dev)
        for s in range(i + 1, n, 64):
            c = torch.fft.irfft(a.conj()[None] * X[s:s + 64].to(dev), N) * N / 2
            S[i, s:s + 64] = c.abs().amax(1).cpu().numpy()
    np.save(ROOT / "cache/phat.npy", S)
    dup = collections.defaultdict(list)
    for h, r in zip(pcm, rows): dup[h].append(r["file_name"])
    pairs, cur = [], -1
    lens, null_tested, null_hits = [], 0, 0
    waves = []
    for r in rows:
        x, _ = sf.read(path_of(r), dtype="float32"); lens.append(len(x))
        waves.append(torch.fft.irfft(torch.fft.rfft(torch.from_numpy(x).to(dev), N) * band, N)[:len(x)].cpu())
    for i, j in zip(*np.where(S > CAND)):
        i, j = int(i), int(j)
        if i != cur: a, wa, cur = X[i].to(dev), waves[i].to(dev), i
        c = torch.fft.irfft(a.conj() * X[j].to(dev), N).abs(); p = int(c.argmax()); lag = p if p < N // 2 else p - N
        lo, hi = max(0, -lag), min(lens[i], lens[j] - lag); nw = (hi - lo) // 4000
        null = (rows[i]["source_dataset"] == "huggingface") != (rows[j]["source_dataset"] == "huggingface")
        null_tested += null
        if hi - lo < MIN_OVERLAP * 16000 or nw < MIN_WIN: continue
        u = wa[lo:lo + nw * 4000].view(nw, 4000); v = waves[j].to(dev)[lo + lag:lo + lag + nw * 4000].view(nw, 4000)
        w = (u * v).sum(1) / (u.norm(dim=1) * v.norm(dim=1) + 1e-9)
        med = float(w.median()); cons = float((w.sign() == np.sign(med)).float().mean())
        if cons >= CONSIST and abs(med) >= MEDCORR:
            pairs.append((i, j, abs(med))); null_hits += null
    kinds = collections.Counter(); cross, conflict = [], []
    for i, j, s in pairs:
        a, b = rows[i], rows[j]
        same = a["group"] == b["group"]
        kinds["same declared group" if same else "/".join(sorted((a["split"], b["split"]))) + " undeclared"] += 1
        if a["label"] != b["label"]: conflict.append((a["file_name"], b["file_name"], round(s, 3)))
        if a["split"] != b["split"]: cross.append((a["file_name"], b["file_name"], round(s, 3)))
    # purge = training files transitively connected to any evaluation file
    par = list(range(n))
    def find(i):
        while par[i] != i: par[i] = par[par[i]]; i = par[i]
        return i
    for i, j, _ in pairs: par[find(i)] = find(j)
    g0 = {}
    for i, r in enumerate(rows): par[find(i)] = find(g0.setdefault(r["group"], i))
    comp = collections.defaultdict(list)
    for i in range(n): comp[find(i)].append(i)
    purge, val_test = [], []
    for m in comp.values():
        sp = {rows[i]["split"] for i in m}
        if sp - {"train"}: purge += [rows[i]["file_name"] for i in m if rows[i]["split"] == "train"]
        if sp & set(SEALED): val_test += [rows[i]["file_name"] for i in m if rows[i]["split"] == "validation"]
    sm = lambda L: dict(collections.Counter((lambda r: f"{r['split']}/{r['label']}/{'synthetic' if r['synthetic']=='True' else 'real'}")(next(r for r in rows if r['file_name']==f)) for f in L))
    vis = lambda p: all("/train/" in f or "/validation/" in f for f in p[:2])
    out = dict(counts=counts, formats=stats, unreadable_or_mismatched=bad, pcm_duplicates=[v for v in dup.values() if len(v) > 1],
               rule=dict(cand=CAND, min_overlap_s=MIN_OVERLAP, consistency=CONSIST, median_corr=MEDCORR),
               null_pairs_tested=int(null_tested), null_hits=int(null_hits), related_pairs=kinds,
               conflicting_label_pairs=len(conflict), conflicting_visible=[p for p in conflict if vis(p)],
               purge_train=sorted(purge), purge_train_counts=sm(purge),
               validation_related_to_test=sorted(val_test), validation_related_counts=sm(val_test),
               groups={rows[m[0]]["file_name"]: [rows[i]["file_name"] for i in m] for m in comp.values() if len(m) > 1})
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports/leakage_audit.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k not in ("groups", "purge_train", "validation_related_to_test")}, indent=1))
if __name__ == "__main__": main()
