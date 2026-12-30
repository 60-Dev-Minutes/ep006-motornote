"""Like-for-like attempt at the dataset author's 154-clip test: KweriMoto clips only, artificial knocks included.
python bench154.py train   -> fits every recipe, picks one on validation, freezes it
python bench154.py test    -> scores the frozen choice once

Rules fixed before any fit (30 December 2026):
- Recipes and seeds are listed below. Highest mean validation macro F1 over three seeds wins; no recipe is added later.
- Validation = the author's 154 clips minus the 9 our audit ties to test clips (8 real, 1 artificial).
- Final model = average of the winner's three seeds. Each seed is reported too.
- Primary: training without the 41 clips related to held-out clips. Secondary: same recipe on the author's exact 721 clips.
- Reference: author's MFCC + XGBoost, 138/154 right, macro F1 0.896 (rebuilt from the rounded table in their notebook).
- Caveat: we had already seen other models' scores on these test clips, so this is not a fresh test.
"""
import json, sys
import numpy as np
import motornote as m
from benchmark import LABELS, audit, score
SEEDS = (606, 607, 608); RECIPES = ("C-res", "C-ds", "F-res-ema", "F-res-ema-mix", "F-r18-ema-mix"); AUTHOR = 0.896
FROZEN, OUT = m.ROOT / "reports/bench154_freeze.json", m.ROOT / "reports/bench154_test.json"
CODE = ("bench154.py", "motornote.py", "models.py", "frontend.py")

def loader(full):
    A = json.loads((m.ROOT / "reports/leakage_audit.json").read_text()); purge, rel = set(A["purge_train"]), set(A["validation_related_to_test"])
    def load(split, synthetic=False):
        assert split in ("train", "validation")
        R = [r for r in audit(m.ROOT / "data/manifest.csv")[0] if r["split"] == split and (full or split != "train" or r["file_name"] not in purge)]
        for r in R: r["clean"] = r["file_name"] not in rel
        assert len(R) == (154 if split == "validation" else 721 if full else 680), len(R)
        return R, [m.read(m.ROOT / "data" / r["file_name"]) for r in R]
    return load

def fit(prefix, recipe, full):
    m.load = loader(full); cfg = m.BASE | m.ARMS[recipe]; assert cfg["synth"] == 0
    return [m.train(f"{prefix}-{recipe}", cfg, s) for s in SEEDS]

def train():
    assert not FROZEN.exists(), "Already frozen"
    V = {r: [x["val"] for x in fit("bench154", r, False)] for r in RECIPES}; best = max(V, key=lambda r: np.mean(V[r]))
    print({r: round(float(np.mean(v)), 4) for r, v in V.items()}, "->", best); fit("bench154full", best, True)
    runs = {k: [f"{k}-{best}-s{s}" for s in SEEDS] for k in ("bench154", "bench154full")}
    FROZEN.write_text(json.dumps(dict(frozen_at=m.now(), recipe=best, validation=V, author=AUTHOR, runs=runs,
        checkpoints={r: m.sha(m.ROOT / f"runs/{r}/best.pt") for v in runs.values() for r in v}, code={c: m.sha(m.ROOT / c) for c in CODE}), indent=1))

def test():
    F = json.loads(FROZEN.read_text()); assert not OUT.exists(), "Already tested"
    for c, h in F["code"].items(): assert m.sha(m.ROOT / c) == h, c
    for r, h in F["checkpoints"].items(): assert m.sha(m.ROOT / f"runs/{r}/best.pt") == h, r
    R = [r for r in audit(m.ROOT / "data/manifest.csv")[0] if r["split"] in ("test", "real_test")]
    X = [m.read(m.ROOT / "data_sealed" / r["file_name"]) for r in R]; T = [i for i, r in enumerate(R) if r["split"] == "test"]; assert len(T) == 154
    y = np.array([LABELS.index(r["label"]) for r in R]); real = [i for i in T if R[i]["synthetic"] == "False"]; rt = [i for i, r in enumerate(R) if r["split"] == "real_test"]
    f = lambda p, ix: score(y[ix].tolist(), p[ix].tolist()); out = dict(tested_at=m.now(), recipe=F["recipe"], author=AUTHOR)
    for k, runs in F["runs"].items():
        Ps = [m.predict(m.restore(r)[0], X) for r in runs]; p = np.mean(Ps, 0).argmax(1); s = f(p, T)
        G = {}; [G.setdefault(R[i]["group"], []).append(i) for i in T]; G = list(G.values()); rng = np.random.default_rng(606)
        B = [f(p, sum((G[j] for j in rng.integers(len(G), size=len(G))), []))["macro_f1"] for _ in range(2000)]
        out[k] = dict(test154=s["macro_f1"], matrix=s["actual_rows"], correct=int((p[T] == y[T]).sum()), ci95=np.percentile(B, [2.5, 97.5]).tolist(),
            seeds154=[f(q.argmax(1), T)["macro_f1"] for q in Ps], real111=f(p, real)["macro_f1"], real_test_knock=[int((p[rt] == 1).sum()), len(rt)])
    OUT.write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))

if __name__ == "__main__": {"train": train, "test": test}[sys.argv[1]]()
