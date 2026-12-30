import unittest, json, numpy as np, torch, torch.nn.functional as F
from benchmark import LABELS
from frontend import *
import motornote as m
class T(unittest.TestCase):
    def test_labels(self): self.assertEqual(LABELS, ("healthy", "engine_knock", "misfire"))
    def test_starts(self):
        self.assertEqual(starts(5000), [0]); self.assertEqual(starts(32000), [0]); self.assertEqual(starts(48000), [0, 16000]); self.assertEqual(starts(50000), [0, 16000, 18000])
    def test_stream_equals_file(self):
        r = np.random.default_rng(0)
        for n in (100, 9000, 32000, 32001, 48000, 77777, 160000):
            x = r.standard_normal(n).astype(np.float32) + .3; s, o, i = Stream(), [], 0
            while i < n: k = int(r.integers(1, 5000)); o += s.push(x[i:i + k]); i += k
            o += s.finish(); np.testing.assert_allclose(np.stack(o), windows(x), atol=1e-6)
    def test_silence_and_short(self):
        n = m.Net("b0").to(m.DEV)
        for x in (np.zeros(40000, np.float32), np.ones(10, np.float32)):
            p = m.predict(n, [x]); self.assertTrue(np.isfinite(p).all()); self.assertAlmostEqual(p.sum(), 1, 5)
    def test_frames_and_gradients(self):
        n = m.Net("b0").to(m.DEV); w = torch.randn(4, WIN, device=m.DEV); self.assertEqual(n.fe(w).shape, (4, 64, 198))
        F.cross_entropy(n(w), torch.tensor([0, 1, 2, 0], device=m.DEV)).backward()
        for k, p in n.named_parameters(): self.assertTrue(torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, k)
    def test_no_leak_in_training(self):
        A = json.load(open("reports/leakage_audit.json")); R, _ = m.load("train"); self.assertEqual(len(R), 480)
        tr = {r["file_name"] for r in R}
        for g in A["groups"].values():
            if any("/train/" not in f for f in g): self.assertFalse(tr & set(g))
        self.assertEqual(sum(r["clean"] for r in m.load("validation")[0]), 103)
        with self.assertRaises(AssertionError): m.load("test")
    def test_overfit(self):
        torch.manual_seed(0); R, X = m.load("train"); ix = [i for l in LABELS for i in [j for j, r in enumerate(R) if r["label"] == l][:6]]
        w = torch.from_numpy(np.stack([cut(X[i], 0) for i in ix])).to(m.DEV); t = torch.tensor([LABELS.index(R[i]["label"]) for i in ix], device=m.DEV)
        n = m.Net("b0").to(m.DEV); r = n.fe.raw(w); n.fe.mean.copy_(r.mean((0, 2))); n.fe.std.copy_(r.std((0, 2))); o = torch.optim.AdamW(n.parameters(), 1e-3)
        for _ in range(150): l = F.cross_entropy(n(w), t); o.zero_grad(); l.backward(); o.step()
        self.assertLess(l.item(), .1)
if __name__ == "__main__": unittest.main()
