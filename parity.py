"""ONNX + pure-NumPy frontend vs PyTorch on 24 validation clips; CPU latency per 2 s window."""
import json, time, numpy as np, onnxruntime as ort, torch, motornote as m
from frontend import *
K = np.load("export/frontend_constants.npz"); s = ort.InferenceSession("export/motornote.onnx", providers=["CPUExecutionProvider"])
def fe(w): f = np.lib.stride_tricks.sliding_window_view(w, FRAME, -1)[:, ::STEP] * K["window"]; return np.log(np.maximum((np.abs(np.fft.rfft(f, NFFT)) ** 2) @ K["mel"].T, FLOOR)).transpose(0, 2, 1).astype(np.float32)
R, X = m.load("validation"); ix = np.random.default_rng(606).choice(len(R), 24, replace=False); n, _ = m.restore("C-res-s606")
P = m.predict(n, [X[i] for i in ix]); Q = np.stack([s.run(None, {"log_mel": fe(windows(X[i]))})[0].mean(0) for i in ix]); w = windows(X[ix[0]])[:1]; t = []
for _ in range(50): a = time.perf_counter(); s.run(None, {"log_mel": fe(w)}); t.append(time.perf_counter() - a)
r = dict(vectors=24, max_abs_prob_error=float(abs(P - Q).max()), labels_equal=bool((P.argmax(1) == Q.argmax(1)).all()), laptop_cpu_ms_median=round(float(np.median(t) * 1e3), 1)); print(r); json.dump(r, open("export/parity.json", "w"))
