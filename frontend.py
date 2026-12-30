"""Fixed audio frontend shared by training, evaluation and export."""
import numpy as np, torch
SR, WIN, HOP = 16000, 32000, 16000
NFFT, FRAME, STEP, MELS, FMIN, FMAX, FLOOR = 512, 400, 160, 64, 50.0, 7600.0, 1e-6

def mel_matrix():
    hz2mel = lambda f: 2595 * np.log10(1 + f / 700); mel2hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    pts = mel2hz(np.linspace(hz2mel(FMIN), hz2mel(FMAX), MELS + 2)); f = np.arange(NFFT // 2 + 1) * SR / NFFT
    up = (f[None] - pts[:-2, None]) / (pts[1:-1] - pts[:-2])[:, None]
    dn = (pts[2:, None] - f[None]) / (pts[2:] - pts[1:-1])[:, None]
    return np.maximum(0, np.minimum(up, dn)).astype(np.float32)

def hann():  # periodic
    return (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(FRAME) / FRAME)).astype(np.float32)

def starts(n):
    if n <= WIN: return [0]
    s = list(range(0, n - WIN + 1, HOP))
    if s[-1] != n - WIN: s.append(n - WIN)
    return s

def cut(x, s):
    w = np.asarray(x[s:s + WIN], np.float32); w = w - w.mean() if len(w) else w
    return np.pad(w, (0, WIN - len(w)))

def windows(x): return np.stack([cut(x, s) for s in starts(len(x))])

class Stream:
    """Incremental version of windows(): push samples in any chunk size, then finish()."""
    def __init__(self): self.buf = np.zeros(0, np.float32); self.base = 0; self.next = 0; self.n = 0
    def push(self, c):
        self.buf = np.concatenate([self.buf, np.asarray(c, np.float32)]); self.n += len(c); out = []
        while self.next + WIN <= self.n:
            out.append(cut(self.buf, self.next - self.base)); self.next += HOP
            keep = max(0, min(self.next, self.n - WIN) - self.base)
            self.buf = self.buf[keep:]; self.base += keep
        return out
    def finish(self):
        if self.n <= WIN: return [] if self.next else [cut(self.buf, 0)]
        return [] if self.next - HOP == self.n - WIN else [cut(self.buf[-WIN:], 0)]

class LogMel(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.register_buffer("mel", torch.from_numpy(mel_matrix())); self.register_buffer("win", torch.from_numpy(hann()))
        self.register_buffer("mean", torch.zeros(MELS)); self.register_buffer("std", torch.ones(MELS))
    def raw(self, w):
        P = torch.fft.rfft(w.unfold(-1, FRAME, STEP) * self.win, NFFT).abs().pow(2)
        return torch.log(torch.clamp(P @ self.mel.T, min=FLOOR)).transpose(1, 2)       # B, mel, frames
    def forward(self, w): return (self.raw(w) - self.mean[:, None]) / self.std[:, None]
