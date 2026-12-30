import torch, torch.nn as nn, torch.nn.functional as F
def cbr(i, o, k=3, s=1, g=1): return nn.Sequential(nn.Conv2d(i, o, k, s, k // 2, groups=g, bias=False), nn.BatchNorm2d(o), nn.ReLU())

class B0(nn.Module):
    def __init__(self):
        super().__init__(); c = [1, 16, 32, 64, 128]
        self.f = nn.Sequential(*[nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(), nn.MaxPool2d(2)) for a, b in zip(c, c[1:])])
        self.drop = nn.Dropout(0.2); self.head = nn.Linear(128, 3)
    def forward(self, x): return self.head(self.drop(self.f(x[:, None]).mean((2, 3))))

class Pool(nn.Module):
    """Frequency mean, then mean / attention / top-quarter pooling over time."""
    def __init__(self, d, kind): super().__init__(); self.kind = kind; self.a = nn.Linear(d, 1) if kind == "att" else None
    def forward(self, h):
        h = h.mean(2).transpose(1, 2)
        if self.kind == "att": return (h * self.a(h).softmax(1)).sum(1)
        if self.kind == "top": return h.topk(max(1, h.shape[1] // 4), 1).values.mean(1)
        return h.mean(1)

class Res(nn.Module):
    def __init__(self, i, o, s):
        super().__init__(); self.a = cbr(i, o, 3, s); self.b = nn.Sequential(nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o))
        self.s = nn.Identity() if i == o and s == 1 else nn.Sequential(nn.Conv2d(i, o, 1, s, bias=False), nn.BatchNorm2d(o))
    def forward(self, x): return F.relu(self.b(self.a(x)) + self.s(x))

class DS(nn.Sequential):
    def __init__(self, i, o, s): super().__init__(cbr(i, i, 3, s, i), cbr(i, o, 1))

class Small(nn.Module):
    def __init__(self, block, pool, c=(24, 48, 96, 160)):
        super().__init__(); L = [cbr(1, c[0])]
        for i, o in zip((c[0],) + c, c): L += [block(i, o, 2), block(o, o, 1)]
        self.f = nn.Sequential(*L); self.p = Pool(c[-1], pool); self.drop = nn.Dropout(0.3); self.head = nn.Linear(c[-1], 3)
    def forward(self, x): return self.head(self.drop(self.p(self.f(x[:, None]))))

class ImageNet(nn.Module):
    def __init__(self, name, pool="mean", pretrained=True):
        super().__init__(); import torchvision.models as tv
        if name == "mnv3s":
            m = tv.mobilenet_v3_small(weights="IMAGENET1K_V1" if pretrained else None); self.f, d = m.features, 576
        else:
            m = tv.resnet18(weights="IMAGENET1K_V1" if pretrained else None); self.f, d = nn.Sequential(*list(m.children())[:-2]), 512
        self.p = Pool(d, pool); self.drop = nn.Dropout(0.3); self.head = nn.Linear(d, 3)
    def forward(self, x): return self.head(self.drop(self.p(self.f(x[:, None].expand(-1, 3, -1, -1)))))

def build(a, pretrained=True):
    n, _, p = a.partition(":")
    return {"b0": B0, "res": lambda: Small(Res, p or "mean"), "ds": lambda: Small(DS, p or "mean"),
            "mnv3s": lambda: ImageNet("mnv3s", p or "mean", pretrained), "resnet18": lambda: ImageNet("resnet18", p or "mean", pretrained)}[n]()
