import torch
import torch.nn as nn


class SmallEnc(nn.Module):
    """Evolving-state encoder (16x16 -> 16x16): 3x3 conv -> SiLU -> 1x1 conv."""

    def __init__(self, cin: int, cout: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.SiLU(), nn.Conv2d(cout, cout, 1))

    def forward(self, x):
        return self.net(x)


class FixedEnc(nn.Module):
    """Fixed-condition encoder (64x64 -> 16x16): two stride-2 3x3 convs then 1x1."""

    def __init__(self, cin: int, cout: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(cout, cout, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(cout, cout, 1))

    def forward(self, x):
        return self.net(x)


class TwigHead(nn.Module):
    """concat(final hidden grid, own encoded noisy state) -> 1x1 -> SiLU -> 1x1."""

    def __init__(self, cout: int, hidden: int = 1152, enc: int = 64, mid: int = 256):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(hidden + enc, mid, 1), nn.SiLU(), nn.Conv2d(mid, cout, 1))

    def forward(self, h, e):
        return self.net(torch.cat([h, e.to(h.dtype)], dim=1))


class ClassEnc(nn.Module):
    """Per-pixel class ids (B,128,128) -> embedding -> three stride-2 3x3 convs -> (B,cout,16,16)."""

    def __init__(self, n_ids: int, emb: int = 32, cout: int = 64):
        super().__init__()
        self.emb = nn.Embedding(n_ids, emb)
        self.net = nn.Sequential(
            nn.Conv2d(emb, cout, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(cout, cout, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(cout, cout, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(cout, cout, 1))

    def forward(self, ids):
        return self.net(self.emb(ids).permute(0, 3, 1, 2))
