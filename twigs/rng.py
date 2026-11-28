"""Deterministic, purpose-separated random streams (plan D13).

All generators are CPU generators so that draws are identical across variants AND GPU types.
"""
import hashlib

import torch

PURPOSES = ("order", "t", "rgb", "seg", "depth", "box", "mask", "caption", "list")


def hash64(*parts) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:8], "little") & ((1 << 63) - 1)


class Streams:
    def __init__(self, seed: int):
        self.g = {}
        for p in PURPOSES:
            g = torch.Generator()
            g.manual_seed(hash64(seed, p))
            self.g[p] = g

    def __getitem__(self, k):
        return self.g[k]

    def state_dict(self):
        return {k: g.get_state() for k, g in self.g.items()}

    def load_state_dict(self, sd):
        for k, s in sd.items():
            self.g[k].set_state(s)


def gen(seed: int) -> torch.Generator:
    g = torch.Generator()
    g.manual_seed(seed)
    return g
