"""R5 T-R: route the seg twig into the segmentation CONDITION pathway (twig -> supplied-layout loop).

At loop points the seg stem's clean estimate is turned into a partial segmentation condition exactly as the trunk sees a
user-supplied map: per-pixel class ids (H2 class embeddings), the 512-px rendered hint latent (H1), the class-fraction
value/vis tensors -- on CONFIDENT, ERODED cells only; every other cell is marked "unknown", which is the partial-masking
state the trunk was trained on (p_partial). Only rows without a supplied seg map are routed (Prop. 1). Combined with the
class-list loop (twigs.sample.loop) this is the image analogue of the video silhouette loop: the twig's own prediction
is re-expressed in the pathway the model reads best (Prop. 3a, routing).
"""
import numpy as np
import torch
import torch.nn.functional as F

from twigs.constants import N_SEG, COND_RES, GRID
from twigs.data.hints import SEG_PAL, encode_hints


def stem_layout(x0_seg, conf=0.4, erode=1):
    """x0_seg (B,133,16,16) in the 2p-1 range -> (win (B,16,16) long, keep (B,16,16) bool).
    keep = winning fraction > conf, eroded by `erode` cells within each class region (boundaries left to the trunk)."""
    p = ((x0_seg.float() + 1) / 2).clamp(0, 1)
    top, win = p.max(1)
    keep = top > conf
    for _ in range(erode):
        same = torch.ones_like(keep)
        w = F.pad(win[:, None].float(), (1, 1, 1, 1), mode="replicate")[:, 0]
        for dy, dx in ((0, 1), (2, 1), (1, 0), (1, 2)):
            same &= w[:, dy:dy + GRID, dx:dx + GRID].long() == win
        keep &= same
    return win, keep


class SegRoute:
    """Callable used by twigs.sample.sample.sample: route(step, x0_seg, cond) -> new cond (or None)."""

    def __init__(self, eligible, vae, points=(8, 12), conf=0.4, erode=1, mode="pred", oracle_cls128=None):
        self.elig = eligible.bool()
        self.vae, self.points, self.conf, self.erode, self.mode = vae, tuple(points), conf, erode, mode
        self.oracle = oracle_cls128
        self.log = []

    @torch.no_grad()
    def __call__(self, step, x0_seg, cond):
        if step not in self.points or not bool(self.elig.any()):
            return None
        dev = x0_seg.device
        win, keep = stem_layout(x0_seg, self.conf, self.erode)
        if self.mode == "shuffled":
            win, keep = torch.roll(win, 1, 0), torch.roll(keep, 1, 0)
        keep = keep & self.elig.to(dev)[:, None, None]
        B = win.shape[0]
        for k in range(B):
            self.log.append(dict(k=k, step=step, kept=float(keep[k].float().mean()),
                                 n_cls=int(torch.unique(win[k][keep[k]]).numel())))
        new = dict(cond)
        # class-fraction value / visibility at COND_RES (one-hot of the winning class on kept cells)
        r = COND_RES // GRID
        oh = F.one_hot(win, N_SEG).permute(0, 3, 1, 2).float()
        vis16 = keep[:, None].float()
        val = (oh * vis16).repeat_interleave(r, -1).repeat_interleave(r, -2)
        vis = vis16.repeat_interleave(r, -1).repeat_interleave(r, -2)
        v0, vis0, pres0 = cond["seg"]
        rowm = self.elig.to(dev).view(-1, 1, 1, 1)
        new["seg"] = (torch.where(rowm, val, v0), torch.where(rowm, vis, vis0),
                      torch.where(self.elig.to(dev), torch.ones_like(pres0), pres0))
        # per-pixel class ids at 128 (H2): unknown (N_SEG + 1) where not kept
        if "_cls" in cond:
            ids = torch.where(keep, win, torch.full_like(win, N_SEG + 1)).repeat_interleave(8, -1).repeat_interleave(8, -2)
            cls = dict(cond["_cls"])
            cls["seg"] = torch.where(self.elig.to(dev).view(-1, 1, 1), ids, cond["_cls"]["seg"])
            new["_cls"] = cls
        # rendered 512-px hint latent (H1), masked per token like a partially supplied map
        if "_hint" in cond and "seg" in cond["_hint"]:
            lab = torch.where(keep, win, torch.full_like(win, N_SEG)).repeat_interleave(32, -1).repeat_interleave(32, -2)
            img = torch.from_numpy(SEG_PAL[lab.cpu().numpy()])
            h = encode_hints(self.vae, img).float() * vis16
            hint = dict(cond["_hint"])
            hint["seg"] = torch.where(rowm, h, cond["_hint"]["seg"])
            new["_hint"] = hint
        return new
