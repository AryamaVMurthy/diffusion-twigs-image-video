"""4M-style randomized condition masking (plan §5.1) and condition-tensor construction."""
import math
from dataclasses import dataclass

import torch

from twigs.constants import COND_MODS, GRID, N_BOX, N_SEG, VOID, COND_RES
from twigs.data.rasterize import seg_cond_from_cls, box_occupancy

NCELL = GRID * GRID


@dataclass
class CondSpec:
    present: torch.Tensor          # (B,4) bool, order = COND_MODS
    cellvis: dict                  # m -> (B,1,16,16) float
    box_keep: torch.Tensor         # (B,N) bool
    caption_idx: torch.Tensor      # (B,) long


def _cellmask(r: float, g: torch.Generator) -> torch.Tensor:
    keep = round((1.0 - r) * NCELL)
    m = torch.zeros(NCELL)
    m[torch.randperm(NCELL, generator=g)[:keep]] = 1.0
    return m.view(1, GRID, GRID)


def sample_spec(n_boxes: torch.Tensor, nmax: int, g_mask: torch.Generator, g_cap: torch.Generator,
                n_caps: int, p_empty: float = 0.1, p_partial: float = 0.3, allowed=(0, 1, 2, 3)) -> CondSpec:
    """allowed: indices into COND_MODS that may be supplied (R5 drops box: (0, 1, 2))."""
    allowed = torch.tensor(list(allowed))
    B = n_boxes.shape[0]
    present = torch.zeros(B, 4, dtype=torch.bool)
    cellvis = {m: torch.ones(B, 1, GRID, GRID) for m in ("seg", "depth", "box")}
    box_keep = torch.arange(nmax)[None, :] < n_boxes[:, None]
    for i in range(B):
        if torch.rand((), generator=g_mask).item() < p_empty:
            continue
        k = int(torch.randint(1, len(allowed) + 1, (), generator=g_mask))
        present[i, allowed[torch.randperm(len(allowed), generator=g_mask)[:k]]] = True
        if torch.rand((), generator=g_mask).item() < p_partial:
            for j, m in enumerate(("seg", "depth", "box"), start=1):
                if not present[i, j]:
                    continue
                r = 0.1 + 0.6 * torch.rand((), generator=g_mask).item()
                if m == "box" and torch.rand((), generator=g_mask).item() < 0.5:
                    n = int(n_boxes[i])
                    nrem = min(math.ceil(r * n), n - 1)
                    if nrem > 0:
                        drop = torch.randperm(n, generator=g_mask)[:nrem]
                        box_keep[i, drop] = False
                else:
                    cellvis[m][i] = _cellmask(r, g_mask)
    caption_idx = torch.randint(0, n_caps, (B,), generator=g_cap)
    return CondSpec(present, cellvis, box_keep, caption_idx)


def spec_from_eval(subset_bits: list, n_boxes: torch.Tensor, nmax: int, mask_spec: str, seeds: list,
                   caption_idx: int = 0) -> CondSpec:
    """Deterministic eval spec. subset_bits[i] is a 4-bit int over COND_MODS (bit0=text).
    mask_spec: 'full' | 'cells:<pct masked>' | 'boxes:<pct removed>'."""
    B = len(subset_bits)
    present = torch.tensor([[(b >> j) & 1 for j in range(4)] for b in subset_bits], dtype=torch.bool)
    cellvis = {m: torch.ones(B, 1, GRID, GRID) for m in ("seg", "depth", "box")}
    box_keep = torch.arange(nmax)[None, :] < n_boxes[:, None]
    kind, _, val = mask_spec.partition(":")
    for i in range(B):
        g = torch.Generator()
        g.manual_seed(int(seeds[i]))
        if kind == "cells":
            for m in ("seg", "depth", "box"):
                cellvis[m][i] = _cellmask(float(val) / 100.0, g)
        elif kind == "boxes":
            n = int(n_boxes[i])
            nrem = min(math.ceil(float(val) / 100.0 * n), n - 1)
            if nrem > 0:
                box_keep[i, torch.randperm(n, generator=g)[:nrem]] = False
    return CondSpec(present, cellvis, box_keep, torch.full((B,), caption_idx, dtype=torch.long))


def _up(v: torch.Tensor) -> torch.Tensor:
    k = COND_RES // GRID
    return v.repeat_interleave(k, -1).repeat_interleave(k, -2)


def build_conditions(spec: CondSpec, batch: dict, device) -> dict:
    """Returns {m: (value [B,C,64,64] in [0,1], vis [B,1,64,64], present [B])} for seg/depth/box."""
    pres = spec.present.to(device).float()
    out = {}
    frac, valid = seg_cond_from_cls(batch["seg_cls128"].to(device), out=COND_RES)
    vis = _up(spec.cellvis["seg"].to(device)) * valid * pres[:, 1, None, None, None]
    out["seg"] = (frac * vis.gt(0), vis, pres[:, 1])
    vis = _up(spec.cellvis["depth"].to(device)) * pres[:, 2, None, None, None]
    out["depth"] = (batch["depth64"].to(device).float() * vis.gt(0), vis, pres[:, 2])
    cls = torch.where(spec.box_keep.to(device), batch["box_cls"].to(device), torch.full_like(batch["box_cls"].to(device), N_BOX))
    occ = box_occupancy(batch["boxes"].to(device), cls, res=128, out=COND_RES)
    vis = _up(spec.cellvis["box"].to(device)) * pres[:, 3, None, None, None]
    out["box"] = (occ * vis.gt(0), vis, pres[:, 3])
    # high-res hint latents (H1): (B,32,16,16) masked per token and by presence
    hint = {}
    for j, m in ((1, "seg"), (2, "depth"), (3, "box")):
        k = f"hint_{m}"
        if k in batch:
            cv = spec.cellvis[m].to(device) * pres[:, j, None, None, None]
            h = batch[k].to(device).float() * cv
            if m == "box":   # box removal changes the box set; the all-box hint would leak removed boxes
                removed = (spec.box_keep.to(device) != (batch["box_cls"].to(device) < N_BOX)).any(1)
                h = h * (~removed).float()[:, None, None, None]
            hint[m] = h
    if hint:
        out["_hint"] = hint
    # per-pixel class maps (H2): ids, plus VOID_ID and MASK_ID (unknown / absent) as distinct tokens
    up8 = lambda v: v.repeat_interleave(8, -1).repeat_interleave(8, -2)
    seg = batch["seg_cls128"].to(device).long().clone()
    seg[seg == VOID] = N_SEG
    vis_s = (up8(spec.cellvis["seg"].to(device))[:, 0] > 0) & (pres[:, 1] > 0)[:, None, None]
    seg[~vis_s] = N_SEG + 1
    from twigs.data.hints import box_class_map
    bmap = box_class_map(batch["boxes"].to(device), cls, res=128)
    vis_b = (up8(spec.cellvis["box"].to(device))[:, 0] > 0) & (pres[:, 3] > 0)[:, None, None]
    bmap[~vis_b] = N_BOX + 1
    out["_cls"] = {"seg": seg, "box": bmap}
    return out


def null_conditions(cond: dict) -> dict:
    """All spatial conditions absent (CFG-unconditional branch)."""
    out = {m: tuple(torch.zeros_like(x) for x in val) for m, val in cond.items() if not m.startswith("_")}
    if "_hint" in cond:
        out["_hint"] = {m: torch.zeros_like(h) for m, h in cond["_hint"].items()}
    if "_cls" in cond:
        out["_cls"] = {"seg": torch.full_like(cond["_cls"]["seg"], N_SEG + 1), "box": torch.full_like(cond["_cls"]["box"], N_BOX + 1)}
    return out


def subset_name(bits: int) -> str:
    return "+".join(m for j, m in enumerate(COND_MODS) if (bits >> j) & 1) or "none"


def class_text_source(present: torch.Tensor, with_caption: bool = False) -> torch.Tensor:
    """H4: when no caption is supplied, use the seg class list if seg is supplied, else the box list, else none.
    H6 (with_caption): also pick a class list when a caption is present (it is appended to the caption keys)."""
    gate = torch.ones_like(present[:, 0]) if with_caption else ~present[:, 0]
    return torch.where(gate & present[:, 1], 1, torch.where(gate & present[:, 3], 2, 0)).long()
