"""R5 property twig: image-level class-presence stem on the frozen trunk.

The Diffusion Twigs paper's stems are *properties* of the trunk (molecular properties of a graph). The image analogue used
here is the presence vector over the 133 COCO-panoptic classes. A small head reads the trunk's final hidden grid (the
input of proj_out, same as the Stage-1 twig heads) at noise level t and predicts presence logits; it is trained with the
trunk frozen (stop-gradient), on rows without a supplied segmentation map (where the class list is unknown). At sampling
the predicted presence feeds the discrete class-list loop (twigs.sample.loop).
"""
import json
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from twigs.constants import N_SEG, COND_MODS
from twigs.data.masking import sample_spec, build_conditions, class_text_source, spec_from_eval
from twigs.data.store import Store
from twigs.rng import Streams, gen
from twigs.train.loss import clean_states, corrupt


class PresenceTwig(nn.Module):
    def __init__(self, d=1152, ch=256, n=N_SEG):
        super().__init__()
        self.proj = nn.Sequential(nn.Conv2d(d, ch, 1), nn.SiLU(), nn.Conv2d(ch, ch, 3, padding=1), nn.SiLU())
        self.temb = nn.Sequential(nn.Linear(1, ch), nn.SiLU())
        self.mlp = nn.Sequential(nn.Linear(2 * ch, ch), nn.SiLU(), nn.Linear(ch, n))

    def forward(self, h, t):
        f = self.proj(h)
        f = f + self.temb(t.float().view(-1, 1))[:, :, None, None]
        return self.mlp(torch.cat([f.mean((2, 3)), f.amax((2, 3))], 1))


def presence_target(b, min_frac=0.01):
    area = (b["seg_frac"].float() * b["seg_valid"].float()).mean((2, 3))
    return (area > min_frac).float()


def trunk_h(model, zt, t, text, cond, zt_tw):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        model(zt, zt_tw, t, *text, cond)
    B = zt.shape[0]
    return model._h.transpose(1, 2).reshape(B, model.d, model.grid, model.grid).float()


def prf(logit, y, thr):
    p = (torch.sigmoid(logit) > thr).float()
    tp = (p * y).sum(1)
    return (tp / p.sum(1).clamp_min(1)).mean().item(), (tp / y.sum(1).clamp_min(1)).mean().item()


def train_presence(ckpt, data, out, steps=2000, batch=32, lr=1e-3, seed=0, device="cuda", t_range=(0.3, 0.95)):
    from twigs.eval.run import load_variant
    os.makedirs(out, exist_ok=True)
    model = load_variant("X", {"X": ckpt}, device)
    for p in model.parameters():
        p.requires_grad_(False)
    st = Store(sorted(__import__("glob").glob(f"{data}/cache/train_*")), device="cpu")
    val = Store([f"{data}/cache/val"], device="cpu")
    for s in (st, val):
        s.append_class_text = getattr(model, "class_text_append", False)
    splits = json.load(open(f"{data}/coco/splits.json"))["splits"]
    val_ids = splits["pilot"] + splits["debug"]                       # calibration ids (not reserve/test)
    head = PresenceTwig(model.d).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.01)
    S = Streams(seed)
    allowed = (COND_MODS.index("text"), COND_MODS.index("depth"))  # no seg (the twig's use case), no box
    log = open(f"{out}/metrics.jsonl", "a")

    def batch_inputs(store, idx, spec, t, g):
        b = store.gather(idx, device)
        cond = build_conditions(spec, b, device)
        cs = class_text_source(spec.present, store.append_class_text) if getattr(model, "class_text", False) else None
        text = store.text(idx, spec.caption_idx, spec.present[:, 0], device, class_src=cs)
        x0 = clean_states(b)
        tt = t.to(device)
        zt = corrupt(x0["rgb"], tt, torch.randn(x0["rgb"].shape, generator=g).to(device))[0]
        ztw = {m: corrupt(x0[m], tt, torch.randn(x0[m].shape, generator=g).to(device))[0] for m in model.twigs}
        return b, trunk_h(model, zt, tt, text, cond, ztw), tt

    @torch.no_grad()
    def validate():
        head.eval()
        res = {}
        for name, bits in (("text", 1), ("depth", 4), ("text+depth", 5)):
            L, Y = [], []
            for k in range(0, len(val_ids), batch):
                ids = val_ids[k:k + batch]
                idx = val.rows(ids)
                spec = spec_from_eval([bits] * len(ids), val.t["n_boxes"][idx], val.nmax, "full", [0] * len(ids))
                for tv in (0.8, 0.6):
                    b, h, tt = batch_inputs(val, idx, spec, torch.full((len(ids),), tv), gen(k))
                    L.append(head(h, tt))
                    Y.append(presence_target(b))
            L, Y = torch.cat(L), torch.cat(Y)
            for thr in (0.3, 0.5, 0.7):
                pr, rc = prf(L, Y, thr)
                res[f"{name}_p{thr}"], res[f"{name}_r{thr}"] = round(pr, 3), round(rc, 3)
        head.train()
        return res

    v = validate()
    print("[val]", dict(step=0, **v), flush=True)
    t0 = time.time()
    for step in range(1, steps + 1):
        idx = torch.randint(0, st.N, (batch,), generator=S["order"])
        spec = sample_spec(st.t["n_boxes"][idx], st.nmax, S["mask"], S["caption"], st.n_caps, p_empty=0.15, p_partial=0.0,
                           allowed=allowed)
        lo, hi = t_range
        t = lo + (hi - lo) * torch.rand(batch, generator=S["t"])
        b, h, tt = batch_inputs(st, idx, spec, t, S["rgb"])
        y = presence_target(b)
        loss = F.binary_cross_entropy_with_logits(head(h, tt), y, pos_weight=torch.full_like(y[0], 3.0))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 50 == 0:
            rec = dict(step=step, loss=loss.item(), s_per_step=(time.time() - t0) / step)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(rec, flush=True)
        if step % 500 == 0 or step == steps:
            v = validate()
            v["step"] = step
            print("[val]", v, flush=True)
            log.write(json.dumps(v) + "\n")
            torch.save(dict(head=head.state_dict(), step=step, ckpt=ckpt), f"{out}/presence_{step}.pt")
