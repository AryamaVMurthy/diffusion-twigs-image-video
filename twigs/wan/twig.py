"""R4 W-twig: a target-silhouette twig for the Wan editor.

At a denoising step the frozen editor's clean-latent estimate x0_hat = x_t - t * v(x_t) is read by a small conv head
(the twig) together with the source latent, the source mask, the supplied box (if any) and the edit region R; the head
predicts the moved object's target silhouette at latent resolution (64x64). At sampling the prediction is fed back as if
the user had supplied a mask (the editor is trained on mask conditions), so box-, pose- and text-only edits commit to a
shape early. The twig is trained with the editor frozen (stop-gradient by construction, cf. Stage 1 B_sg/C_sg).
"""
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from twigs.edit.train import EditStore, sample_present, present_from_bits, supplied_target_box
from twigs.rng import Streams, gen
from twigs.train.loss import sample_t

IN_CH = 16 + 16 + 4


def box_raster(b, pres, size=512):
    """(B,1,size,size) bool raster of the target extent derivable from the pose keypoints only (R5: no boxes, and never
    from a mask -- the twig is used exactly when no mask is supplied)."""
    p = pres.clone()
    p[:, 0] = False
    p[:, 1] = False
    box, ok = supplied_target_box(b, p)
    g = torch.arange(size, device=box.device).float() + 0.5
    r = ((g[None, None, :] >= box[:, 0, None, None]) & (g[None, None, :] <= box[:, 2, None, None]) &
         (g[None, :, None] >= box[:, 1, None, None]) & (g[None, :, None] <= box[:, 3, None, None]))
    return (r & ok.view(-1, 1, 1))[:, None]


def skeleton_raster(b, pres, size=512):
    """(B,1,size,size) bool occupancy of the rendered target pose skeleton (the same rendering the editor receives), for
    rows with pose supplied; zeros elsewhere. V-P twig: gives the twig the pose's limb layout, not only its extent."""
    from twigs.edit.labels import render_pose
    B = pres.shape[0]
    out = torch.zeros(B, 1, size, size, dtype=torch.bool)
    for i in range(B):
        if bool(pres[i, 2]) and bool(b["has_pose"][i]):
            out[i, 0] = torch.from_numpy(render_pose(b["kp"][i].cpu().numpy(), size=size).sum(-1) > 0)
    return out


def twig_hint(b, pres, skel=False):
    """Pose-derived hint channels for the twig: extent box (+ skeleton occupancy when skel)."""
    bx = box_raster(b, pres)
    return torch.cat([bx, skeleton_raster(b, pres).to(bx.device)], 1) if skel else bx


def twig_inputs(x0h, R, src_m, boxm, t):
    """x0h (B,16,2,64,64) clean-latent estimate; R (B,1,512,512) bool; src_m (B,512,512) bool; boxm (B,1,512,512) bool;
    t (B,) -> (B,36,64,64) float32."""
    r = F.max_pool2d(R.float(), 8)
    s = F.avg_pool2d(src_m[:, None].float(), 8)
    bx = F.max_pool2d(boxm.float(), 8)
    tt = t.float().view(-1, 1, 1, 1).expand_as(r)
    return torch.cat([x0h[:, :, 1].float(), x0h[:, :, 0].float(), s, bx, r, tt], 1)


class MaskTwig(nn.Module):
    """Dilated conv head, receptive field ~ 60 latent px (the whole 64x64 frame)."""

    def __init__(self, ch=96, in_ch=IN_CH, txt_dim=0):
        super().__init__()
        layers, c = [], in_ch
        self.dil = (1, 2, 4, 8, 16, 1)
        for d in self.dil:
            layers += [nn.Conv2d(c, ch, 3, padding=d, dilation=d), nn.GroupNorm(8, ch), nn.SiLU()]
            c = ch
        self.body = nn.Sequential(*layers)
        self.out = nn.Conv2d(ch, 1, 1)
        self.txt_dim, self.ch = txt_dim, ch
        if txt_dim:      # V-T: the twig reads the edit text (pooled umT5, as the editor sees it) through FiLM per block
            self.film = nn.Sequential(nn.Linear(txt_dim, 256), nn.SiLU(), nn.Linear(256, 2 * ch * len(self.dil)))
            nn.init.zeros_(self.film[-1].weight)
            nn.init.zeros_(self.film[-1].bias)

    def forward(self, x, txt=None):
        if not self.txt_dim:
            return self.out(self.body(x))
        gb = self.film(txt.float()).view(x.shape[0], len(self.dil), 2, self.ch)
        h = x
        for k in range(len(self.dil)):
            conv, gn, act = self.body[3 * k], self.body[3 * k + 1], self.body[3 * k + 2]
            h = gn(conv(h))
            h = act(h * (1 + gb[:, k, 0, :, None, None]) + gb[:, k, 1, :, None, None])
        return self.out(h)


def pool_text(text):
    """(B, L, D) padded umT5 embeddings -> (B, D) mean over non-padding tokens (zeros for the empty prompt)."""
    valid = (text.float().abs().sum(-1) > 0).float()
    return (text.float() * valid[..., None]).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)


def mask_loss(logit, tgt):
    p = torch.sigmoid(logit)
    dice = 1 - (2 * (p * tgt).sum((1, 2, 3)) + 1) / (p.sum((1, 2, 3)) + tgt.sum((1, 2, 3)) + 1)
    return F.binary_cross_entropy_with_logits(logit, tgt) + dice.mean()


def target64(tgt_m):
    return (F.avg_pool2d(tgt_m[:, None].float(), 8) > 0.5).float()


def feedback_conditions(pred64, R, b, pres):
    """Turn a predicted 64x64 silhouette into a supplied-mask condition: (tgt_m 512 bool, b with tgt_mask128, pres with
    mask on, use (B,) bool). Prediction is clipped to the edit region; empty predictions are not fed back."""
    m = F.interpolate(pred64.float(), size=512, mode="nearest")[:, 0] > 0.5
    m = m & R[:, 0].to(m.device)
    use = m.flatten(1).any(1)
    b2 = dict(b)
    m128 = (F.avg_pool2d(m[:, None].float(), 4)[:, 0] > 0.5).to(torch.uint8) * 255
    b2["tgt_mask128"] = torch.where(use.view(-1, 1, 1).cpu(), m128.cpu(), b["tgt_mask128"])
    p2 = pres.clone()
    p2[:, 0] |= use.cpu()
    return m.cpu(), b2, p2, use.cpu()


class TwigTrainer:
    """Trains MaskTwig on the frozen W1 editor's x0 estimates (mask condition withheld, the twig's use case)."""

    def __init__(self, cfg, data_root, out_dir, device="cuda"):
        from twigs.wan.model import WanEditor, TextBank
        from twigs.wan.train import PairPNGs
        self.cfg, self.out, self.dev = cfg, out_dir, device
        os.makedirs(out_dir, exist_ok=True)
        e = f"{data_root}/edit"
        self.store = EditStore(sorted(f"{e}/{d}" for d in os.listdir(e) if d.startswith("train_") and d != "train_png"))
        self.val = EditStore(f"{e}/test")
        self.ds = PairPNGs(self.store.meta["pairs"], f"{e}/train_png")
        self.vds = PairPNGs(self.val.meta["pairs"], f"{e}/test/png")
        self.ed = WanEditor(device, lora_rank=cfg["lora_rank"], ckpt=cfg["editor"])
        self.ed.vae.to(torch.bfloat16)
        for p in self.ed.tr.parameters():
            p.requires_grad_(False)
        self.ed.tr.eval()
        self.bank = TextBank(f"{e}/wan_text.safetensors", device)
        self.skel = bool(cfg.get("skel", False))
        self.txt = int(cfg.get("txt_dim", 0))
        self.head = MaskTwig(cfg.get("ch", 96), IN_CH + self.skel, self.txt).to(device)
        self.last_txt = None
        self.opt = torch.optim.AdamW(self.head.parameters(), lr=cfg["lr"], weight_decay=0.01)
        self.streams = Streams(cfg["seed"])
        self.log = open(os.path.join(out_dir, "metrics.jsonl"), "a")
        json.dump(cfg, open(os.path.join(out_dir, "config.json"), "w"), indent=1)

    @torch.no_grad()
    def x0_hat(self, batch, pres, t, eps, store):
        from twigs.wan.model import build_context, target_clip
        s, tg, sm, tm, idx = batch
        b = store.gather(idx, "cpu")
        video, mask, R = build_context(s, sm, tm, b, pres, device=self.dev)
        ctrl = self.ed.control(video, mask)
        x0 = self.ed.encode(target_clip(s, tg)).float()
        text = self.bank.get([store.meta["pairs"][i]["text_idx"] for i in idx.tolist()], pres[:, 3])
        t = t.to(self.dev)
        xt = (1 - t.view(-1, 1, 1, 1, 1)) * x0 + t.view(-1, 1, 1, 1, 1) * eps.to(self.dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v = self.ed.velocity(xt, t, text, ctrl).float()
        x0h = xt - t.view(-1, 1, 1, 1, 1) * v
        self.last_txt = pool_text(text) if self.txt else None
        boxm = twig_hint({k: v_.to(self.dev) if torch.is_tensor(v_) else v_ for k, v_ in b.items()}, pres.to(self.dev),
                         self.skel)
        return twig_inputs(x0h, R, sm.to(self.dev), boxm, t), target64(tm.to(self.dev)), R

    def no_mask(self, pres):
        p = pres.clone()
        p[:, 0] = False
        return p

    @torch.no_grad()
    def validate(self, n=64):
        self.head.eval()
        dl = DataLoader(torch.utils.data.Subset(self.vds, range(n)), batch_size=8, num_workers=4)
        out = {}
        for name, bits in (("text", 8), ("pose", 4), ("pose+text", 12)):
            ious, base = [], []
            for tv in tuple(self.cfg.get("val_t", (0.9, 0.7, 0.5))):
                g = gen(4321)
                for batch in dl:
                    B = len(batch[4])
                    pres = present_from_bits([bits] * B, self.val.t["has_pose"][batch[4]])
                    keep = pres[:, 2] if bits & 4 else torch.ones(B, dtype=torch.bool)
                    eps = torch.randn(B, 16, 2, 64, 64, generator=g)
                    x, y, _ = self.x0_hat(batch, pres, torch.full((B,), tv), eps, self.val)
                    p = (torch.sigmoid(self.head(x, self.last_txt)) > 0.5).float()
                    src = target64(batch[2].to(self.dev))          # baseline: object stays where it was
                    for i in torch.nonzero(keep.to(self.dev))[:, 0].tolist():
                        inter, uni = (p[i] * y[i]).sum(), ((p[i] + y[i]) > 0).sum()
                        ious.append(float(inter / uni.clamp_min(1)))
                        bi, bu = (src[i] * y[i]).sum(), ((src[i] + y[i]) > 0).sum()
                        base.append(float(bi / bu.clamp_min(1)))
            out[f"iou_{name}"], out[f"iou_{name}_stay"] = float(np.mean(ious)), float(np.mean(base))
        self.head.train()
        return out

    def run(self):
        cfg = self.cfg
        g = torch.Generator().manual_seed(cfg["seed"])
        dl = DataLoader(self.ds, batch_size=cfg["batch"], shuffle=True, num_workers=cfg.get("workers", 6), drop_last=True,
                        generator=g, persistent_workers=True)
        it = iter(dl)
        v = self.validate()
        v.update(step=0)
        print("[val]", v, flush=True)
        self.log.write(json.dumps(v) + "\n")
        t0, step = time.time(), 0
        while step < cfg["steps"]:
            try:
                batch = next(it)
            except StopIteration:
                it = iter(dl)
                batch = next(it)
            B = len(batch[4])
            pres = self.no_mask(sample_present(self.store.t["has_pose"][batch[4]], self.streams["mask"], cfg["p_empty"],
                                               allowed=(2, 3)))       # R5: no boxes; twig trained where no mask is given
            if cfg.get("t_range"):      # V-P: high noise only, so x0_hat cannot leak the target (theory H: no echo)
                lo, hi = cfg["t_range"]
                t = lo + (hi - lo) * torch.rand(B, generator=self.streams["t"])
            else:
                t = sample_t(B, self.streams["t"])
            eps = torch.randn(B, 16, 2, 64, 64, generator=self.streams["rgb"])
            x, y, _ = self.x0_hat(batch, pres, t, eps, self.store)
            loss = mask_loss(self.head(x, self.last_txt), y)
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            self.opt.step()
            step += 1
            if step % 25 == 0:
                rec = dict(step=step, loss=loss.item(), s_per_step=(time.time() - t0) / step)
                self.log.write(json.dumps(rec) + "\n")
                self.log.flush()
                print(rec, flush=True)
            if step % cfg["val_every"] == 0 or step == cfg["steps"]:
                v = self.validate()
                v.update(step=step)
                print("[val]", v, flush=True)
                self.log.write(json.dumps(v) + "\n")
                torch.save(dict(head=self.head.state_dict(), cfg=cfg, step=step), os.path.join(self.out, f"twig_{step}.pt"))
