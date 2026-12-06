"""Edit data store, condition sampling, training loop and sampler (plan R3.3)."""
import json
import os
import time

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from twigs.constants import VAE_SCALE
from twigs.edit.model import build_edit_model, gauss_heatmaps, CHANGE_MODS
from twigs.rng import Streams, gen
from twigs.train.loss import sample_t, corrupt, masked_mse


class EditStore:
    def __init__(self, paths, device="cpu", text_path=None):
        paths = [paths] if isinstance(paths, str) else list(paths)
        maps = [load_file(os.path.join(p, "maps.safetensors")) for p in paths]
        self.t = {k: torch.cat([m[k] for m in maps]) for k in maps[0]}
        self.meta = {"pairs": [x for p in paths for x in json.load(open(os.path.join(p, "meta.json")))["pairs"]]}
        text_path = text_path or os.path.join(os.path.dirname(paths[0].rstrip("/")), "text.safetensors")
        if os.path.exists(text_path):       # Sana text embeddings; the Wan editor uses its own umT5 bank instead
            txt = load_file(text_path)
            self.text_packed, self.text_offsets = txt["text_packed"], txt["text_offsets"]
            self.null = txt["null"]
        else:
            self.text_packed = self.text_offsets = self.null = None
        self.text_idx = torch.tensor([p["text_idx"] for p in self.meta["pairs"]])
        self.N = self.t["src_latent"].shape[0]
        if torch.cuda.is_available() and device == "cpu":
            self.t = {k: v.pin_memory() for k, v in self.t.items()}

    def gather(self, idx, device):
        return {k: v[idx].to(device, non_blocking=True) for k, v in self.t.items()}

    def text(self, idx, use, device):
        embs = [self.text_packed[self.text_offsets[j]:self.text_offsets[j + 1]] if u else self.null
                for j, u in zip(self.text_idx[idx].tolist(), use.tolist())]
        L = max(e.shape[0] for e in embs)
        out = torch.zeros(len(embs), L, embs[0].shape[1], dtype=embs[0].dtype)
        mask = torch.zeros(len(embs), L, dtype=torch.long)
        for k, e in enumerate(embs):
            out[k, :e.shape[0]] = e
            mask[k, :e.shape[0]] = 1
        return out.to(device), mask.to(device)


def sample_present(has_pose, g, p_empty=0.1, allowed=(0, 1, 2, 3)):
    """(B,4) bool over CHANGE_MODS; uniform subset size then uniform subset; pose only valid for persons.
    allowed: CHANGE_MODS indices that may be supplied (R5 drops box: (0, 2, 3))."""
    B = has_pose.shape[0]
    pres = torch.zeros(B, 4, dtype=torch.bool)
    for i in range(B):
        if torch.rand((), generator=g).item() < p_empty:
            continue
        avail = [j for j in allowed if j != 2 or bool(has_pose[i])]
        k = int(torch.randint(1, len(avail) + 1, (), generator=g))
        perm = torch.randperm(len(avail), generator=g)[:k]
        pres[i, [avail[j] for j in perm]] = True
    return pres


def present_from_bits(bits, has_pose):
    pres = torch.tensor([[(b >> j) & 1 for j in range(4)] for b in bits], dtype=torch.bool)
    pres[:, 2] &= has_pose.bool().cpu()
    return pres


def build_edit_conditions(b, pres, device):
    pres = pres.to(device)
    pf = pres.float()
    B = pres.shape[0]
    m64 = F.avg_pool2d(b["tgt_mask128"].float()[:, None] / 255, 2)
    bx = b["tgt_box"].float()
    g = torch.arange(64, device=device).float() * 8 + 4
    box64 = ((g[None, None, :] >= bx[:, 0, None, None]) & (g[None, None, :] < bx[:, 2, None, None]) &
             (g[None, :, None] >= bx[:, 1, None, None]) & (g[None, :, None] < bx[:, 3, None, None])).float()[:, None]
    hm = gauss_heatmaps(b["kp"].float(), b["has_pose"].bool())
    ones = torch.ones(B, 1, 64, 64, device=device)
    cond = {"src_mask": F.avg_pool2d(b["src_mask128"].float()[:, None] / 255, 2),
            "mask": (m64, ones * pf[:, 0, None, None, None], pf[:, 0]),
            "box": (box64, ones * pf[:, 1, None, None, None], pf[:, 1]),
            "pose": (hm, ones * pf[:, 2, None, None, None], pf[:, 2]),
            "_hint": {"mask": b["hint_mask"].float() * pf[:, 0, None, None, None],
                      "box": b["hint_box"].float() * pf[:, 1, None, None, None],
                      "pose": b["hint_pose"].float() * pf[:, 2, None, None, None]}}
    return cond


def twig_target(b):
    return 2 * F.avg_pool2d(b["tgt_mask128"].float()[:, None] / 255, 8) - 1      # (B,1,16,16) in [-1,1]


class EditTrainer:
    def __init__(self, cfg, train_path, val_path, out_dir, device="cuda"):
        self.cfg, self.out, self.dev = cfg, out_dir, torch.device(device)
        os.makedirs(out_dir, exist_ok=True)
        self.store, self.val = EditStore(train_path), EditStore(val_path)
        self.model = build_edit_model(twig=cfg["twig"], device=device, lora_rank=cfg["lora_rank"],
                                      feedback_after=cfg["feedback_after"], src_mode=cfg.get("src_mode", "channel"))
        lora = [p for n, p in self.model.named_parameters() if p.requires_grad and "lora_" in n]
        new = [p for n, p in self.model.named_parameters() if p.requires_grad and "lora_" not in n]
        self.opt = torch.optim.AdamW([{"params": lora, "lr": cfg["lr_lora"]}, {"params": new, "lr": cfg["lr_new"]}],
                                     weight_decay=0.01, fused=self.dev.type == "cuda")
        self.base_lrs = [cfg["lr_lora"], cfg["lr_new"]]
        self.params = lora + new
        self.streams = Streams(cfg["seed"])
        self.step, self.perm, self.pos, self.warm0 = 0, None, 0, 0
        self.log = open(os.path.join(out_dir, "metrics.jsonl"), "a")
        json.dump(cfg, open(os.path.join(out_dir, "config.json"), "w"), indent=1)

    def _idx(self, B):
        out, have = [], 0
        while have < B:
            if self.perm is None or self.pos >= len(self.perm):
                self.perm, self.pos = torch.randperm(self.store.N, generator=self.streams["order"]), 0
            take = min(B - have, len(self.perm) - self.pos)
            out.append(self.perm[self.pos:self.pos + take])
            self.pos += take
            have += take
        return torch.cat(out)

    def batch_loss(self, store, idx, pres, t, eps, eps_tw, drop_src):
        b = store.gather(idx, self.dev)
        cond = build_edit_conditions(b, pres, self.dev)
        text = store.text(idx, pres[:, 3], self.dev)
        src = b["src_latent"].float() * (~drop_src.to(self.dev)).float()[:, None, None, None]
        zt, tgt = corrupt(b["tgt_latent"].float(), t.to(self.dev), eps.to(self.dev))
        z_tw = tw_tgt = None
        if self.model.twig:
            z_tw, tw_tgt = corrupt(twig_target(b), t.to(self.dev), eps_tw.to(self.dev))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.dev.type == "cuda"):
            v, v_tw = self.model(zt, src, t.to(self.dev), *text, cond, z_twig=z_tw)
        L = {"rgb": masked_mse(v, tgt)}
        if self.model.twig:
            L["twig"] = masked_mse(v_tw, tw_tgt)
        return L["rgb"] + self.cfg["twig_w"] * L.get("twig", 0), L

    def train_step(self):
        B = self.cfg["batch"]
        idx = self._idx(B)
        pres = sample_present(self.store.t["has_pose"][idx], self.streams["mask"], self.cfg["p_empty"])
        drop_src = torch.rand(B, generator=self.streams["caption"]) < self.cfg["p_drop_src"]
        t = sample_t(B, self.streams["t"])
        eps = torch.randn(B, 32, 16, 16, generator=self.streams["rgb"])
        eps_tw = torch.randn(B, 1, 16, 16, generator=self.streams["seg"])
        total, L = self.batch_loss(self.store, idx, pres, t, eps, eps_tw, drop_src)
        self.opt.zero_grad(set_to_none=True)
        total.backward()
        gn = torch.nn.utils.clip_grad_norm_(self.params, 1.0)
        f = min(1.0, (self.step - self.warm0 + 1) / self.cfg["warmup"])
        for gp, base in zip(self.opt.param_groups, self.base_lrs):
            gp["lr"] = base * f
        self.opt.step()
        self.step += 1
        return dict(step=self.step, loss=total.item(), gn=gn.item(), **{f"L_{k}": v.item() for k, v in L.items()})

    @torch.no_grad()
    def val_loss(self, n=64):
        self.model.eval()
        n = min(n, self.val.N)
        idx = torch.arange(n)
        g = gen(1234)
        eps, eps_tw = torch.randn(n, 32, 16, 16, generator=g), torch.randn(n, 1, 16, 16, generator=g)
        out = {}
        for name, bits in (("mask", 1), ("text", 8), ("all", 15), ("none", 0)):
            pres = present_from_bits([bits] * n, self.val.t["has_pose"][idx])
            acc = []
            for tv in (0.3, 0.6, 0.9):
                t = torch.full((n,), tv)
                _, L = self.batch_loss(self.val, idx, pres, t, eps, eps_tw, torch.zeros(n, dtype=torch.bool))
                acc.append(L["rgb"].item())
            out[f"val_{name}"] = sum(acc) / len(acc)
        self.model.train()
        return out

    def init_from(self, path):
        """Weights-only warm start (edit checkpoints carry no optimizer state): continue the step count and
        re-warm the fresh optimizer over cfg['warmup'] steps."""
        sd = torch.load(path, map_location="cpu", weights_only=True)
        self.model.load_trainable_state_dict(sd["model"])
        self.step = self.warm0 = int(sd["step"])

    def save(self, tag):
        torch.save(dict(model=self.model.trainable_state_dict(), cfg=self.cfg, step=self.step), os.path.join(self.out, f"ckpt_{tag}.pt"))

    def run(self, commit=lambda: None):
        t0 = time.time()
        self.model.train()
        while self.step < self.cfg["steps"]:
            rec = self.train_step()
            if self.step % 20 == 0:
                rec["elapsed"] = time.time() - t0
                self.log.write(json.dumps(rec) + "\n")
                self.log.flush()
            if self.step % 500 == 1:
                print(rec, flush=True)
            if self.step in self.cfg["ckpt_steps"] or self.step == self.cfg["steps"]:
                v = self.val_loss()
                v.update(step=self.step)
                print("[val]", v, flush=True)
                self.log.write(json.dumps(v) + "\n")
                self.log.flush()
                self.save(str(self.step))
                commit()
        return time.time() - t0


def supplied_target_box(b, pres):
    """(B,4) target box (512-px coords) from the SUPPLIED change conditions only, and (B,) validity:
    box given -> tgt_box; else mask given -> tight box of the target mask; else pose -> keypoint extent padded 15%;
    else (text only) invalid."""
    B, dev = pres.shape[0], b["tgt_box"].device
    pres = pres.to(dev)
    box, ok = torch.zeros(B, 4, device=dev), torch.zeros(B, dtype=torch.bool, device=dev)
    m = b["tgt_mask128"] > 127
    for i in range(B):
        if pres[i, 1]:
            box[i], ok[i] = b["tgt_box"][i].float(), True
        elif pres[i, 0] and m[i].any():
            ys, xs = torch.nonzero(m[i], as_tuple=True)
            box[i], ok[i] = torch.stack([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]).float() * 4, True
        elif pres[i, 2]:
            k = b["kp"][i].float()
            v = k[:, 2] > 0.3
            if v.sum() >= 2:
                x1, y1, x2, y2 = k[v, 0].min(), k[v, 1].min(), k[v, 0].max(), k[v, 1].max()
                pw, ph = 0.15 * (x2 - x1) + 8, 0.15 * (y2 - y1) + 8
                box[i], ok[i] = torch.stack([x1 - pw, y1 - ph, x2 + pw, y2 + ph]).clamp(0, 512), True
    return box, ok


def change_region(b, has_target, dil_src=1, dil_tgt=1, dil_none=3, pres=None):
    """Token-level (B,1,16,16) region allowed to change: dilated source-object mask, plus the dilated target
    mask/box when the change spec gives it (has_target); otherwise a wider dilation of the source mask.
    With pres (B,4), only SUPPLIED target information is used (mask only if given; box from supplied_target_box)."""
    src = F.avg_pool2d(b["src_mask128"].float()[:, None] / 255, 8) > 0.02
    tgt = F.avg_pool2d(b["tgt_mask128"].float()[:, None] / 255, 8) > 0.02
    if pres is not None:
        bxp, ok = supplied_target_box(b, pres)
        tgt = tgt & pres[:, 0].to(src.device).view(-1, 1, 1, 1)
    else:
        bxp, ok = b["tgt_box"].float(), torch.ones(src.shape[0], dtype=torch.bool, device=src.device)
    bx = bxp / 32
    g = torch.arange(16, device=src.device).float() + 0.5
    boxm = ((g[None, None, :] >= bx[:, 0, None, None]) & (g[None, None, :] <= bx[:, 2, None, None]) &
            (g[None, :, None] >= bx[:, 1, None, None]) & (g[None, :, None] <= bx[:, 3, None, None]))[:, None]
    boxm = boxm & ok.view(-1, 1, 1, 1)
    dil = lambda m, k: F.max_pool2d(m.float(), 2 * k + 1, 1, k) > 0
    ht = has_target.to(src.device).view(-1, 1, 1, 1)
    with_t = dil(src, dil_src) | dil(tgt | boxm, dil_tgt)
    return torch.where(ht, with_t, dil(src, dil_none))


@torch.no_grad()
def edit_sample(model, src, text, null_text, cond, null_cond, n_steps=20, cfg_scale=2.0, seed_noise=None, twig_noise=None,
                region=None, twig_region=False, src_region=None, src_cfg=None, anchor=None, anchor_mask=None, anchor_t=0.5):
    """region (B,1,16,16) bool: if given, latent blending keeps everything outside it equal to the noised source.
    src_cfg: if set, InstructPix2Pix dual guidance  u(0,0) + src_cfg*(u(src,0)-u(0,0)) + cfg_scale*(v(src,c)-u(src,0)),
    where the source-free branch zeros the source latent (as p_drop_src did in training).
    anchor (B,32,16,16) / anchor_mask (B,1,16,16): warped-source latent; while t > anchor_t the masked tokens are
    clamped to the noised anchor (appearance carried over at the coarse steps), then released so the editor can fix
    pose, occlusion and boundaries."""
    from twigs.sample.solvers import make_solver
    dev = src.device
    keys = ["rgb"] + (["twig"] if model.twig else [])
    S = make_solver("dpm2m", n_steps, dev, keys)
    z = {"rgb": seed_noise.clone().float()}
    if model.twig:
        z["twig"] = twig_noise.clone().float()
    B = src.shape[0]
    for i in range(n_steps):
        t = S.ts[i].expand(B)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            v, vt = model(z["rgb"], src, t, *text, cond, z_twig=z.get("twig"))
            if cfg_scale != 1.0 or src_cfg is not None:
                u, ut = model(z["rgb"], src, t, *null_text, null_cond, z_twig=z.get("twig"))
            if src_cfg is not None:
                u0, ut0 = model(z["rgb"], torch.zeros_like(src), t, *null_text, null_cond, z_twig=z.get("twig"))
        v = v.float()
        if src_cfg is not None:
            v = u0.float() + src_cfg * (u.float() - u0.float()) + cfg_scale * (v - u.float())
        elif cfg_scale != 1.0:
            v = u.float() + cfg_scale * (v - u.float())
        vel = {"rgb": v}
        if model.twig:
            vt = vt.float()
            if src_cfg is not None:
                vt = ut0.float() + src_cfg * (ut.float() - ut0.float()) + cfg_scale * (vt - ut.float())
            elif cfg_scale != 1.0:
                vt = ut.float() + cfg_scale * (vt - ut.float())
            vel["twig"] = vt
        if twig_region and model.twig:   # dynamic region: source object + the twig's current target-mask estimate
            x0_tw = z["twig"] - S.ts[i] * vel["twig"]
            plan = F.max_pool2d((x0_tw > 0).float(), 3, 1, 1) > 0
            region = src_region | plan
        z = {k: S.step(i, k, vel[k], z[k]) for k in keys}
        if anchor is not None and float(S.ts[i + 1]) > anchor_t:
            tn, am = S.ts[i + 1], anchor_mask.float()
            z["rgb"] = am * ((1 - tn) * anchor.float() + tn * seed_noise.float()) + (1 - am) * z["rgb"]
        if region is not None:
            tn = S.ts[i + 1]
            keep = (~region).float()
            z["rgb"] = keep * ((1 - tn) * src.float() + tn * seed_noise.float()) + (1 - keep) * z["rgb"]
    if region is not None:
        z["_region"] = region
    return z
