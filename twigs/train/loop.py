"""Training loop (plan §5). Runs inside a Modal GPU container."""
import json
import math
import os
import time

import torch
import torch.nn.functional as F

from twigs.config import TrainConfig
from twigs.constants import TWIGS, CH, VAE_SCALE, COND_MODS
from twigs.data.masking import sample_spec, build_conditions, spec_from_eval, null_conditions, class_text_source
from twigs.data.store import Store
from twigs.model.sana import build_model, assert_frozen, param_counts, load_vae
from twigs.rng import Streams, gen
from twigs.train.loss import sample_t, corrupt, masked_mse, clean_states, twig_weights


def _groups(model):
    g = {"lora": [], "fixed_enc": [], "evol_enc": [], "heads": [], "to_hidden": [], "inject": []}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        g.setdefault("lora" if "lora_" in n else n.split(".")[0], []).append(p)
    return g


def _gnorm(ps):
    gs = [p.grad.detach().float().norm() for p in ps if p.grad is not None]
    return torch.stack(gs).norm().item() if gs else 0.0


class Trainer:
    def __init__(self, cfg: TrainConfig, train_paths, val_paths, out_dir, device="cuda"):
        self.cfg, self.out, self.dev = cfg, out_dir, torch.device(device)
        os.makedirs(out_dir, exist_ok=True)
        t0 = time.time()
        self.store = Store(train_paths, device="cpu")
        self.val = Store(val_paths, device="cpu")
        for st in (self.store, self.val):
            st.append_class_text = cfg.class_text_append
        self.model = build_model(cfg.variant, twigs=cfg.twigs, device=device, lora_rank=cfg.lora_rank, twig_param=cfg.twig_param,
                                 twig_stopgrad=cfg.twig_stopgrad, hints=cfg.hints, class_emb=cfg.class_emb,
                                 cnet_blocks=cfg.cnet_blocks)
        assert_frozen(self.model)
        if self.dev.type == "cuda" and torch.cuda.get_device_properties(0).total_memory < 40 * 2**30:
            self.model.tr.enable_gradient_checkpointing()
            print("[init] gradient checkpointing on (<40GB GPU)", flush=True)
        self.groups = _groups(self.model)
        lora = self.groups["lora"]
        new = [p for k, v in self.groups.items() if k != "lora" for p in v]
        self.opt = torch.optim.AdamW([{"params": lora, "lr": cfg.lr_lora}, {"params": new, "lr": cfg.lr_new}],
                                     betas=(0.9, 0.999), eps=1e-8, weight_decay=cfg.weight_decay,
                                     fused=self.dev.type == "cuda")
        self.base_lrs = [cfg.lr_lora, cfg.lr_new]
        self.streams = Streams(cfg.seed)
        self.step = 0
        self.perm, self.pos = None, 0
        self.n_train = cfg.overfit or self.store.N
        self.shared = self.groups["lora"] + self.groups["inject"] + self.groups["to_hidden"]
        self.log_f = open(os.path.join(out_dir, "metrics.jsonl"), "a")
        json.dump(cfg.to_dict(), open(os.path.join(out_dir, "config.json"), "w"), indent=1)
        json.dump(param_counts(self.model), open(os.path.join(out_dir, "param_counts.json"), "w"), indent=1)
        self._fixed_val = None
        self.vae = None
        print(f"[init] {time.time() - t0:.1f}s  N={self.store.N} params={param_counts(self.model)}", flush=True)

    # ---- data ----------------------------------------------------------------------------
    def _next_idx(self, B):
        out, have = [], 0
        while have < B:
            if self.perm is None or self.pos >= len(self.perm):
                self.perm = torch.randperm(self.n_train, generator=self.streams["order"])
                self.pos = 0
            take = min(B - have, len(self.perm) - self.pos)
            out.append(self.perm[self.pos:self.pos + take])
            self.pos += take
            have += take
        return torch.cat(out)

    def make_batch(self, store, idx, spec, t, eps):
        b = store.gather(idx, self.dev)
        cond = build_conditions(spec, b, self.dev)
        cs = class_text_source(spec.present, self.cfg.class_text_append) if self.cfg.class_text else None
        if cs is not None and self.cfg.list_dropout > 0:   # R5: teach the trunk to use a class list without a seg map
            drop = torch.rand(len(cs), generator=self.streams["list"]) < self.cfg.list_dropout
            cs = torch.where(drop & ~spec.present[:, 1] & (cs == 0), torch.ones_like(cs), cs)
        emb, mask = store.text(idx, spec.caption_idx, spec.present[:, 0], self.dev, class_src=cs)
        x0 = clean_states(b)
        zt, tgt = {}, {}
        for k in ("rgb", *TWIGS):
            zt[k], tgt[k] = corrupt(x0[k], t.to(self.dev), eps[k].to(self.dev))
        return b, cond, (emb, mask), zt, tgt

    def draw_noise(self, B, shapes=None):
        eps = {"rgb": torch.randn(B, 32, 16, 16, generator=self.streams["rgb"])}
        for m in TWIGS:   # always draw every twig's noise so streams stay matched across variants (D13)
            eps[m] = torch.randn(B, CH[m], 16, 16, generator=self.streams[m])
        return eps

    # ---- loss ----------------------------------------------------------------------------
    def losses(self, b, cond, text, zt, tgt, t):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.dev.type == "cuda"):
            v_rgb, v_tw = self.model(zt["rgb"], {m: zt[m] for m in self.model.twigs}, t.to(self.dev), *text, cond)
        L = {"rgb": masked_mse(v_rgb, tgt["rgb"])}
        if self.model.record:
            per = (v_rgb.float() - tgt["rgb"]).pow(2).flatten(1).mean(1).detach().cpu()
            bins = torch.clamp((t * 5).long(), max=4)
            self.model.stats["tbin"] = {int(k): per[bins == k].mean().item() for k in bins.unique()}
        w = twig_weights(b)
        for m in self.model.twigs:
            L[m] = masked_mse(v_tw[m], tgt[m], w[m])
        total = L["rgb"] + self.cfg.twig_w * sum(L[m] for m in self.model.twigs)
        return total, L

    def _lr(self):
        f = min(1.0, (self.step + 1) / max(1, self.cfg.warmup))
        for g, base in zip(self.opt.param_groups, self.base_lrs):
            g["lr"] = base * f

    @torch.no_grad()
    def route_cond(self, b, cond, text, spec, B):
        """R5 T-L: the twig loop inside training. Seg-absent rows (prob. route_p) receive the model's OWN stop-gradient
        twig layout -- read from a noisier copy of the same image at t' ~ U(route_t), as at the sampling loop points --
        as a partial supplied seg map (twigs.sample.route), so the trunk learns to use imperfect twig-routed layouts."""
        from twigs.model.sana import load_vae
        from twigs.sample.route import SegRoute
        g = self.streams["list"]
        sel = (~spec.present[:, 1]) & (torch.rand(B, generator=g) < self.cfg.route_p)
        if not bool(sel.any()):
            return cond
        if self.vae is None:
            self.vae = load_vae(device=self.dev)
        lo, hi = self.cfg.route_t
        tr = (lo + (hi - lo) * torch.rand(B, generator=g)).to(self.dev)
        x0 = clean_states(b)
        z2 = {k: corrupt(x0[k], tr, torch.randn(x0[k].shape, generator=g).to(self.dev))[0] for k in ("rgb", *self.model.twigs)}
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.dev.type == "cuda"):
            _, vt = self.model(z2["rgb"], {m: z2[m] for m in self.model.twigs}, tr, *text, cond)
        x0seg = z2["seg"].float() - tr.view(-1, 1, 1, 1) * vt["seg"].float()
        new = SegRoute(sel, self.vae, points=(0,), conf=self.cfg.route_conf, erode=self.cfg.route_erode)(0, x0seg, cond)
        return new if new is not None else cond

    def train_step(self):
        cfg, B = self.cfg, self.cfg.batch
        idx = self._next_idx(B)
        nb = self.store.t["n_boxes"][idx]
        spec = sample_spec(nb, self.store.nmax, self.streams["mask"], self.streams["caption"], self.store.n_caps,
                           p_empty=cfg.p_empty, p_partial=cfg.p_partial,
                           allowed=tuple(COND_MODS.index(m) for m in cfg.mods))
        t = sample_t(B, self.streams["t"], cfg.t_scheme)
        eps = self.draw_noise(B)
        b, cond, text, zt, tgt = self.make_batch(self.store, idx, spec, t, eps)
        if cfg.route_p > 0 and "seg" in self.model.twigs:
            cond = self.route_cond(b, cond, text, spec, B)
        log = self.step % cfg.log_every == 0
        self.model.record = log
        total, L = self.losses(b, cond, text, zt, tgt, t)
        self.model.record = False
        rec = {}
        if self.step % cfg.gradscale_every == 0 and self.model.twigs:
            for k, v in L.items():
                gs = torch.autograd.grad(v, self.shared, retain_graph=True, allow_unused=True)
                norms = [g.float().norm() for g in gs if g is not None]
                rec[f"gscale_{k}"] = torch.stack(norms).norm().item() if norms else 0.0
        self.opt.zero_grad(set_to_none=True)
        total.backward()
        if log:
            rec.update({f"gn_{k}": _gnorm(v) for k, v in self.groups.items() if v})
        gn = torch.nn.utils.clip_grad_norm_([p for v in self.groups.values() for p in v], cfg.grad_clip)
        self._lr()
        self.opt.step()
        self.step += 1
        if log:
            rec.update(step=self.step, loss=total.item(), gn_total=gn.item(), lr=self.opt.param_groups[0]["lr"],
                       **{f"L_{k}": v.item() for k, v in L.items()})
            st = self.model.stats
            for k, v in st.get("tbin", {}).items():
                rec[f"L_rgb_t{k}"] = v
            for blk in self.model.inject_blocks:
                if f"rnorm{blk}" in st and f"hnorm{blk}" in st:
                    rec[f"inj_ratio{blk}"] = st[f"rnorm{blk}"] / max(st[f"hnorm{blk}"], 1e-8)
        return rec

    # ---- validation ----------------------------------------------------------------------
    @torch.no_grad()
    def val_loss(self):
        self.model.eval()
        n = min(self.cfg.val_n, self.val.N)
        idx = torch.arange(n)
        g = gen(1234)
        eps = {"rgb": torch.randn(n, 32, 16, 16, generator=g), **{m: torch.randn(n, CH[m], 16, 16, generator=g) for m in TWIGS}}
        out = {}
        for name, bits in (("all4", 15), ("empty", 0)):
            spec = spec_from_eval([bits] * n, self.val.t["n_boxes"][idx], self.val.nmax, "full", seeds=list(range(n)))
            acc = {}
            for tv in (0.1, 0.3, 0.5, 0.7, 0.9):
                t = torch.full((n,), tv)
                for s in range(0, n, 32):
                    sl = slice(s, s + 32)
                    sub = type(spec)(spec.present[sl], {k: v[sl] for k, v in spec.cellvis.items()}, spec.box_keep[sl], spec.caption_idx[sl])
                    b, cond, text, zt, tgt = self.make_batch(self.val, idx[sl], sub, t[sl], {k: v[sl] for k, v in eps.items()})
                    _, L = self.losses(b, cond, text, zt, tgt, t[sl])
                    for k, v in L.items():
                        acc.setdefault(k, []).append(v.item())
            for k, v in acc.items():
                out[f"val_{name}_{k}"] = sum(v) / len(v)
        self.model.train()
        return out

    @torch.no_grad()
    def sample_grid(self, tag):
        from PIL import Image
        from twigs.sample.sample import sample
        if self.vae is None:
            self.vae = load_vae(device=self.dev)
        self.model.eval()
        src = self.store if self.cfg.overfit else self.val    # overfit runs sample their own training images
        n = min(self.cfg.sample_n, src.N)
        idx = torch.arange(n)
        rows = []
        for bits, cfg_s in ((15, 1.0), (15, 3.0), (1, 3.0)):
            spec = spec_from_eval([bits] * n, src.t["n_boxes"][idx], src.nmax, "full", seeds=list(range(n)))
            b = src.gather(idx, self.dev)
            cond = build_conditions(spec, b, self.dev)
            text = src.text(idx, spec.caption_idx, spec.present[:, 0], self.dev,
                            class_src=class_text_source(spec.present, self.cfg.class_text_append) if self.cfg.class_text else None)
            ntext = src.text(idx, spec.caption_idx, torch.zeros(n, dtype=torch.bool), self.dev)
            g = gen(99)
            z0 = {"rgb": torch.randn(n, 32, 16, 16, generator=g).to(self.dev),
                  **{m: torch.randn(n, CH[m], 16, 16, generator=g).to(self.dev) for m in TWIGS}}
            z, _ = sample(self.model, cond, text, z0, cfg_scale=cfg_s, null_cond=null_conditions(cond), null_text=ntext)
            img = self.vae.decode(z["rgb"] / VAE_SCALE).sample.clamp(-1, 1)
            rows.append(((img + 1) * 127.5).round().byte().cpu())
        ref = self.vae.decode(src.gather(idx, self.dev)["latent"].float() / VAE_SCALE).sample.clamp(-1, 1)
        rows.insert(0, ((ref + 1) * 127.5).round().byte().cpu())
        grid = torch.cat([torch.cat(list(r), 2) for r in rows], 1)  # (3, rows*512, n*512)
        grid = F.interpolate(grid[None].float(), scale_factor=0.25, mode="area")[0].round().byte()
        Image.fromarray(grid.permute(1, 2, 0).numpy()).save(os.path.join(self.out, f"samples_{tag}.jpg"), quality=90)
        self.model.train()

    # ---- checkpoint ----------------------------------------------------------------------
    def save(self, tag):
        sd = dict(model=self.model.trainable_state_dict(), opt=self.opt.state_dict(), step=self.step,
                  streams=self.streams.state_dict(), perm=self.perm, pos=self.pos, cfg=self.cfg.to_dict())
        p = os.path.join(self.out, f"ckpt_{tag}.pt")
        torch.save(sd, p + ".tmp")
        os.replace(p + ".tmp", p)
        return p

    def load(self, path):
        sd = torch.load(path, map_location="cpu", weights_only=True)
        self.model.load_trainable_state_dict(sd["model"])
        self.opt.load_state_dict(sd["opt"])
        self.step, self.perm, self.pos = sd["step"], sd["perm"], sd["pos"]
        self.streams.load_state_dict(sd["streams"])

    def run(self, steps=None, commit=lambda: None, ckpt_steps=None, samples=True):
        steps = steps or self.cfg.steps
        ckpt_steps = set(ckpt_steps if ckpt_steps is not None else self.cfg.ckpt_steps) | {steps}
        self.model.train()
        t0, tl = time.time(), time.time()
        while self.step < steps:
            rec = self.train_step()
            if rec:
                now = time.time()
                rec["s_per_step"] = (now - tl) / self.cfg.log_every if self.step > 1 else None
                tl = now
                if torch.cuda.is_available():
                    rec["vram_gb"] = torch.cuda.max_memory_allocated() / 2**30
                self.log_f.write(json.dumps(rec) + "\n")
                self.log_f.flush()
                if self.step % (self.cfg.log_every * 10) == 1 or self.step < 30:
                    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()
                           if k.startswith(("step", "L_", "loss", "s_per", "inj", "vram"))}, flush=True)
            if self.step in ckpt_steps:
                v = self.val_loss()
                v.update(step=self.step, elapsed_s=time.time() - t0)
                self.log_f.write(json.dumps(v) + "\n")
                self.log_f.flush()
                print("[val]", v, flush=True)
                self.save(str(self.step))
                if samples:
                    self.sample_grid(str(self.step))
                commit()
        return time.time() - t0
