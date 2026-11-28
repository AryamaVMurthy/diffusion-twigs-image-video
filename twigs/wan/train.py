"""R4 W1: LoRA fine-tuning of Wan 2.1 VACE 1.3B as a frame editor (flow matching on the 2 latent frames)."""
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, DataLoader

from twigs.edit.train import EditStore, sample_present, present_from_bits
from twigs.rng import Streams, gen
from twigs.train.loss import sample_t
from twigs.wan.data import key_of
from twigs.wan.model import WanEditor, TextBank, build_context, target_clip, drop_source


def loss_weights(R, region_w=0.0, frame0=True):
    """Per-latent weights (B,1,2,64,64) for the flow loss. R (B,1,512,512) bool edit region (VAE stride 8).
    Frame 1 gets 1 + region_w inside R; frame 0 (the given source, trivial to predict) gets 1 or 0.
    region_w=0, frame0=True is the plain mean used by W1."""
    Rl = F.max_pool2d(R.float(), 8)
    return torch.stack([torch.full_like(Rl, 1.0 if frame0 else 0.0), 1 + region_w * Rl], 2)


def weighted_mse(err, w):
    w = w.expand_as(err)
    return (w * err).sum() / w.sum().clamp_min(1e-6)


class PairPNGs(Dataset):
    """(src u8 (3,512,512), tgt u8, src mask bool (512,512), tgt mask bool, row index) from an exported png dir."""

    def __init__(self, pairs, png_dir):
        self.pairs, self.dir = pairs, png_dir

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        k = key_of(self.pairs[i])
        s = torch.from_numpy(np.asarray(Image.open(f"{self.dir}/{k}_src.png").convert("RGB")).copy()).permute(2, 0, 1)
        t = torch.from_numpy(np.asarray(Image.open(f"{self.dir}/{k}_tgt.png").convert("RGB")).copy()).permute(2, 0, 1)
        m = np.load(f"{self.dir}/{k}_masks.npz")
        return s, t, torch.from_numpy(m["src"]), torch.from_numpy(m["tgt"]), i


class WanTrainer:
    def __init__(self, cfg, data_root, out_dir, device="cuda"):
        self.cfg, self.out, self.dev = cfg, out_dir, device
        os.makedirs(out_dir, exist_ok=True)
        e = f"{data_root}/edit"
        self.store = EditStore(sorted(f"{e}/{d}" for d in os.listdir(e) if d.startswith("train_") and d != "train_png"))
        self.val = EditStore(f"{e}/test")
        assert self.store.N == len(self.store.meta["pairs"])
        self.ds = PairPNGs(self.store.meta["pairs"], f"{e}/train_png")
        self.vds = PairPNGs(self.val.meta["pairs"], f"{e}/test/png")
        self.ed = WanEditor(device, lora_rank=cfg["lora_rank"], ckpt=cfg.get("init"))   # init: weights-only warm start
        if cfg.get("vae_bf16", True):   # training-time encodes only (profiled: fp32 control 1.76 s -> bf16 1.14 s per 4)
            self.ed.vae.to(torch.bfloat16)
        if cfg.get("grad_ckpt", False):
            self.ed.tr.enable_gradient_checkpointing()
        self.params = [p for n, p in self.ed.tr.named_parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(self.params, lr=cfg["lr"], weight_decay=0.01, fused=True)
        self.bank = TextBank(f"{e}/wan_text.safetensors", device)
        self.streams = Streams(cfg["seed"])
        self.step = 0
        self.log = open(os.path.join(out_dir, "metrics.jsonl"), "a")
        json.dump(cfg, open(os.path.join(out_dir, "config.json"), "w"), indent=1)

    def batch_loss(self, batch, pres, t, eps, drop_src=None, weights="train"):
        """weights: 'train' (cfg region_w / frame0), 'plain' (unweighted mean, comparable across runs),
        'region' (frame 1 inside R only: how well the change itself is predicted)."""
        s, tg, sm, tm, idx = batch
        b = self.store.gather(idx, "cpu") if self._train else self.val.gather(idx, "cpu")
        video, mask, R = build_context(s, sm, tm, b, pres, device=self.dev)
        ctrl = self.ed.control(video, mask)
        if drop_src is not None and bool(drop_src.any()):   # source-free branch for dual guidance: zero the kept content
            ctrl = drop_source(ctrl, drop_src.to(self.dev))
        x0 = self.ed.encode(target_clip(s, tg))
        pairs = (self.store if self._train else self.val).meta["pairs"]
        text = self.bank.get([pairs[i]["text_idx"] for i in idx.tolist()], pres[:, 3])
        t = t.to(self.dev)
        eps = eps.to(self.dev)
        xt = (1 - t.view(-1, 1, 1, 1, 1)) * x0 + t.view(-1, 1, 1, 1, 1) * eps
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v = self.ed.velocity(xt, t, text, ctrl)
        err = (v.float() - (eps - x0)) ** 2
        if weights == "plain":
            return err.mean()
        if weights == "region":
            w = loss_weights(R, 0.0, False)
            w[:, :, 1] = F.max_pool2d(R.float(), 8)
            return weighted_mse(err, w)
        return weighted_mse(err, loss_weights(R, self.cfg.get("region_w", 0.0), self.cfg.get("frame0", True)))

    @torch.no_grad()
    def val_loss(self, n=32):
        self._train = False
        self.ed.tr.eval()
        dl = DataLoader(torch.utils.data.Subset(self.vds, range(n)), batch_size=8, num_workers=4)
        out = {}
        for name, bits in (("mask", 1), ("text", 8), ("all", 15)):
            acc, accR, g = [], [], gen(1234)
            for batch in dl:
                pres = present_from_bits([bits] * len(batch[4]), self.val.t["has_pose"][batch[4]])
                eps = torch.randn(len(batch[4]), 16, 2, 64, 64, generator=g)
                for tv in (0.3, 0.6, 0.9):
                    tt = torch.full((len(batch[4]),), tv)
                    acc.append(self.batch_loss(batch, pres, tt, eps, weights="plain").item())
                    accR.append(self.batch_loss(batch, pres, tt, eps, weights="region").item())
            out[f"val_{name}"] = float(np.mean(acc))
            out[f"valR_{name}"] = float(np.mean(accR))
        self.ed.tr.train()
        self._train = True
        return out

    def save(self, tag):
        torch.save(dict(model=self.ed.trainable_state_dict(), cfg=self.cfg, step=self.step), os.path.join(self.out, f"ckpt_{tag}.pt"))

    def run(self):
        cfg = self.cfg
        mb, accum = cfg["micro_batch"], cfg["batch"] // cfg["micro_batch"]
        g = torch.Generator().manual_seed(cfg["seed"])
        dl = DataLoader(self.ds, batch_size=mb, shuffle=True, num_workers=cfg.get("workers", 6), drop_last=True,
                        generator=g, persistent_workers=True)
        it = iter(dl)
        self._train = True
        self.ed.tr.train()
        v = self.val_loss()
        v.update(step=0)
        self.log.write(json.dumps(v) + "\n")
        print("[val]", v, flush=True)
        t0 = time.time()
        while self.step < cfg["steps"]:
            self.opt.zero_grad(set_to_none=True)
            tot = 0.0
            for _ in range(accum):
                try:
                    batch = next(it)
                except StopIteration:
                    it = iter(dl)
                    batch = next(it)
                n = len(batch[4])
                pres = sample_present(self.store.t["has_pose"][batch[4]], self.streams["mask"], cfg["p_empty"])
                t = sample_t(n, self.streams["t"])
                eps = torch.randn(n, 16, 2, 64, 64, generator=self.streams["rgb"])
                drop = torch.rand(n, generator=self.streams["caption"]) < cfg.get("p_drop_src", 0.0)
                loss = self.batch_loss(batch, pres, t, eps, drop) / accum
                loss.backward()
                tot += loss.item()
            gn = torch.nn.utils.clip_grad_norm_(self.params, 1.0)
            f = min(1.0, (self.step + 1) / cfg["warmup"])
            for gp in self.opt.param_groups:
                gp["lr"] = cfg["lr"] * f
            self.opt.step()
            self.step += 1
            if self.step % 10 == 0:
                rec = dict(step=self.step, loss=tot, gn=gn.item(), s_per_step=(time.time() - t0) / self.step,
                           vram_gb=torch.cuda.max_memory_allocated() / 2**30)
                self.log.write(json.dumps(rec) + "\n")
                self.log.flush()
                if self.step % 50 == 0 or self.step <= 20:
                    print(rec, flush=True)
            if self.step in cfg["ckpt_steps"] or self.step == cfg["steps"]:
                v = self.val_loss()
                v.update(step=self.step, elapsed_s=time.time() - t0)
                self.log.write(json.dumps(v) + "\n")
                print("[val]", v, flush=True)
                self.save(self.step)
