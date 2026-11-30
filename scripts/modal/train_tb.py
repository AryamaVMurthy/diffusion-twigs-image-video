"""Sana T-B recipe on PixelDiT (one H100): COCO LoRA r8 + three stop-gradient twigs (seg, depth, presence) in one pass.

Matches the published Sana T-B image setup where it matters for the unconditional / self-prompting evaluation:
same 15k COCO train images (twigs.data.coco.select(train, 15000, seed 0)), 512 px, rank-8 LoRA on the attention of
the trunk, twig heads reading the trunk's final hidden grid with stop-gradient, batch 32, lr 1e-4 (LoRA) / 3e-4
(heads), 200 warm-up steps, grad clip 1. Prompts: empty / class list / caption so the trunk learns unconditional
generation and to consume class-list prompts (the twig self-prompting pathway). Weights go to a private HF repo.
"""
import argparse
import json
import math
import os
import random
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from twigs.constants import N_SEG, VOID
from twigs.data import coco as source
from twigs.data.preprocess import ImgDS, class_list_text
from twigs.model.presence_backbone import GEMMA, load_pixeldit
from twigs.train.presence import PresenceTwig, presence_target

RES, GRID, WIDTH = 512, 32, 1536
FLOW_SHIFT = 3.0


def report(**d):
    print("::orx:: " + json.dumps(d), flush=True)


class LoRALinear(nn.Module):
    def __init__(self, base, r=8, alpha=8):
        super().__init__()
        self.base, self.scale = base, alpha / r
        self.A = nn.Parameter(torch.randn(r, base.in_features) / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.A.to(x.dtype)), self.B.to(x.dtype)) * self.scale


def add_lora(net, r=8):
    n = 0
    for blk in net.patch_blocks:
        for name in ("qkv_x", "qkv_y", "proj_x", "proj_y"):
            setattr(blk.attn, name, LoRALinear(getattr(blk.attn, name), r, r))
            n += 1
    return n


class GridHead(nn.Module):
    def __init__(self, d, out, ch=256):
        super().__init__()
        self.proj = nn.Sequential(nn.Conv2d(d, ch, 1), nn.SiLU(), nn.Conv2d(ch, ch, 3, padding=1), nn.SiLU())
        self.temb = nn.Sequential(nn.Linear(1, ch), nn.SiLU())
        self.out = nn.Conv2d(ch, out, 1)

    def forward(self, h, t):
        return self.out(self.proj(h) + self.temb(t.float().view(-1, 1))[:, :, None, None])


def prepare(root):
    for name in ("ANN_URL", "PAN_URL", "IMG_URL"):
        setattr(source, name, getattr(source, name).replace("http://images.cocodataset.org",
                                                            "https://s3.amazonaws.com/images.cocodataset.org"))
    source.download_annotations(str(root))
    tr, pnames, _ = source.build_records(str(root), "train2017")
    train = source.select(tr, 15000, 0)
    source.download_images(train, "train2017", str(root), workers=64)
    source.extract_panoptic(train, "train2017", str(root))
    return train, pnames


@torch.no_grad()
def depth_labels(ds, device, bs=64):
    from transformers import AutoModelForDepthEstimation
    m = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf").to(device).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    out = torch.zeros(len(ds), GRID, GRID, dtype=torch.float16)
    dl = torch.utils.data.DataLoader(list(range(len(ds))), batch_size=bs)
    for idx in dl:
        x = torch.stack([ds.recs_rgb(i) for i in idx]).to(device).permute(0, 3, 1, 2).float() / 255
        x = (F.interpolate(x, size=(518, 518), mode="bicubic", align_corners=False) - mean) / std
        d = m(pixel_values=x).predicted_depth[:, None].float()
        d = F.adaptive_avg_pool2d(d, GRID)[:, 0]
        lo, hi = d.flatten(1).min(1).values[:, None, None], d.flatten(1).max(1).values[:, None, None]
        out[idx] = ((d - lo) / (hi - lo).clamp_min(1e-6)).half().cpu()
    del m
    torch.cuda.empty_cache()
    return out


class TextEnc:
    def __init__(self, device):
        from transformers import AutoModel, AutoTokenizer
        import yaml
        self.tok = AutoTokenizer.from_pretrained(GEMMA, padding_side="right")
        self.enc = AutoModel.from_pretrained(GEMMA, torch_dtype=torch.bfloat16).to(device).eval().requires_grad_(False)
        cfg = Path(os.environ["PIXELDIT_SOURCE"]) / "t2i/configs/PixelDiT_1024px_pixel_diffusion_stage3.yaml"
        self.chi = "\n".join(yaml.safe_load(cfg.read_text())["text_encoder"]["chi_prompt"])
        self.n = len(self.tok.encode(self.chi)) + 298
        self.device = device
        t = self.tok("", max_length=300, padding="max_length", truncation=True, return_tensors="pt").to(device)
        with torch.no_grad():
            self.null = self.enc(**t).last_hidden_state[0]

    @torch.no_grad()
    def __call__(self, prompts):
        out = torch.empty(len(prompts), 300, self.null.shape[-1], dtype=torch.bfloat16, device=self.device)
        idx = [i for i, p in enumerate(prompts) if p]
        for i, p in enumerate(prompts):
            if not p:
                out[i] = self.null
        if idx:
            t = self.tok([self.chi + prompts[i] for i in idx], max_length=self.n, padding="max_length", truncation=True,
                         return_tensors="pt").to(self.device)
            h = self.enc(**t).last_hidden_state
            out[idx] = torch.cat([h[:, :1], h[:, -299:]], 1)
        return out


def upload(api, repo, local, remote):
    try:
        api.upload_file(path_or_fileobj=str(local), path_in_repo=remote, repo_id=repo, repo_type="model")
        print(f"uploaded {remote} to {repo}", flush=True)
    except Exception as e:  # never kill training over an upload
        print(f"upload failed for {remote}: {e}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--micro", type=int, default=16)
    p.add_argument("--root", type=Path, default=Path("/tmp/coco"))
    p.add_argument("--out", type=Path, default=Path("/tmp/out"))
    p.add_argument("--repo-name", default="twigs-pixeldit-tb")
    p.add_argument("--tag", default="run")
    a = p.parse_args()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    a.out.mkdir(parents=True, exist_ok=True)
    from huggingface_hub import HfApi
    api = HfApi()
    repo = f"{api.whoami()['name']}/{a.repo_name}"
    api.create_repo(repo, private=True, exist_ok=True)
    print(f"weights -> private HF repo {repo}", flush=True)

    report(phase="data")
    t0 = time.time()
    recs, names = prepare(a.root)
    ds = ImgDS(recs, str(a.root), "train2017")
    rgb_ds = ImgDS(recs, str(a.root), "train2017", with_pan=False)
    ds.recs_rgb = lambda i: rgb_ds[int(i)]["rgb"]
    print(f"data ready: {len(recs)} images in {time.time() - t0:.0f}s", flush=True)
    report(phase="depth_labels")
    depth = depth_labels(ds, device)
    print(f"depth labels ready in {time.time() - t0:.0f}s", flush=True)

    report(phase="setup_model")
    text = TextEnc(device)
    net = load_pixeldit().to(device=device, dtype=torch.bfloat16)
    net.requires_grad_(False)
    n_lora = add_lora(net)
    net.to(device)
    for m in net.modules():
        if isinstance(m, LoRALinear):
            m.A.data, m.B.data = m.A.data.float(), m.B.data.float()
            m.A.requires_grad_(True)
            m.B.requires_grad_(True)
    hidden = {}
    net.patch_blocks[-1].register_forward_hook(lambda _m, _a, r: hidden.__setitem__("h", r[0]))
    heads = nn.ModuleDict(dict(seg=GridHead(WIDTH, N_SEG), depth=GridHead(WIDTH, 1), presence=PresenceTwig(WIDTH))).to(device)
    lora = [q for q in net.parameters() if q.requires_grad]
    print(f"LoRA modules {n_lora}, LoRA params {sum(q.numel() for q in lora) / 1e6:.2f}M, "
          f"head params {sum(q.numel() for q in heads.parameters()) / 1e6:.2f}M", flush=True)
    opt = torch.optim.AdamW([dict(params=lora, lr=1e-4), dict(params=list(heads.parameters()), lr=3e-4)], weight_decay=0.01)
    base_lr = [g["lr"] for g in opt.param_groups]

    def collate(items):
        out = {k: torch.stack([it[k] for it in items]) for k in ("rgb", "seg_cls512", "seg_frac", "seg_valid")}
        out["i"] = torch.tensor([it["_i"] for it in items])
        return out

    class Indexed(torch.utils.data.Dataset):
        def __len__(self):
            return len(ds)

        def __getitem__(self, i):
            d = ds[i]
            d["_i"] = i
            return d

    g = torch.Generator().manual_seed(0)
    sampler = torch.utils.data.RandomSampler(Indexed(), replacement=True, num_samples=a.steps * a.batch, generator=g)
    loader = iter(torch.utils.data.DataLoader(Indexed(), batch_size=a.micro, sampler=sampler, num_workers=8,
                                              collate_fn=collate, persistent_workers=True, prefetch_factor=4))
    rng = random.Random(0)
    report(phase="train", of=a.steps, unit="updates")
    t_start = t_steady = time.time()
    for step in range(1, a.steps + 1):
        for gi, grp in enumerate(opt.param_groups):
            grp["lr"] = base_lr[gi] * min(1.0, step / 200)
        opt.zero_grad(set_to_none=True)
        logs = dict(flow=0.0, seg=0.0, depth=0.0, presence=0.0)
        for _ in range(a.batch // a.micro):
            b = next(loader)
            B = len(b["rgb"])
            prompts = []
            for k in range(B):
                rec = recs[int(b["i"][k])]
                u = rng.random()
                if u < 0.30:
                    prompts.append("")
                elif u < 0.65:
                    area = (b["seg_frac"][k].float() * b["seg_valid"][k].float()).mean((1, 2))
                    cls = [int(c) for c in area.argsort(descending=True) if area[c] > 0.01][:12]
                    prompts.append(class_list_text(names, cls) or "")
                else:
                    prompts.append(rng.choice(rec["captions"]))
            emb = text(prompts)
            x0 = b["rgb"].to(device).permute(0, 3, 1, 2).float() / 127.5 - 1
            u = torch.sigmoid(torch.randn(B, device=device))
            t = FLOW_SHIFT * u / (1 + (FLOW_SHIFT - 1) * u)
            eps = torch.randn_like(x0)
            tt = t.view(-1, 1, 1, 1)
            xt = (1 - tt) * x0 + tt * eps
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = net(xt.to(torch.bfloat16), (t * 1000).to(torch.bfloat16), emb)
            flow = (pred.float() - (eps - x0)).pow(2).mean()
            h = hidden.pop("h").detach().float().transpose(1, 2).reshape(B, WIDTH, GRID, GRID)  # stop-gradient twigs
            seg_t = F.interpolate(b["seg_cls512"][:, None].float(), size=(GRID, GRID), mode="nearest")[:, 0].long().to(device)
            l_seg = F.cross_entropy(heads["seg"](h, t), seg_t, ignore_index=VOID)
            l_dep = F.mse_loss(heads["depth"](h, t)[:, 0], depth[b["i"]].float().to(device))
            y = presence_target(b).to(device)
            l_pre = F.binary_cross_entropy_with_logits(heads["presence"](h, t), y, pos_weight=torch.full_like(y[0], 3.0))
            loss = (flow + 0.25 * (l_seg + l_dep + l_pre)) * (a.micro / a.batch)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"nonfinite loss at step {step}")
            loss.backward()
            w = a.micro / a.batch
            logs["flow"] += flow.item() * w
            logs["seg"] += l_seg.item() * w
            logs["depth"] += l_dep.item() * w
            logs["presence"] += l_pre.item() * w
        torch.nn.utils.clip_grad_norm_(lora + list(heads.parameters()), 1.0)
        opt.step()
        if step == 10:
            torch.cuda.synchronize()
            t_steady = time.time()
        if step % 10 == 0 or step == 1:
            rate = (time.time() - t_steady) / max(step - 10, 1) if step > 10 else (time.time() - t_start) / step
            report(step=step, m=dict(flow_loss=logs["flow"], seg_loss=logs["seg"], depth_loss=logs["depth"],
                                     presence_loss=logs["presence"], seconds_per_update=rate,
                                     peak_gib=torch.cuda.max_memory_allocated() / 2**30))
        if step % 1000 == 0 or step == a.steps:
            lora_sd = {k: v.detach().cpu() for k, v in net.state_dict().items() if k.endswith((".A", ".B"))}
            ck = a.out / f"{a.tag}_ckpt_{step}.pt"
            torch.save(dict(lora=lora_sd, heads=heads.state_dict(), step=step, rank=8,
                            cfg=dict(res=RES, batch=a.batch, flow_shift=FLOW_SHIFT, prompts="empty.30/list.35/caption.35")), ck)
            threading.Thread(target=upload, args=(api, repo, ck, f"{a.tag}/ckpt_{step}.pt")).start()
    print("training done", flush=True)
    time.sleep(30)   # let the last upload finish


if __name__ == "__main__":
    main()
