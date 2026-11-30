"""PixelDiT 1024 px with two twigs (presence + segmentation) and Sana T-B style class-list loops.

One frozen PixelDiT forward per noisy image trains both twigs. At sampling the twigs read the trunk's own patch features
and their class lists are fed back through PixelDiT's text pathway (CFG 3 vs the empty prompt), as in Sana T-B:
  presence     presence twig, Bernoulli-sampled read, steps 6/10/14
  seg          segmentation twig layout, sampled read (Sana's best-KID read), steps 2/6/10
  agree        segmentation classes kept only where the presence twig agrees (p > 0.5), steps 6/10/14
  shuffled / seg_shuffled   the same reads with another image's list (controls)
  oracle       the image's ground-truth class list (ceiling)
"""
import argparse
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

import scripts.ada.frozen_presence as fp
import scripts.ada.presence1k as p1k
from twigs.constants import N_SEG, VOID
from twigs.rng import Streams, gen, hash64
from twigs.sample.solvers import make_solver
from twigs.train.presence import PresenceTwig, presence_target

ARMS = ("no_loop", "presence", "seg", "agree", "shuffled", "seg_shuffled", "oracle")
POINTS = {"seg": (2, 6, 10), "seg_shuffled": (2, 6, 10)}   # others: (6, 10, 14)


class SegTwig(nn.Module):
    """Per-patch-token class logits from the trunk's patch features (64x64 grid at 1024 px)."""

    def __init__(self, d, ch=256, n=N_SEG):
        super().__init__()
        self.proj = nn.Sequential(nn.Conv2d(d, ch, 1), nn.SiLU(), nn.Conv2d(ch, ch, 3, padding=1), nn.SiLU())
        self.temb = nn.Sequential(nn.Linear(1, ch), nn.SiLU())
        self.out = nn.Conv2d(ch, n, 1)

    def forward(self, h, t):
        f = self.proj(h) + self.temb(t.float().view(-1, 1))[:, :, None, None]
        return self.out(f)


def train(args, device, rank):
    backbone = p1k.PixelDiT1k(device)
    empty = backbone.text([""])
    del backbone.encoder
    torch.manual_seed(0)
    pres = PresenceTwig(backbone.width).to(device)
    if args.init is not None:
        pres.load_state_dict(torch.load(args.init, map_location=device, weights_only=True))
    seg = SegTwig(backbone.width).to(device)
    dp = nn.parallel.DistributedDataParallel(pres, device_ids=[rank])
    ds_ = nn.parallel.DistributedDataParallel(seg, device_ids=[rank])
    opt = torch.optim.AdamW([*dp.parameters(), *ds_.parameters()], lr=1e-3, weight_decay=0.01)
    data = fp.dataset(args.coco, "train")
    rng = Streams(hash64(1, rank))
    order = Streams(1)["order"]

    def batches():
        for _ in range(args.steps):
            yield torch.randint(len(data), (32,), generator=order).tolist()[rank * 8:(rank + 1) * 8]

    def collate(items):
        return {k: torch.stack([it[k] for it in items]) for k in ("rgb", "seg_frac", "seg_valid", "seg_cls512")}

    loader = torch.utils.data.DataLoader(data, batch_sampler=batches(), num_workers=2, collate_fn=collate)
    for step, b in enumerate(loader, 1):
        t = 0.3 + 0.65 * torch.rand(len(b["rgb"]), generator=rng["t"])
        feats = []
        for rgb, tv in zip(b["rgb"].split(1), t.split(1)):
            clean = backbone.clean(rgb)
            noisy, _ = fp.corrupt(clean, tv.to(device), torch.randn(clean.shape, generator=rng["rgb"]).to(device))
            feats.append(backbone.read(noisy, tv.to(device), empty)[1])
        h, tt = torch.cat(feats), t.to(device)
        y = presence_target(b).to(device)
        lp = F.binary_cross_entropy_with_logits(dp(h, tt), y, pos_weight=torch.full_like(y[0], 3.0))
        tgt = F.interpolate(b["seg_cls512"][:, None].float(), size=h.shape[-2:], mode="nearest")[:, 0].long().to(device)
        ls = F.cross_entropy(ds_(h, tt), tgt, ignore_index=VOID)
        loss = lp + ls
        if not torch.isfinite(loss):
            raise FloatingPointError(f"nonfinite twig loss at step {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if rank == 0 and (step == 1 or step % 25 == 0):
            fp.report(step=step, m={"loss": loss.item(), "presence_loss": lp.item(), "seg_loss": ls.item()})
    if rank == 0:
        torch.save(pres.state_dict(), args.out / "pixeldit_presence.pt")
        torch.save(seg.state_dict(), args.out / "pixeldit_seg.pt")
    dist.barrier()


class Heads(nn.Module):
    def __init__(self, pres, seg):
        super().__init__()
        self.pres, self.seg = pres, seg


@torch.no_grad()
def generate_pair(backbone, heads, rows, arm, names, oracle_prompts=None):
    empty = backbone.text(["", ""])
    text = empty
    solver = make_solver("dpm2m", rows[0]["steps"], backbone.device, ["rgb"])
    z = torch.stack([torch.randn(backbone.shape, generator=gen(r["seed"])) for r in rows]).to(backbone.device)
    points = POINTS.get(arm, fp.POINTS)
    loop = None
    if arm != "no_loop":
        mode = "oracle" if arm == "oracle" else "shuffled" if arm.endswith("shuffled") else "pred"
        read = "agree" if arm == "agree" else "sample"
        loop = fp.PresenceLoop(None, torch.arange(2), torch.zeros(2, dtype=torch.long), torch.zeros(2, dtype=torch.bool),
                               torch.ones(2, dtype=torch.bool), names, backbone.encode, backbone.device, mode=mode,
                               points=points, read=read, thr=0.5, seed=hash64("loop", arm, rows[0]["image_id"]))
        if arm == "oracle":
            loop.oracle_embeddings = backbone.encode(oracle_prompts)
    use_seg = arm in ("seg", "seg_shuffled", "agree")
    use_pres = arm in ("presence", "shuffled", "agree")
    for i, t in enumerate(solver.ts[:-1]):
        vel, probs, segs = [], [], []
        for j, state in enumerate(z.split(1)):
            v, h = backbone.read(state, t.view(1), tuple(x[j:j + 1] for x in text))
            if loop is not None and i in points and arm != "oracle":
                if use_pres:
                    probs.append(heads.pres(h, t.view(1)).sigmoid().cpu())
                if use_seg:
                    frac = F.avg_pool2d(heads.seg(h, t.view(1)).softmax(1), 4)      # (1,133,16,16) cell fractions
                    segs.append((2 * frac - 1).cpu())                               # stem convention (stem_frac inverts)
            if text is not empty:
                u, _ = backbone.read(state, t.view(1), tuple(x[j:j + 1] for x in empty))
                v = u + fp.CFG * (v - u)
            vel.append(v)
        if loop is not None and i in points:
            new = loop(i, torch.cat(segs) if segs else None, probs=torch.cat(probs) if probs else None)
            text = loop.compose(new, text)
        z = solver.step(i, "rgb", torch.cat(vel), z)
    if not torch.isfinite(z).all():
        raise FloatingPointError(f"{arm}: nonfinite samples for {[r['image_id'] for r in rows]}")
    return torch.cat([backbone.decode(x) for x in z.split(1)]).cpu()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("train", "generate", "refs", "score"))
    p.add_argument("--coco", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--kid", type=Path)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--init", type=Path)
    a = p.parse_args()
    a.backbone = "pixeldit"
    p1k.ARMS = ARMS
    splits = fp.checked_splits(a.coco)
    if a.stage in ("refs", "score"):
        import sys
        sys.argv = [sys.argv[0], a.stage, "--coco", str(a.coco), "--out", str(a.out)] + (["--kid", str(a.kid)] if a.kid else [])
        p1k.main()
        return
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl")
    a.out.mkdir(parents=True, exist_ok=True)
    try:
        if a.stage == "train":
            if (a.out / "pixeldit_seg.pt").exists():
                print("twigs already trained; skipping", flush=True)
            else:
                train(a, device, rank)
        else:
            fp.ARMS = ARMS
            fp.FrozenBackbone = lambda name, dev: p1k.PixelDiT1k(dev)
            fp.generate_pair = generate_pair

            def heads_factory(d):
                pres, seg = PresenceTwig(d), SegTwig(d)
                pres.load_state_dict(torch.load(a.out / "pixeldit_presence.pt", map_location="cpu", weights_only=True))
                seg.load_state_dict(torch.load(a.out / "pixeldit_seg.pt", map_location="cpu", weights_only=True))
                h = Heads(pres, seg)
                h.load_state_dict = lambda *_a, **_k: None      # fp.generate reloads the presence file; keep both heads
                return h
            fp.PresenceTwig = heads_factory
            fp.generate(a, device, rank, splits)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
