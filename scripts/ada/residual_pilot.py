"""Train a segmentation twig and test its spatial feedback on held-out COCO."""
import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from scripts.ada.frozen_presence import checked_splits, dataset, report
from twigs.constants import N_SEG, RES
from twigs.data import coco
from twigs.model.presence_backbone import GEMMA, load_pixeldit
from twigs.rng import gen
from twigs.train.loss import corrupt


def prepare(root, train_count, val_split, val_count):
    coco.IMG_URL = coco.IMG_URL.replace(
        "http://images.cocodataset.org", "https://s3.amazonaws.com/images.cocodataset.org")
    val, seg, boxes = coco.build_records(root, "val2017")
    ids = [r["id"] for r in coco.select(val, 700, 0)]
    splits = dict(debug=ids[:10], pilot=ids[10:60], test=ids[60:260], reserve=ids[260:])
    (root / "splits.json").write_text(json.dumps(dict(splits=splits, seg_names=seg, box_names=boxes)))
    checked_splits(root)
    tr, _, _ = coco.build_records(root, "train2017")
    train = coco.select(tr, 15000, 0)
    del tr
    chosen = set(splits[val_split][:val_count])
    val = [r for r in val if r["id"] in chosen]
    done = 0
    for name, split, records in (("train", "train2017", train[:train_count]), ("val", "val2017", val)):
        (root / f"meta_{name}.json").write_text(json.dumps(records))
        coco.download_images(records, split, str(root), workers=24)
        coco.extract_panoptic(records, split, str(root))
        done += len(records)
        report(step=done)


class SpatialLoop(nn.Module):
    def __init__(self, device):
        super().__init__()
        self.trunk = load_pixeldit().to(device=device, dtype=torch.float32).eval().requires_grad_(False)
        for block in self.trunk.pixel_blocks:
            forward = block.forward

            def checkpointed(*args, forward=forward):
                if torch.is_grad_enabled():
                    return checkpoint(forward, *args, use_reentrant=False)
                return forward(*args)

            block.forward = checkpointed
        width = self.trunk.hidden_size
        self.twig = nn.Sequential(nn.Linear(width, 256), nn.SiLU(), nn.Linear(256, N_SEG))
        self.adapter = nn.Linear(N_SEG, width, bias=False)
        nn.init.zeros_(self.adapter.weight)
        self.trunk.patch_blocks[-1].register_forward_hook(self.inject)
        self.residual = None
        self.hidden = None

    def inject(self, _module, _args, output):
        h, text = output
        self.hidden = h
        return (h + self.residual.to(h), text) if self.residual is not None else output

    def forward(self, rgb, clean_labels, noise, t, text, mode="correct"):
        prior = t + 0.08
        with torch.no_grad():
            z, _ = corrupt(rgb, prior, noise)
            self.trunk(z, prior * 1000, text)
            features = self.hidden.float()
        logits = self.twig(features).transpose(1, 2)
        grid = RES // self.trunk.patch_size
        target = F.interpolate(clean_labels[:, None].float(), size=(grid, grid), mode="nearest").long()[:, 0]
        seg_loss = F.cross_entropy(logits.reshape(-1, N_SEG, grid, grid), target, ignore_index=255,
                                   reduction="sum") / (target != 255).sum().clamp_min(1)
        layout = logits.detach().softmax(1).transpose(1, 2)
        if mode == "shuffled":
            layout = layout[:, torch.randperm(grid * grid, generator=gen(13)).to(rgb.device)]
        noisy, velocity = corrupt(rgb, t, noise)
        self.residual = self.adapter(layout) if mode != "off" else None
        try:
            prediction = self.trunk(noisy, t * 1000, text)
        finally:
            self.hidden = self.residual = None
            self.trunk.last_repa_tokens = None
        image_loss = (prediction.float() - velocity).square().mean()
        return seg_loss, image_loss


def null_prompt(device):
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(GEMMA, padding_side="right")
    encoder = AutoModel.from_pretrained(GEMMA, torch_dtype=torch.float32).to(device).eval()
    with torch.no_grad():
        tokens = tok("", max_length=300, padding="max_length", return_tensors="pt").to(device)
        return encoder(**tokens, use_cache=False).last_hidden_state


def run(root, out, steps, val_split, val_count, deadline, seed=0, twig_lr=3e-4, adapter_lr=3e-4):
    rank = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    if torch.cuda.device_count() < 1:
        raise RuntimeError("No visible GPU")
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    if not any(n in torch.cuda.get_device_name(device) for n in ("2080 Ti", "RTX 3080")):  # 2080 Ti or 3080 OK, never 1080
        raise RuntimeError(f"Unexpected GPU on rank {rank}: {torch.cuda.get_device_name(device)}")
    print(f"rank={rank} gpu={torch.cuda.get_device_name(device)}", flush=True)
    if world > 1:
        dist.init_process_group("nccl")
    torch.manual_seed(seed)
    # Only rank 0 loads the 10 GB text encoder (on CPU) so four ranks do not exhaust host RAM; the others receive the result.
    shared = [null_prompt(torch.device("cpu")).detach() if rank == 0 else None]
    if world > 1:
        dist.broadcast_object_list(shared, src=0, device=device)
    text = shared[0].to(device)
    del shared
    if not torch.isfinite(text).all():
        raise FloatingPointError(f"Nonfinite Gemma empty-prompt embeddings on rank {rank}")
    torch.cuda.empty_cache()
    model = SpatialLoop(device).to(device)
    wrapped = nn.parallel.DistributedDataParallel(model, device_ids=[rank]) if world > 1 else model
    opt = torch.optim.AdamW([dict(params=list(model.twig.parameters()), lr=twig_lr),
                             dict(params=list(model.adapter.parameters()), lr=adapter_lr)])
    ckpt_dir = Path(os.environ["TWIGS_CKPT_DIR"]) if os.environ.get("TWIGS_CKPT_DIR") else None
    resumed = 0
    if ckpt_dir and (ckpt_dir / "residual.pt").exists():
        state = torch.load(ckpt_dir / "residual.pt", map_location=device)
        model.twig.load_state_dict(state["twig"])
        model.adapter.load_state_dict(state["adapter"])
        opt.load_state_dict(state["optimizer"])
        resumed = int(state["step"])
        print(f"rank={rank} resumed from {ckpt_dir} at update {resumed}", flush=True)
    ds = dataset(root, "train")
    rng = gen(200 + rank + 1000 * seed)
    sample_order = torch.randint(len(ds), (steps * world,), generator=gen(seed + resumed)).tolist()[rank::world]
    loader = torch.utils.data.DataLoader(ds, batch_size=1, sampler=sample_order, num_workers=2)

    def inputs(batch, seed):
        rgb = batch["rgb"].permute(0, 3, 1, 2).to(device).float() / 127.5 - 1
        tt = (0.15 + 0.7 * torch.rand(1, generator=seed)).to(device)
        return rgb, batch["seg_cls512"].to(device), torch.randn(rgb.shape, generator=seed).to(device), tt, text

    if world > 1:
        dist.barrier()
    started = time.monotonic()
    steady = started
    if rank == 0:
        report(phase="train", of=steps, unit="updates")
    def save(step):
        tmp = out / "residual.pt.part"
        torch.save({"twig": model.twig.state_dict(), "adapter": model.adapter.state_dict(),
                    "optimizer": opt.state_dict(), "step": step}, tmp)
        tmp.replace(out / "residual.pt")
        if ckpt_dir:
            # Persistent (shared-filesystem) copy so a retry or a relaunch resumes instead of starting over.
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            part = ckpt_dir / "residual.pt.part"
            torch.save({"twig": model.twig.state_dict(), "adapter": model.adapter.state_dict(),
                        "optimizer": opt.state_dict(), "step": resumed + step}, part)
            part.replace(ckpt_dir / "residual.pt")

    completed = 0
    for i, batch in enumerate(loader, 1):
        if deadline:
            # Keep all workers on the same side of the next DDP collective.
            stop = torch.tensor(int(time.time() >= deadline), device=device)
            if world > 1:
                dist.all_reduce(stop, op=dist.ReduceOp.MAX)
            if stop.item():
                break
        opt.zero_grad(set_to_none=True)
        seg, image = wrapped(*inputs(batch, rng))
        loss = seg + image
        finite = torch.stack((seg.detach().isfinite(), image.detach().isfinite())).int()
        if world > 1:
            dist.all_reduce(finite, op=dist.ReduceOp.MIN)
        if not bool(finite.all()):
            raise FloatingPointError(f"Nonfinite forward on update {i}: seg_finite={finite[0].item()}, "
                                     f"velocity_finite={finite[1].item()}")
        loss.backward()
        grad = nn.utils.clip_grad_norm_([*model.twig.parameters(), *model.adapter.parameters()], 1.0)
        if not torch.isfinite(grad):
            raise FloatingPointError(f"Nonfinite gradient on rank {rank}, update {i}")
        opt.step()
        completed = i
        if rank == 0 and i % 500 == 0:
            save(i)
        torch.cuda.synchronize()
        if i == 10:
            steady = time.monotonic()
        if rank == 0 and (i in (1, steps) or i % 10 == 0):
            rate = (time.monotonic() - steady) / max(i - 10, 1) if i > 10 else (time.monotonic() - started) / i
            report(step=i, m={"seg_loss": seg.item(), "velocity_loss": image.item(),
                              "seconds_per_update": rate, "peak_gib": torch.cuda.max_memory_allocated() / 2**30})
    if rank == 0:
        if completed == 0:
            raise RuntimeError("Data and setup consumed the training allocation")
        save(completed)
        report(step=completed, of=completed, unit="updates")
        report(phase="validate", of=val_count, unit="images")
    validation = dataset(root, "val", checked_splits(root)["splits"][val_split][:val_count])
    metrics = []
    with torch.no_grad():
        for k in range(rank, len(validation), world):
            item = validation[k]
            inp = inputs({key: item[key][None] for key in ("rgb", "seg_cls512")}, gen(10000 + k))
            vals = [model(*inp, mode=mode)[1].item() for mode in ("correct", "shuffled", "off")]
            metrics.append(vals)
            if rank == 0:
                report(step=k + world)
    local = torch.tensor(metrics, device=device)
    gathered = [torch.empty_like(local) for _ in range(world)]
    if world > 1:
        dist.all_gather(gathered, local)
    else:
        gathered = [local]
    if rank == 0:
        all_scores = torch.cat(gathered)
        means = all_scores.mean(0).tolist()
        result = dict(seed=seed, twig_lr=twig_lr, adapter_lr=adapter_lr)
        result.update(zip(("correct_mse", "shuffled_mse", "off_mse"), means))
        for column, name in ((1, "shuffle_gap"), (2, "off_gap")):
            diff = all_scores[:, column] - all_scores[:, 0]
            result[name] = diff.mean().item()
            result[name + "_se"] = (diff.std() / len(diff)**0.5).item()
        (out / "validation.json").write_text(json.dumps(result, indent=2))
        report(step=val_count, m=result)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "run"))
    parser.add_argument("--coco", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--twig-lr", type=float, default=3e-4)
    parser.add_argument("--adapter-lr", type=float, default=3e-4)
    parser.add_argument("--train-count", type=int, default=1024)
    parser.add_argument("--val-count", type=int, default=32)
    parser.add_argument("--val-split", choices=("pilot", "test"), default="pilot")
    parser.add_argument("--deadline", type=int, default=0)
    args = parser.parse_args()
    if args.val_count <= 0 or args.val_count % 4:
        parser.error("--val-count must be a positive multiple of four")
    if args.stage == "prepare":
        prepare(args.coco, args.train_count, args.val_split, args.val_count)
    else:
        run(args.coco, args.out, args.steps, args.val_split, args.val_count, args.deadline,
            args.seed, args.twig_lr, args.adapter_lr)
