"""Matched frozen-backbone training, generation and scoring on the original COCO split."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from PIL import Image

from twigs.constants import RES
from twigs.data.preprocess import ImgDS, class_list_text, save_kid_crops
from twigs.eval.manifest import finalize, fname, row
from twigs.model.presence_backbone import FrozenBackbone, load_pixeldit
from twigs.rng import Streams, gen, hash64
from twigs.sample.loop import ClassListLoop
from twigs.sample.solvers import make_solver
from twigs.train.loss import corrupt
from twigs.train.presence import PresenceTwig, presence_target

STEPS = 15000
CFG = 3.0
POINTS = (6, 10, 14)
ARMS = ("no_loop", "sample", "thr", "shuffled", "oracle")
BACKBONES = ("sana", "pixeldit")


def report(**data):
    print("::orx:: " + json.dumps(data, allow_nan=False), flush=True)


def read_json(path):
    return json.loads(path.read_text())


def dataset(coco, name, ids=None):
    recs = read_json(coco / f"meta_{name}.json")
    if ids is not None:
        by_id = {r["id"]: r for r in recs}
        recs = [by_id[i] for i in ids]
    return ImgDS(recs, str(coco), "train2017" if name == "train" else "val2017", with_pan=name != "kid")


def prepare(coco):
    from twigs.data import coco as source

    source.ANN_URL = source.ANN_URL.replace("http://images.cocodataset.org", "https://s3.amazonaws.com/images.cocodataset.org")
    source.PAN_URL = source.PAN_URL.replace("http://images.cocodataset.org", "https://s3.amazonaws.com/images.cocodataset.org")
    source.IMG_URL = source.IMG_URL.replace("http://images.cocodataset.org", "https://s3.amazonaws.com/images.cocodataset.org")
    print(source.prepare(str(coco), n_train=15000, n_val=700, n_kid=1000), flush=True)


def training_batches(n, rank, size, steps):
    rng = Streams(0)
    for _ in range(steps):
        idx = torch.randint(n, (32,), generator=rng["order"])
        yield idx.tolist()[rank * size:(rank + 1) * size]


def train(args, device, rank):
    backbone = FrozenBackbone(args.backbone, device)
    empty = backbone.text([""])
    del backbone.encoder
    torch.cuda.empty_cache()
    torch.manual_seed(0)
    head = PresenceTwig(backbone.width).to(device)
    ddp = torch.nn.parallel.DistributedDataParallel(head, device_ids=[rank])
    opt = torch.optim.AdamW(ddp.parameters(), lr=1e-3, weight_decay=0.01)
    ds = dataset(args.coco, "train")
    rng = Streams(hash64(0, rank))

    def collate(items):
        return {key: torch.stack([item[key] for item in items]) for key in ("rgb", "seg_frac", "seg_valid")}

    loader = torch.utils.data.DataLoader(ds, batch_sampler=training_batches(len(ds), rank, 8, STEPS),
                                         num_workers=2, collate_fn=collate)
    for step, batch in enumerate(loader, 1):
        t = 0.3 + 0.65 * torch.rand(len(batch["rgb"]), generator=rng["t"])
        features = []
        # One image per frozen forward bounds attention memory on Turing.
        for rgb, tv in zip(batch["rgb"].split(1), t.split(1)):
            clean = backbone.clean(rgb)
            noisy, _ = corrupt(clean, tv.to(device), torch.randn(clean.shape, generator=rng["rgb"]).to(device))
            _, h = backbone.read(noisy, tv.to(device), empty)
            features.append(h)
        y = presence_target(batch).to(device)
        loss = F.binary_cross_entropy_with_logits(ddp(torch.cat(features), t.to(device)), y,
                                                  pos_weight=torch.full_like(y[0], 3.0))
        if not torch.isfinite(loss):
            raise FloatingPointError(f"{args.backbone} nonfinite twig loss at step {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if rank == 0 and (step == 1 or step % 25 == 0):
            report(step=step, m={"loss": loss.item()})
    if rank == 0:
        torch.save(head.state_dict(), args.out / f"{args.backbone}_presence.pt")
    dist.barrier()


class PresenceLoop(ClassListLoop):
    def _oracle(self, k):
        return self.oracle_embeddings[k]


@torch.no_grad()
def generate_pair(backbone, head, rows, arm, names, oracle_prompts=None):
    empty = backbone.text(["", ""])
    text = empty
    solver = make_solver("dpm2m", rows[0]["steps"], backbone.device, ["rgb"])
    z = torch.stack([torch.randn(backbone.shape, generator=gen(r["seed"])) for r in rows]).to(backbone.device)
    loop = None
    if arm != "no_loop":
        mode = arm if arm in ("oracle", "shuffled") else "pred"
        loop = PresenceLoop(None, torch.arange(2), torch.zeros(2, dtype=torch.long),
                            torch.zeros(2, dtype=torch.bool), torch.ones(2, dtype=torch.bool),
                            names, backbone.encode, backbone.device, mode=mode, points=POINTS,
                            read="thr" if arm == "thr" else "sample", seed=hash64("loop", rows[0]["image_id"]))
        if arm == "oracle":
            loop.oracle_embeddings = backbone.encode(oracle_prompts)
    for i, t in enumerate(solver.ts[:-1]):
        velocities, probs = [], []
        for j, state in enumerate(z.split(1)):
            v, h = backbone.read(state, t.view(1), tuple(x[j:j + 1] for x in text))
            if loop is not None and i in POINTS and arm != "oracle":
                probs.append(head(h, t.view(1)).sigmoid().cpu())
            if text is not empty:
                u, _ = backbone.read(state, t.view(1), tuple(x[j:j + 1] for x in empty))
                v = u + CFG * (v - u)
            velocities.append(v)
        if loop is not None and i in POINTS:
            new = loop(i, None, probs=torch.cat(probs) if probs else None)
            text = loop.compose(new, text)
        z = solver.step(i, "rgb", torch.cat(velocities), z)
    if not torch.isfinite(z).all():
        raise FloatingPointError(f"{backbone.name} {arm}: invalid samples for {[r['image_id'] for r in rows]}")
    return torch.cat([backbone.decode(x) for x in z.split(1)]).cpu()


def generate(args, device, rank, splits):
    ids, names = splits["splits"]["test"], splits["seg_names"]
    assert len(ids) == 200 and len(set(ids)) == 200
    ds = dataset(args.coco, "val", ids)
    backbone = FrozenBackbone(args.backbone, device)
    head = PresenceTwig(backbone.width).to(device).eval()
    head.load_state_dict(torch.load(args.out / f"{args.backbone}_presence.pt", weights_only=True, map_location=device))
    rows, _ = finalize([row(i, 0, f"{args.backbone}_{arm}", "main", cfg=CFG, kid=True)
                     for arm in ARMS for i in ids])
    if rank == 0:
        (args.out / f"{args.backbone}_manifest.json").write_text(json.dumps({"rows": rows}))
    for done, k in enumerate(range(rank * 2, len(ids), 8), 1):
        prompts = []
        for j in (k, k + 1):
            item = ds[j]
            area = (item["seg_frac"].float() * item["seg_valid"].float()).mean((1, 2))
            classes = [int(c) for c in area.argsort(descending=True) if area[c] > 0.01][:12]
            prompts.append(class_list_text(names, classes) or "a photo")
            if args.backbone == "sana":
                ref = args.out / "refs" / str(item["id"])
                Image.fromarray(item["rgb"].numpy()).save(ref.with_suffix(".png"))
                np.savez_compressed(ref.with_suffix(".npz"), seg_cls512=item["seg_cls512"].numpy())
        for arm in ARMS:
            pair = [row(i, 0, f"{args.backbone}_{arm}", "main", cfg=CFG) for i in ids[k:k + 2]]
            imgs = generate_pair(backbone, head, pair, arm, names, prompts)
            for r, img in zip(pair, imgs):
                path = args.out / "gen" / (fname(r) + ".png")
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(img.permute(1, 2, 0).numpy()).save(path)
        if rank == 0:
            report(step=done * 4)
    dist.barrier()


def score(args, splits):
    import pandas as pd
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from twigs.eval.bootstrap import mean_stat, miou_stat, paired_bootstrap
    from twigs.eval.evaluators import Evaluators
    from twigs.eval.rescore_v2 import ref_m2f_maps, rescore
    from twigs.eval.run import sweep_kid
    from twigs.eval.v2 import JUDGE_MODEL, Judge

    rows, _ = finalize([r for name in BACKBONES for r in read_json(args.out / f"{name}_manifest.json")["rows"]])
    (args.out / "manifest.json").write_text(json.dumps({"rows": rows}))
    kid_dir = args.out / "kid"
    save_kid_crops(str(args.coco), read_json(args.coco / "meta_kid.json"), str(kid_dir), workers=4)
    kid = sweep_kid(str(args.out), str(kid_dir), splits, bs=8, key="variant")
    names = splits["seg_names"]
    ids = splits["splits"]["test"]
    caps = {str(r["id"]): r["captions"] for r in read_json(args.coco / "meta_val.json")}
    ev = Evaluators(names, splits["box_names"], "cuda:3", need=("clip", "seg"))
    ref_dir, m2f = args.out / "refs", args.out / "m2f"
    ref_m2f_maps(ev, ref_dir, m2f, ids, device="cuda:3", bs=2)

    judge = Judge.__new__(Judge)
    judge.size = 448
    judge.proc = AutoProcessor.from_pretrained(JUDGE_MODEL, min_pixels=448**2, max_pixels=448**2)
    judge.proc.tokenizer.padding_side = "left"
    judge.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        JUDGE_MODEL, torch_dtype=torch.float16, device_map="balanced",
        max_memory={0: "9GiB", 1: "9GiB", 2: "9GiB", 3: "0GiB"},
    ).eval()
    judge.dev = judge.model.get_input_embeddings().weight.device
    variants = [f"{name}_{arm}" for name in BACKBONES for arm in ARMS]
    csv = args.out / "scores.csv"
    df = rescore([(str(args.out), variants)], ref_dir, m2f, {"captions": caps}, names, ids,
                 str(csv), vlm_subsets=(0,), device="cuda:3", bs=2, judge=judge, ev=ev)
    arrays = torch.load(args.out / "scores_arrays.pt", weights_only=True)
    summary = []
    by = {v: df[df.variant == v].set_index("image_id").loc[ids] for v in variants}
    scalar = ("unrecognisable_frac", "vlm_legible", "iqa_quality", "halluc_frac", "class_agnostic_iou")
    for v, data in by.items():
        base = by[v.split("_", 1)[0] + "_no_loop"]
        result = {"variant": v, "kid_x100": 100 * kid[v]["kid"], "kid_std_x100": 100 * kid[v]["kid_std"]}
        objects = [set(o.strip().lower() for o in text.replace(",", "|").split("|") if o.strip())
                   for text in data["vlm_objects"].fillna("")]
        counts = Counter(o for listed in objects for o in listed)
        result.update(vlm_vocabulary=len(counts), vlm_person_share=counts["person"] / len(ids),
                      vlm_parse_rate=float(data["vlm_raw_ok"].mean()))
        for metric in scalar:
            result[metric] = paired_bootstrap(mean_stat, data[metric].to_numpy(), n_ids=len(ids))
            result[metric + "_delta"] = paired_bootstrap(mean_stat, data[metric].to_numpy(),
                                                          base[metric].to_numpy(), n_ids=len(ids))
        for ref in ("gt", "m2f", "g16", "g64"):
            pair = [arrays[f"{r.eval}:{r.row}"][ref] for r in data.itertuples()]
            stats = tuple(np.stack(values) for values in zip(*pair))
            result[f"miou_{ref}"] = paired_bootstrap(miou_stat, stats, n_ids=len(ids))
        summary.append(result)
        metrics = {"arm": v, "kid_x100": result["kid_x100"],
                   **{m: result[m][0] for m in scalar if np.isfinite(result[m][0])}}
        report(row="arms", m=metrics)
    interaction = {}
    for arm in ARMS[1:]:
        px, sa = by[f"pixeldit_{arm}"], by[f"sana_{arm}"]
        interaction[arm] = {
            metric: paired_bootstrap(
                mean_stat, (px[metric] - by["pixeldit_no_loop"][metric]).to_numpy(),
                (sa[metric] - by["sana_no_loop"][metric]).to_numpy(), n_ids=len(ids))
            for metric in scalar
        }
        interaction[arm]["kid_x100"] = 100 * (
            (kid[f"pixeldit_{arm}"]["kid"] - kid["pixeldit_no_loop"]["kid"])
            - (kid[f"sana_{arm}"]["kid"] - kid["sana_no_loop"]["kid"]))
    pd.DataFrame(interaction).T.to_json(args.out / "loop_interaction.json", orient="index", indent=2)
    pd.DataFrame(summary).to_json(args.out / "summary.json", orient="records", indent=2)


def checked_splits(coco):
    split_path = coco / "splits.json"
    expected = read_json(Path("docs/freeze_main.json"))["splits_sha256"]
    if hashlib.sha256(split_path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"{split_path} does not match the frozen COCO split")
    return read_json(split_path)


@torch.no_grad()
def preflight_pixeldit():
    # Use NVIDIA's denoiser directly, without Sana, the twig or the sampler.
    torch.set_num_threads(4)
    model = load_pixeldit().eval().requires_grad_(False)
    captures = []

    def capture(_module, _args, result):
        captures.append(result[0])

    model.patch_blocks[-1].register_forward_hook(capture)
    x = torch.zeros(1, 3, RES, RES)
    velocity = model(x, torch.tensor([500.0]), torch.zeros(1, 300, 2304))
    if velocity.shape != x.shape or not torch.isfinite(velocity).all():
        raise RuntimeError("PixelDiT failed the standalone velocity check")
    expected = (1, (RES // model.patch_size) ** 2, model.hidden_size)
    if len(captures) != 1 or captures[0].shape != expected or not torch.isfinite(captures[0]).all():
        raise RuntimeError("PixelDiT failed the standalone patch-grid check")
    print("PixelDiT standalone CPU check passed", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight-pixeldit", "prepare", "train", "generate", "score"))
    parser.add_argument("--coco", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--backbone", choices=BACKBONES)
    args = parser.parse_args()
    if args.stage == "preflight-pixeldit":
        preflight_pixeldit()
        return
    if args.coco is None or args.out is None:
        parser.error("this stage requires --coco and --out")
    if args.stage == "prepare":
        prepare(args.coco)
        checked_splits(args.coco)
        return
    splits = checked_splits(args.coco)
    if args.stage == "score":
        score(args, splits)
        return
    rank = int(os.environ["LOCAL_RANK"])
    if torch.cuda.device_count() != 4 or int(os.environ["WORLD_SIZE"]) != 4:
        raise RuntimeError("Expected exactly four visible GPUs on one node")
    if any(torch.cuda.get_device_capability(i) != (7, 5) for i in range(4)):
        raise RuntimeError("Expected four Turing GPUs")
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl")
    try:
        if args.stage == "train":
            train(args, device, rank)
        else:
            generate(args, device, rank, splits)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
