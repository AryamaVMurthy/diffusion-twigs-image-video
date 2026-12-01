"""Score the trained PixelDiT twig+residual model on the exact unconditional suite used for Sana T-B.

Same 200 COCO test ids, same per-image noise seeds (row(...)["seed"]), same DPM-Solver++(2M) 20-step sampler,
and the same scoring functions as the published Sana numbers (twigs.eval.rescore_v2.rescore and run.sweep_kid):
Mask2Former unrecognisable area, Qwen2.5-VL-7B legibility and object vocabulary, CLIP-IQA, KID x100 against the
same 1000 COCO KID crops.

Arms (one frozen PixelDiT, one trained twig + residual adapter):
  off       feedback disabled (plain frozen PixelDiT, empty prompt)
  residual  the twig reads step i's patch features; its softmax layout goes through the adapter into step i+1
  shuffled  the same layout with the fixed token permutation used in training (spatial control)
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image

from scripts.ada.frozen_presence import checked_splits, dataset, read_json, report
from scripts.ada.residual_pilot import SpatialLoop, null_prompt
from twigs.eval.manifest import finalize, fname, row
from twigs.eval.run import _u8
from twigs.rng import gen
from twigs.sample.solvers import make_solver

ARMS = ("off", "residual", "shuffled")
STEPS = 20
SAMPLE_RES = 1024   # released PixelDiT weights only generate at 1024 px (diagnostic run 002746f0)
T_LO, T_HI = 0.15, 0.85       # noise range the twig and adapter were trained on
# Published Sana T-B numbers, unconditional, COCO test n=200 (docs/RESULTS_v2.md section 4.1, README).
SANA_PUBLISHED = {
    "sana_tb_no_loop": dict(unrecognisable_frac=0.337, vlm_legible=3.06, iqa_quality=0.798, kid_x100=3.86, vlm_vocabulary=278),
    "sana_tb_seg_loop_2_6_10": dict(unrecognisable_frac=0.337 - 0.181, vlm_legible=3.06 + 0.10, iqa_quality=0.798 + 0.045,
                                    kid_x100=2.64, vlm_vocabulary=179),
    "sana_tb_presence_top3": dict(unrecognisable_frac=0.337 - 0.205, vlm_legible=3.06 + 0.235, iqa_quality=0.798 + 0.027,
                                  kid_x100=2.95, vlm_vocabulary=192),
}


def prepare(coco):
    """Rebuild the KID reference set exactly as twigs.data.coco.prepare does (seed 1, 1000 val2017, min side 400)."""
    from twigs.data import coco as source

    source.IMG_URL = source.IMG_URL.replace("http://images.cocodataset.org", "https://s3.amazonaws.com/images.cocodataset.org")
    splits = checked_splits(coco)
    va, _, _ = source.build_records(str(coco), "val2017")
    val = source.select(va, 700, 0)
    ids_val = [r["id"] for r in val]
    if ids_val[60:260] != splits["splits"]["test"]:
        raise RuntimeError("Rebuilt val selection does not reproduce the frozen test split")
    kid = source.select(va, 1000, 1, exclude=set(ids_val), predicate=lambda r: min(r["W"], r["H"]) >= 400)
    (coco / "meta_kid.json").write_text(json.dumps(kid))
    source.download_images(kid, "val2017", str(coco), workers=24)
    print(f"KID reference set: {len(kid)} images", flush=True)


@torch.no_grad()
def sample(model, text, rows, arm, perm, device):
    solver = make_solver("dpm2m", STEPS, device, ["rgb"])
    z = torch.stack([torch.randn(3, SAMPLE_RES, SAMPLE_RES, generator=gen(r["seed"])) for r in rows]).to(device)
    txt = text.expand(len(rows), -1, -1)
    layout = None
    for i, t in enumerate(solver.ts[:-1]):
        tf = float(t)
        use = arm != "off" and layout is not None and T_LO <= tf <= T_HI
        model.residual = model.adapter(layout) if use else None
        try:
            v = model.trunk(z, (t * 1000).view(1).expand(len(rows)), txt)
            h = model.hidden.float()
        finally:
            model.hidden = model.residual = None
            model.trunk.last_repa_tokens = None
        if arm != "off":
            layout = model.twig(h).transpose(1, 2).softmax(1).transpose(1, 2)
            if arm == "shuffled":
                layout = layout[:, perm]
        z = solver.step(i, "rgb", v.float(), z)
    if not torch.isfinite(z).all():
        raise FloatingPointError(f"{arm}: nonfinite samples for {[r['image_id'] for r in rows]}")
    z = torch.nn.functional.interpolate(z, size=(512, 512), mode="bicubic", antialias=True, align_corners=False)
    return _u8(z).cpu()


def generate(args, splits):
    rank, world = int(os.environ.get("LOCAL_RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl")
    ids = splits["splits"]["test"]
    assert len(ids) == 200 and len(set(ids)) == 200
    shared = [null_prompt(torch.device("cpu")).detach() if rank == 0 else None]
    if world > 1:
        dist.broadcast_object_list(shared, src=0, device=device)
    text = shared[0].to(device)
    model = SpatialLoop(device).to(device).eval()
    state = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.twig.load_state_dict(state["twig"])
    model.adapter.load_state_dict(state["adapter"])
    print(f"rank={rank} gpu={torch.cuda.get_device_name(device)} checkpoint step={state.get('step')}", flush=True)
    grid = model.trunk.patch_size
    perm = torch.randperm((SAMPLE_RES // grid) ** 2, generator=gen(13)).to(device)   # same permutation as training
    rows, _ = finalize([row(i, 0, f"pixeldit_{arm}", "main", kid=True) for arm in ARMS for i in ids])
    if rank == 0:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "manifest.json").write_text(json.dumps({"rows": rows}))
        report(phase="generate", of=len(ids), unit="images")
    ds = dataset(args.coco, "val", ids)
    mine = list(range(rank, len(ids), world))
    for n, k in enumerate(range(0, len(mine), 2), 1):
        chunk = [ids[j] for j in mine[k:k + 2]]
        for j in mine[k:k + 2]:
            item = ds[j]
            ref = args.out / "refs" / str(item["id"])
            ref.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(item["rgb"].numpy()).save(ref.with_suffix(".png"))
            np.savez_compressed(ref.with_suffix(".npz"), seg_cls512=item["seg_cls512"].numpy())
        for arm in ARMS:
            pair = [row(i, 0, f"pixeldit_{arm}", "main", kid=True) for i in chunk]
            for r, img in zip(pair, sample(model, text, pair, arm, perm, device)):
                path = args.out / "gen" / (fname(r) + ".png")
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(img.permute(1, 2, 0).numpy()).save(path)
        if rank == 0:
            report(step=min(len(ids), n * 2 * world))
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


def score(args, splits):
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from twigs.data.preprocess import save_kid_crops
    from twigs.eval.bootstrap import mean_stat, paired_bootstrap
    from twigs.eval.evaluators import Evaluators
    from twigs.eval.rescore_v2 import ref_m2f_maps, rescore
    from twigs.eval.run import sweep_kid
    from twigs.eval.v2 import JUDGE_MODEL, Judge

    names, ids = splits["seg_names"], splits["splits"]["test"]
    report(phase="score", of=4, unit="stages")
    kid_recs = read_json(args.coco / "meta_kid.json")
    if len(list(args.kid.glob("*.png"))) != len(kid_recs):
        save_kid_crops(str(args.coco), kid_recs, str(args.kid), workers=4)
    kid = sweep_kid(str(args.out), str(args.kid), splits, bs=8, key="variant")
    report(step=1)
    caps = {str(r["id"]): r["captions"] for r in read_json(args.coco / "meta_val.json")}
    NGPU = torch.cuda.device_count()   # judge sharded over all but the last GPU; scorers on the last
    EVDEV = f"cuda:{NGPU - 1}"
    ev = Evaluators(names, splits["box_names"], EVDEV, need=("clip", "seg"))
    ref_dir, m2f = args.out / "refs", args.out / "m2f"
    ref_m2f_maps(ev, ref_dir, m2f, ids, device=EVDEV, bs=2)
    report(step=2)
    # Qwen2.5-VL-7B does not fit one 11 GB card: shard it over GPUs 0-2 (fp16; Turing has no fast bf16).
    judge = Judge.__new__(Judge)
    judge.size = 448
    judge.proc = AutoProcessor.from_pretrained(JUDGE_MODEL, min_pixels=448**2, max_pixels=448**2)
    judge.proc.tokenizer.padding_side = "left"
    judge.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        JUDGE_MODEL, torch_dtype=torch.float16, device_map="balanced",
        max_memory={**{i: ("10GiB" if NGPU == 3 else "9GiB") for i in range(NGPU - 1)}, NGPU - 1: "0GiB"}).eval()
    judge.dev = judge.model.get_input_embeddings().weight.device
    variants = [f"pixeldit_{a}" for a in ARMS]
    df = rescore([(str(args.out), variants)], ref_dir, m2f, {"captions": caps}, names, ids,
                 str(args.out / "scores.csv"), vlm_subsets=(0,), device=EVDEV, bs=2, judge=judge, ev=ev)
    report(step=3)
    by = {v: df[df.variant == v].set_index("image_id").loc[ids] for v in variants}
    scalar = ("unrecognisable_frac", "vlm_legible", "iqa_quality")
    summary = []
    for v, data in by.items():
        res = {"variant": v, "kid_x100": 100 * kid[v]["kid"], "kid_std_x100": 100 * kid[v]["kid_std"]}
        objs = [set(o.strip().lower() for o in str(t).replace(",", "|").split("|") if o.strip())
                for t in data["vlm_objects"].fillna("")]
        res["vlm_vocabulary"] = len(Counter(o for s in objs for o in s))
        res["vlm_parse_rate"] = float(data["vlm_raw_ok"].mean())
        for m in scalar:
            res[m] = paired_bootstrap(mean_stat, data[m].to_numpy(), n_ids=len(ids))
            res[m + "_delta_vs_off"] = paired_bootstrap(mean_stat, data[m].to_numpy(),
                                                        by["pixeldit_off"][m].to_numpy(), n_ids=len(ids))
        summary.append(res)
        report(row="arms", m={"arm": v, "kid_x100": res["kid_x100"], "vlm_vocabulary": res["vlm_vocabulary"],
                              **{m: res[m][0] for m in scalar}})
    out = {"pixeldit": summary, "sana_published": SANA_PUBLISHED,
           "notes": "Identical ids, seeds, sampler and scoring code as the published Sana T-B numbers. Differences: "
                    "Qwen judge runs in fp16 sharded over three 2080 Ti (published: bf16 on L40S); Sana numbers are "
                    "the published values, not regenerated here."}
    (args.out / "summary.json").write_text(json.dumps(out, indent=2))
    report(step=4)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "generate", "score"))
    p.add_argument("--coco", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--kid", type=Path)
    p.add_argument("--ckpt", type=Path)
    a = p.parse_args()
    if a.stage == "prepare":
        prepare(a.coco)
        return
    splits = checked_splits(a.coco)
    generate(a, splits) if a.stage == "generate" else score(a, splits)


if __name__ == "__main__":
    main()
