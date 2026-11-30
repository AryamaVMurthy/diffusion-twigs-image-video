"""Image pilots on frozen PixelDiT 1024 px with the 3k-step presence twig (50 COCO test seeds).

A (restart): pass 1 samples with the empty prompt and the presence twig reads it at step READ; pass 2 re-samples from
   the same noise with the twig's sampled class list as the prompt from step 0 (CFG 3). Control: another image's list.
B (early): the in-trajectory presence loop at steps 2/6/10 instead of 6/10/14.
Existing arms (no_loop, sample = loop 6/10/14, shuffled) are copied from run 37fe0d26 (identical seeds).
"""
import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import scripts.ada.frozen_presence as fp
from scripts.ada.presence1k import PixelDiT1k
from twigs.data.preprocess import class_list_text
from twigs.eval.manifest import finalize, fname, row
from twigs.rng import gen, hash64
from twigs.sample.solvers import make_solver
from twigs.train.presence import PresenceTwig

N, READ, CFG = 50, 4, 3.0
OLD = Path.home() / "twigs-presence1k"
COPIED = ("no_loop", "sample", "shuffled")
NEW = ("early_2_6_10", "restart", "restart_shuffled")


def lists_from_probs(probs, g):
    return [[int(c) for c in torch.argsort(p, descending=True) if torch.rand((), generator=g) < p[c]][:12] for p in probs]


@torch.no_grad()
def sample(bb, z, text, empty, steps=20, stop=None, read=None, head=None):
    solver = make_solver("dpm2m", steps, bb.device, ["rgb"])
    probs = None
    for i, t in enumerate(solver.ts[:-1]):
        v, h = bb.read(z, t.view(1), text)
        if read is not None and i == read:
            probs = head(h, t.view(1)).sigmoid().cpu()
            if stop is not None:
                return None, probs
        if text is not empty:
            u, _ = bb.read(z, t.view(1), empty)
            v = u + CFG * (v - u)
        z = solver.step(i, "rgb", v, z)
    return z, probs


def generate(coco, out):
    dev = torch.device("cuda", 0)
    ids = fp.checked_splits(coco)["splits"]["test"][:N]
    names = fp.checked_splits(coco)["seg_names"]
    bb = PixelDiT1k(dev)
    head = PresenceTwig(bb.width).to(dev).eval()
    head.load_state_dict(torch.load(OLD / "pixeldit_presence.pt", map_location=dev, weights_only=True))
    empty = bb.text([""])
    rows, _ = finalize([row(i, 0, f"pixeldit_{a}", "main", cfg=3.0, kid=True) for a in COPIED + NEW for i in ids])
    (out / "manifest.json").write_text(json.dumps({"rows": rows}))
    for r in rows:   # copy existing arms
        if r["variant"].split("pixeldit_")[1] in COPIED:
            dst = out / "gen" / (fname(r) + ".png")
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(OLD / "gen" / (fname(r) + ".png"), dst)
    fp.report(phase="generate", of=N, unit="seeds")
    log = []
    # pass-1 reads for every seed (needed by the restart and its shuffled control)
    read_lists = {}
    for i in ids:
        r = row(i, 0, "x", "main", cfg=3.0)
        z = torch.randn(1, *bb.shape, generator=gen(r["seed"])).to(dev)
        _, probs = sample(bb, z, empty, empty, stop=True, read=READ, head=head)
        read_lists[i] = lists_from_probs(probs, torch.Generator().manual_seed(hash64("restart", i)))[0]
    for n, i in enumerate(ids, 1):
        r = row(i, 0, "x", "main", cfg=3.0)
        z0 = torch.randn(1, *bb.shape, generator=gen(r["seed"])).to(dev)
        other = ids[(ids.index(i) + 1) % len(ids)]
        for arm in NEW:
            if arm == "early_2_6_10":
                loop = fp.PresenceLoop(None, torch.arange(1), torch.zeros(1, dtype=torch.long), torch.zeros(1, dtype=torch.bool),
                                       torch.ones(1, dtype=torch.bool), names, bb.encode, dev, mode="pred", points=(2, 6, 10),
                                       read="sample", seed=hash64("loop", i))
                solver = make_solver("dpm2m", 20, dev, ["rgb"])
                z, text = z0.clone(), empty
                for k, t in enumerate(solver.ts[:-1]):
                    v, h = bb.read(z, t.view(1), text)
                    if k in loop.points:
                        p = head(h, t.view(1)).sigmoid().cpu()
                    if text is not empty:
                        u, _ = bb.read(z, t.view(1), empty)
                        v = u + CFG * (v - u)
                    if k in loop.points:
                        text = loop.compose(loop(k, None, probs=p), text)
                    z = solver.step(k, "rgb", v, z)
                prompt = loop.log[-1]["text"] if loop.log else ""
            else:
                cls = read_lists[i] if arm == "restart" else read_lists[other]
                prompt = class_list_text(names, cls) or "a photo"
                z, _ = sample(bb, z0.clone(), bb.text([prompt]), empty)
            img = bb.decode(z)[0].permute(1, 2, 0).cpu().numpy()
            rr = row(i, 0, f"pixeldit_{arm}", "main", cfg=3.0, kid=True)
            dst = out / "gen" / (fname(rr) + ".png")
            dst.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(img).save(dst)
            log.append(dict(image_id=i, arm=arm, prompt=prompt))
        fp.report(step=n)
    (out / "prompts.jsonl").write_text("".join(json.dumps(x) + "\n" for x in log))


def score(coco, out, kid):
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from twigs.eval.bootstrap import mean_stat, paired_bootstrap
    from twigs.eval.evaluators import Evaluators
    from twigs.eval.rescore_v2 import ref_m2f_maps, rescore
    from twigs.eval.run import sweep_kid
    from twigs.eval.v2 import JUDGE_MODEL, Judge
    splits = fp.checked_splits(coco)
    names, ids = splits["seg_names"], splits["splits"]["test"][:N]
    (out / "refs").mkdir(exist_ok=True)
    for i in ids:
        for ext in (".png", ".npz"):
            shutil.copy(OLD / "refs" / f"{i}{ext}", out / "refs" / f"{i}{ext}")
    fp.report(phase="score", of=3, unit="stages")
    k = sweep_kid(str(out), str(kid), splits, device="cuda:2", bs=8, key="variant")
    fp.report(step=1)
    caps = {str(r["id"]): r["captions"] for r in fp.read_json(coco / "meta_val.json")}
    ev = Evaluators(names, splits["box_names"], "cuda:2", need=("clip", "seg"))
    ref_m2f_maps(ev, out / "refs", out / "m2f", ids, device="cuda:2", bs=2)
    judge = Judge.__new__(Judge)
    judge.size = 448
    judge.proc = AutoProcessor.from_pretrained(JUDGE_MODEL, min_pixels=448**2, max_pixels=448**2)
    judge.proc.tokenizer.padding_side = "left"
    judge.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        JUDGE_MODEL, torch_dtype=torch.float16, device_map="balanced", max_memory={0: "10GiB", 1: "10GiB"}).eval()
    judge.dev = judge.model.get_input_embeddings().weight.device
    variants = [f"pixeldit_{a}" for a in COPIED + NEW]
    df = rescore([(str(out), variants)], out / "refs", out / "m2f", {"captions": caps}, names, ids,
                 str(out / "scores.csv"), vlm_subsets=(0,), device="cuda:2", bs=2, judge=judge, ev=ev)
    fp.report(step=2)
    by = {v: df[df.variant == v].set_index("image_id").loc[ids] for v in variants}
    res = []
    for v in variants:
        d = by[v]
        objs = [set(o.strip().lower() for o in str(t).replace(",", "|").split("|") if o.strip()) for t in d["vlm_objects"].fillna("")]
        r = dict(variant=v, kid_x100=100 * k[v]["kid"], vocab=len(Counter(o for s in objs for o in s)))
        for m in ("unrecognisable_frac", "vlm_legible", "iqa_quality"):
            r[m] = paired_bootstrap(mean_stat, d[m].to_numpy(), n_ids=N)
            for base in ("pixeldit_no_loop", "pixeldit_shuffled", "pixeldit_restart_shuffled", "pixeldit_sample"):
                r[f"{m}_vs_{base.split('_', 1)[1]}"] = paired_bootstrap(mean_stat, d[m].to_numpy(), by[base][m].to_numpy(), n_ids=N)
        res.append(r)
        fp.report(row="arms", m={"arm": v, "kid_x100": r["kid_x100"], **{m: r[m][0] for m in ("unrecognisable_frac", "vlm_legible", "iqa_quality")}})
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    fp.report(step=3)


if __name__ == "__main__":
    stage, coco, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    generate(coco, out) if stage == "generate" else score(coco, out, Path(sys.argv[4]))
