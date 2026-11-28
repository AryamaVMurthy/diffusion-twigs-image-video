"""RGB-twig consistency: does the generated image agree with the model's own twig prediction?"""
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from twigs.constants import VOID
from twigs.data.rasterize import seg_pool
from twigs.eval.manifest import fname
from twigs.eval.metrics import spearman

RUNS = {"B": ("main", "B"), "C": ("main", "C"), "Bsg": ("followup", "Bsg"), "Csg": ("followup", "Csg")}


def _p(x):
    return ((x.float() + 1) / 2).clamp(0, 1)


def run_consistency(subsets, ref_dir, splits, device="cuda", bs=8):
    from twigs.eval.evaluators import Evaluators
    ev = Evaluators(splits["seg_names"], splits["box_names"], device, need=("seg", "depth"))
    recs = []
    for vname, (ename, var) in RUNS.items():
        base = f"/runs/eval/{ename}"
        rows = [r for r in json.load(open(f"{base}/manifest.json"))["rows"]
                if r["group"] == "main" and r["variant"] == var and r["subset"] in subsets]
        for k in range(0, len(rows), bs):
            chunk = [r for r in rows[k:k + bs] if os.path.exists(f"{base}/gen/{fname(r)}_twigs.pt")]
            if not chunk:
                continue
            img = torch.from_numpy(np.stack([np.asarray(Image.open(f"{base}/gen/{fname(r)}.png").convert("RGB")) for r in chunk]))
            img = img.permute(0, 3, 1, 2).to(device)
            seg = ev.seg(img).cpu().numpy()
            dep = F.avg_pool2d(ev.inv_depth(img)[:, None], 32)[:, 0].cpu()
            tw = [torch.load(f"{base}/gen/{fname(r)}_twigs.pt", weights_only=True) for r in chunk]
            for j, r in enumerate(chunk):
                s = seg[j].copy()
                s[s < 0] = VOID
                gen_frac, gen_valid = seg_pool(s.astype(np.uint8))
                gen_arg = gen_frac.argmax(0)
                twig_arg = _p(tw[j]["seg"]).numpy().argmax(0)
                other = tw[(j + 1) % len(chunk)]
                ref = np.load(os.path.join(ref_dir, f"{r['image_id']}.npz"))
                gt_frac, gt_valid = seg_pool(ref["seg_cls512"])
                gt_arg = gt_frac.argmax(0)
                v = gen_valid[0] > 0.5
                vg = (gen_valid[0] > 0.5) & (gt_valid[0] > 0.5)
                gd = dep[j].flatten()
                rd = F.avg_pool2d(torch.from_numpy(ref["depth512"].astype(np.float32))[None, None], 32).flatten()
                recs.append(dict(
                    variant=vname, subset=r["subset"], image_id=r["image_id"],
                    seg_img_vs_own_twig=float((gen_arg == twig_arg)[v].mean()) if v.any() else np.nan,
                    seg_img_vs_other_twig=float((gen_arg == _p(other["seg"]).numpy().argmax(0))[v].mean()) if v.any() else np.nan,
                    seg_img_vs_gt=float((gen_arg == gt_arg)[vg].mean()) if vg.any() else np.nan,
                    seg_twig_vs_gt=float((twig_arg == gt_arg)[gt_valid[0] > 0.5].mean()),
                    depth_img_vs_own_twig=spearman(gd, _p(tw[j]["depth"]).flatten()),
                    depth_img_vs_other_twig=spearman(gd, _p(other["depth"]).flatten()),
                    depth_img_vs_gt=spearman(gd, rd),
                    depth_twig_vs_gt=spearman(_p(tw[j]["depth"]).flatten(), rd)))
        print(f"[consistency] {vname} done ({len(rows)} rows)", flush=True)
    df = pd.DataFrame(recs)
    os.makedirs("/runs/analysis", exist_ok=True)
    df.to_csv("/runs/analysis/consistency.csv", index=False)
    summ = df.groupby(["variant", "subset"]).mean(numeric_only=True).drop(columns=["image_id"]).round(3)
    print(summ.to_string(), flush=True)
    return summ.reset_index().to_dict("records")
