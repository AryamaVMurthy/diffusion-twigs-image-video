"""Summarise frame-editing eval: per variant x change subset, paired bootstrap vs baselines."""
import argparse

import numpy as np
import pandas as pd

from twigs.eval.bootstrap import paired_bootstrap, mean_stat

SUB = {0: "-", 1: "mask", 2: "box", 4: "pose", 8: "text", 9: "mask+text", 12: "pose+text", 13: "mask+pose+text", 15: "all"}
METRICS = [("mask_iou", True), ("bg_psnr", True), ("psnr", True), ("lpips", False), ("ssim", True), ("dino_full", True),
           ("dino_identity", True), ("pose_pck", True), ("vlm_change_done", True), ("vlm_same_scene", True),
           ("vlm_legible", True), ("iqa_quality", True)]

ap = argparse.ArgumentParser()
ap.add_argument("csv", nargs="+", help="several runs may be merged (noise is seeded per pair key)")
ap.add_argument("--refs", default="copy_source,cut_paste")
a = ap.parse_args()
df = pd.concat([pd.read_csv(c) for c in a.csv]).drop_duplicates(["variant", "subset", "pair"])
df["sub"] = df.subset.map(SUB)
mets = [m for m, _ in METRICS if m in df]
pd.set_option("display.width", 260)
pd.set_option("display.max_columns", 30)
print(df.groupby(["variant", "sub"])[mets].mean().round(3).to_string())
print()
for ref in a.refs.split(","):
    rdf = df[df.variant == ref]
    multi = rdf.subset.nunique() > 1      # a model reference is matched per (pair, subset); a baseline per pair
    for (v, s), d in df[~df.variant.isin(a.refs.split(","))].groupby(["variant", "subset"]):
        if d.subset.iloc[0] == 0:
            continue
        rb = (rdf[rdf.subset == s] if multi else rdf).set_index("pair")
        d = d.set_index("pair")
        idx = d.index.intersection(rb.index)
        out = []
        for m, hib in METRICS:
            if m not in d or d[m].isna().all():
                continue
            x, y = d.loc[idx, m].to_numpy(float), rb.loc[idx, m].to_numpy(float)
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() < 5:
                continue
            p, lo, hi = paired_bootstrap(mean_stat, x[ok], y[ok], n_ids=int(ok.sum()))
            sig = (lo > 0 or hi < 0)
            mark = ("✓" if (p > 0) == hib else "✗") if sig else ""
            out.append(f"{m} {p:+.3f}{mark}")
        print(f"{v} [{SUB[s]}] − {ref}: " + ", ".join(out))
