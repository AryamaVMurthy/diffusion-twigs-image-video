"""Paired analysis of R5 image screens: per subset, each variant vs a reference variant.

usage: PYTHONPATH=. python scripts/analyze_r5.py <eval_dir> --ref TB [--subsets 1,4,5] [--extra other_eval_dir ...]
Metrics: mIoU vs GT seg (pooled, seg-supplied subsets), class-agnostic IoU, hallucinated / unrecognisable area,
VLM legible, CLIP (caption subsets), depth RMSE / Spearman (depth subsets), CLIP-IQA. Paired bootstrap over image ids.
"""
import argparse
import ast
import glob
import json

import numpy as np
import pandas as pd
import torch

NAMES = {1: "text", 2: "seg", 3: "text+seg", 4: "depth", 5: "text+depth", 6: "seg+depth", 7: "all3"}
COLS = [("halluc_frac", -1), ("unrecognisable_frac", -1), ("vlm_legible", 1), ("clip", 1), ("depth_rmse", -1),
        ("depth_spearman", 1), ("class_agnostic_iou", 1), ("iqa_quality", 1)]


def load(d):
    m = pd.DataFrame(json.load(open(f"{d}/manifest.json"))["rows"])
    sh = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{d}/scores/shard_*.csv"))]).drop_duplicates("row")
    df = m.merge(sh, on="row", how="left")
    try:
        v2 = pd.read_csv(f"{d}/v2.csv").drop_duplicates("row")
        df = df.merge(v2[["row"] + [c for c in v2.columns if c not in df.columns]], on="row", how="left")
    except FileNotFoundError:
        pass
    I, U = {}, {}
    for f in sorted(glob.glob(f"{d}/scores/shard_*_arrays.pt")):
        a = torch.load(f, weights_only=True)      # our own score arrays: dicts of tensors
        I.update({ast.literal_eval(k)[0]: v.double().numpy() for k, v in a.get("inter", {}).items()})   # keys are "(row, step)"
        U.update({ast.literal_eval(k)[0]: v.double().numpy() for k, v in a.get("union", {}).items()})
    return df, I, U


def miou(rows, I, U):
    i = sum(I[r] for r in rows)
    u = sum(U[r] for r in rows)
    k = u > 0
    return float((i[k] / u[k]).mean())


def boot(x, y, fn, B=1000, seed=0):
    r = np.random.default_rng(seed)
    n = len(x)
    d0 = fn(x) - fn(y)
    bs = []
    for _ in range(B):
        j = r.integers(0, n, n)
        bs.append(fn(x[j]) - fn(y[j]))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return d0, lo, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("d")
    ap.add_argument("--ref", required=True)
    ap.add_argument("--subsets", default="")
    a = ap.parse_args()
    df, I, U = load(a.d)
    subs = [int(s) for s in a.subsets.split(",")] if a.subsets else sorted(df.subset.unique())
    vars_ = [v for v in df.variant.unique() if v != a.ref]
    print(f"== {a.d}  ref={a.ref}  (✓/✗ = 95% CI excludes 0 in the good/bad direction)")
    for s in subs:
        R = df[(df.variant == a.ref) & (df.subset == s)].set_index("image_id")
        line = [f"[{NAMES.get(s, s)}] ref:"]
        if len(R) and R.row.iloc[0] in I:
            line.append(f"mIoU {miou(R.row.values, I, U):.3f}")
        for c, _ in COLS:
            if c in R and R[c].notna().any():
                line.append(f"{c.split('_')[0]} {R[c].mean():.3f}")
        print(" ".join(line))
        for v in vars_:
            X = df[(df.variant == v) & (df.subset == s)].set_index("image_id")
            ids = X.index.intersection(R.index)
            if not len(ids):
                continue
            out = []
            if R.row.iloc[0] in I and X.row.iloc[0] in I:
                xr, yr = X.loc[ids, "row"].values, R.loc[ids, "row"].values
                d0, lo, hi = boot(xr, yr, lambda r: miou(r, I, U), B=300)
                out.append(f"mIoU {d0:+.3f}{'✓' if lo > 0 else '✗' if hi < 0 else ''}")
            for c, sign in COLS:
                if c not in X or not X[c].notna().any():
                    continue
                x, y = X.loc[ids, c].values.astype(float), R.loc[ids, c].values.astype(float)
                ok = ~(np.isnan(x) | np.isnan(y))
                if ok.sum() < 5:
                    continue
                d0, lo, hi = boot(x[ok], y[ok], np.mean)
                good = (lo > 0 and sign > 0) or (hi < 0 and sign < 0)
                bad = (hi < 0 and sign > 0) or (lo > 0 and sign < 0)
                out.append(f"{c.split('_')[0]} {d0:+.3f}{'✓' if good else '✗' if bad else ''}")
            print(f"   {v:18s} " + " ".join(out))


if __name__ == "__main__":
    main()
