"""Summarise eval-v2 CSVs: seg views (GT / same-segmenter / grid / class-agnostic) and consistency checks, per variant."""
import argparse
import glob

import numpy as np
import pandas as pd
import torch

from twigs.eval.bootstrap import paired_bootstrap, mean_stat, miou_stat

SEG_KEYS = ["gt", "m2f", "g16", "g64"]
CONS = ["class_agnostic_iou", "unrecognisable_frac", "halluc_frac", "halluc_count", "iqa_quality", "iqa_natural",
        "vlm_legible", "vlm_artifacts", "vlm_nonexistent_objects"]


def load(paths):
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    arrays = {}
    for p in paths:
        arrays.update(torch.load(p.replace(".csv", "_arrays.pt"), weights_only=True))
    return df, arrays


def seg_subsets(df):
    return df[(df.subset.astype(int) & 2) > 0]


def summarise(df, arrays, variants, ref="A", seg_only=False):
    out = []
    ids = sorted(df.image_id.unique())
    d = seg_subsets(df) if seg_only else df
    for v in variants:
        dv = d[d.variant == v]
        row = {"variant": v, "n": len(dv)}
        for k in SEG_KEYS:
            I = np.stack([arrays[f"{r.eval}:{r.row}"][k][0].numpy() for r in seg_subsets(dv).itertuples()]) if len(seg_subsets(dv)) else None
            U = np.stack([arrays[f"{r.eval}:{r.row}"][k][1].numpy() for r in seg_subsets(dv).itertuples()]) if I is not None else None
            if I is not None:
                ok = U.sum(0) > 0
                row[f"miou_{k}"] = float((I.sum(0)[ok] / U.sum(0)[ok]).mean())
        for c in CONS:
            if c in dv:
                row[c] = float(pd.to_numeric(dv[c], errors="coerce").mean())
        out.append(row)
    return pd.DataFrame(out)


def paired(df, a, b, metric, subsets=None):
    """Per image average over subsets, then paired bootstrap a-b."""
    d = df if subsets is None else df[df.subset.isin(subsets)]
    pa = d[d.variant == a].groupby("image_id")[metric].mean()
    pb = d[d.variant == b].groupby("image_id")[metric].mean()
    idx = pa.index.intersection(pb.index)
    return paired_bootstrap(mean_stat, pa[idx].to_numpy(float), pb[idx].to_numpy(float), n_ids=len(idx))


def paired_miou(df, arrays, a, b, key="gt"):
    d = seg_subsets(df)
    def per_image(v):
        dv = d[d.variant == v]
        g = {}
        for r in dv.itertuples():
            I, U = arrays[f"{r.eval}:{r.row}"][key]
            gi = g.setdefault(r.image_id, [0, 0])
            gi[0] = gi[0] + I.numpy()
            gi[1] = gi[1] + U.numpy()
        return g
    ga, gb = per_image(a), per_image(b)
    ids = sorted(set(ga) & set(gb))
    A = (np.stack([ga[i][0] for i in ids]), np.stack([ga[i][1] for i in ids]))
    B = (np.stack([gb[i][0] for i in ids]), np.stack([gb[i][1] for i in ids]))
    return paired_bootstrap(miou_stat, A, B, n_ids=len(ids))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("--variants", default="A,B,C,Bsg,Csg,real")
    ap.add_argument("--ref", default="A")
    a = ap.parse_args()
    paths = [p for g in a.csvs for p in glob.glob(g)]
    df, arrays = load(paths)
    vs = [v for v in a.variants.split(",") if v in set(df.variant)]
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print("== all subsets (consistency checks) and seg-supplied subsets (seg views)")
    print(summarise(df, arrays, vs).round(4).to_string(index=False))
    print("\n== paired vs", a.ref)
    for v in vs:
        if v in (a.ref, "real"):
            continue
        res = {}
        for k in ("gt", "m2f", "g16", "g64"):
            p, lo, hi = paired_miou(df, arrays, v, a.ref, k)
            res[f"miou_{k}"] = f"{p:+.4f} [{lo:+.4f},{hi:+.4f}]"
        for m in ("class_agnostic_iou", "vlm_legible", "halluc_frac", "unrecognisable_frac", "iqa_quality"):
            if m in df:
                p, lo, hi = paired(df.assign(**{m: pd.to_numeric(df[m], errors="coerce")}), v, a.ref, m)
                res[m] = f"{p:+.4f} [{lo:+.4f},{hi:+.4f}]"
        print(v, "-", a.ref, res)
