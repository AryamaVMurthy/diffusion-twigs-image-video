"""Exact evaluation of the twig-gated policy (R5-VTG): per clip, the twig's raw read (stay_iou, logged in pass 1 of the
plain run) chooses between two restart arms that share per-pair noise: the 'move' arm (e.g. lambda=3 + motion guidance)
when stay_iou < gate, otherwise the 'stay' arm (e.g. lambda=0.5). Sampling is deterministic per pair, so the composite
equals running the policy. Prints paired deltas vs the baseline with 95% bootstrap CIs and McNemar flips on change_done.

usage: python scripts/gated_policy.py BASE.csv BASE_VARIANT STAY.csv STAY_VARIANT STAY_LOG.jsonl MOVE.csv MOVE_VARIANT [gate]
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest

M = ["mask_iou", "psnr", "bg_psnr", "lpips", "dino_identity", "pose_pck", "vlm_change_done"]


def load(f, v, sub=None):
    d = pd.read_csv(f)
    d = d[d.variant == v]
    if sub is not None:
        d = d[d.subset == sub]
    d = d.set_index("pair")
    assert d.index.is_unique, f"duplicate pairs in {f}:{v}"
    return d


def main():
    bf, bv, sf, sv, lf, mf, mv = sys.argv[1:8]
    gate = float(sys.argv[8]) if len(sys.argv) > 8 else 0.85
    s = load(sf, sv)
    sub = s.subset.iloc[0]
    b, m = load(bf, bv, sub), load(mf, mv, sub)
    lg = pd.DataFrame([json.loads(l) for l in open(lf)]).set_index("row")
    P = s.index.intersection(m.index).intersection(b.index).intersection(lg.index)
    use = lg.loc[P, "stay_iou"] < gate
    comp = pd.concat([m.loc[use[use].index], s.loc[use[~use].index]]).loc[P]
    rng = np.random.default_rng(0)
    out = [f"subset {sub} n={len(P)} move-arm share {use.mean():.2f}"]
    for k in M:
        if k not in comp or k not in b or comp[k].isna().all() or b[k].isna().all():
            continue
        d = (comp[k] - b.loc[P, k]).values.astype(float)
        d = d[~np.isnan(d)]
        lo, hi = np.quantile(rng.choice(d, (4000, len(d))).mean(1), [.025, .975])
        good, bad = ((hi < 0), (lo > 0)) if k == "lpips" else ((lo > 0), (hi < 0))
        out.append(f"{k} {d.mean():+.3f}{'✓' if good else ('✗' if bad else '')}")
    print("  ".join(out))
    if "vlm_change_done" in comp and "vlm_change_done" in b and not b.vlm_change_done.isna().all():
        d = pd.DataFrame(dict(b=b.loc[P].vlm_change_done, v=comp.vlm_change_done)).dropna()
        dn, up = int(((d.b == 1) & (d.v == 0)).sum()), int(((d.b == 0) & (d.v == 1)).sum())
        p = binomtest(dn, dn + up).pvalue if dn + up else 1.0
        print(f"  change_done {d.v.mean():.3f} vs base {d.b.mean():.3f}  (flips {dn} down / {up} up, McNemar p={p:.2f})")


if __name__ == "__main__":
    main()
