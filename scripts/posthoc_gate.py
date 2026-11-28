"""Exact post-hoc twig gate: sampling is deterministic per pair, so 'restart only if IoU(twig, source mask) < gate'
equals taking the restart row where the twig's stay_iou < gate and the no-restart baseline row elsewhere
(verified bit-exact against the real W1vp1500_g85 run). Prints paired deltas vs the baseline with bootstrap CIs.

usage: python scripts/posthoc_gate.py <base.csv> <base_variant> <restart.csv> <restart_variant> <twig_log.jsonl> [gates...]
"""
import json
import sys

import numpy as np
import pandas as pd

M = ["mask_iou", "psnr", "bg_psnr", "lpips", "dino_identity", "pose_pck", "vlm_change_done"]


def ci(x, n=4000, seed=0):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    r = np.random.default_rng(seed); bs = r.choice(x, (n, len(x))).mean(1)
    return x.mean(), np.quantile(bs, .025), np.quantile(bs, .975)


def main():
    bf, bv, rf, rv, lf = sys.argv[1:6]
    gates = [float(g) for g in sys.argv[6:]] or [0.85]
    r = pd.read_csv(rf); r = r[r.variant == rv].set_index("pair")
    sub = r.subset.iloc[0]
    b = pd.read_csv(bf); b = b[(b.variant == bv) & (b.subset == sub)].set_index("pair")     # same subset as restart
    assert b.index.is_unique and r.index.is_unique, "duplicate pairs"
    lg = pd.DataFrame([json.loads(l) for l in open(lf)]).set_index("row")
    pairs = r.index.intersection(b.index).intersection(lg.index)
    for g in gates + [9.0]:
        use = lg.loc[pairs, "stay_iou"] < g
        comp = pd.concat([r.loc[use[use].index], b.loc[use[~use].index]]).loc[pairs]
        tag = "always" if g > 1 else f"g{int(g*100)}"
        out = [f"{tag:7s} restart {use.mean():.2f}"]
        for m in M:
            if m not in comp or m not in b or comp[m].isna().all():
                continue
            mu, lo, hi = ci(comp[m].values - b.loc[pairs, m].values)
            star = "✓" if lo > 0 else ("✗" if hi < 0 else "")
            if m == "lpips":
                star = "✓" if hi < 0 else ("✗" if lo > 0 else "")
            out.append(f"{m} {mu:+.3f}{star}")
        cd = (f"| change_done {comp.vlm_change_done.mean():.3f} vs base {b.loc[pairs].vlm_change_done.mean():.3f}"
              if "vlm_change_done" in comp and "vlm_change_done" in b else "")
        print("  ".join(out), cd)


if __name__ == "__main__":
    main()
