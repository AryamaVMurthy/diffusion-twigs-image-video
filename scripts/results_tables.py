"""Render Markdown tables from downloaded report CSVs (results/eval/<name>/) for docs/RESULTS.md."""
import json
import sys

import pandas as pd

HEAD = ["clip", "miou", "seg_pix_acc", "depth_spearman", "depth_rmse", "box_recall", "box_match_iou"]


def fmt(v, lo, hi, d=3):
    return f"{v:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def modality_tables(root, variants, pairs):
    ms = pd.read_csv(f"{root}/modality_summary.csv")
    md = pd.read_csv(f"{root}/modality_diffs.csv")
    out = ["| metric | " + " | ".join(variants) + " |", "|---|" + "---|" * len(variants)]
    for m in HEAD:
        row = [m]
        for v in variants:
            r = ms[(ms.metric == m) & (ms.variant == v)]
            row.append(fmt(r.value.iloc[0], r.lo.iloc[0], r.hi.iloc[0], 2 if m == "clip" else 3) if len(r) else "")
        out.append("| " + " | ".join(row) + " |")
    out += ["", "| metric | " + " | ".join(f"{a} − {b}" for a, b in pairs) + " |", "|---|" + "---|" * len(pairs)]
    for m in HEAD:
        row = [m]
        for a, b in pairs:
            r = md[(md.metric == m) & (md.comparison == f"{a}-{b}")]
            if not len(r):
                row.append("")
                continue
            r = r.iloc[0]
            mark = (" ✓" if r.better else " ✗") if r.significant else ""
            row.append(f"{r['diff']:+.4f} [{r.lo:+.4f}, {r.hi:+.4f}]{mark}")
        out.append("| " + " | ".join(row) + " |")
    return "\n".join(out)


def kid_table(root):
    k = pd.read_csv(f"{root}/kid.csv")
    return "\n".join(["| set | KID ×10³ | n |", "|---|---|---|"] +
                     [f"| {r.group}/{r.tag} | {1e3 * r.kid:.2f} ± {1e3 * r.kid_std:.2f} | {r.n} |" for r in k.itertuples()])


if __name__ == "__main__":
    name = sys.argv[1]
    root = f"results/eval/{name}"
    if name == "main":
        print(modality_tables(root, ["A", "B", "C"], [("C", "B"), ("B", "A"), ("C", "A")]))
    else:
        print(modality_tables(root, ["A", "Bsg", "Csg"], [("Csg", "Bsg"), ("Bsg", "A"), ("Csg", "A")]))
    print()
    print(kid_table(root))
