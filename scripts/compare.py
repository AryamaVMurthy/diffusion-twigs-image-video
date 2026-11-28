"""Compare variants in an experiment_eval directory: v1 modality summary + paired diffs vs a reference, and v2 checks."""
import argparse
import json
import subprocess
import sys

import pandas as pd

from twigs.eval.report import Data, modality_summary

ap = argparse.ArgumentParser()
ap.add_argument("base")
ap.add_argument("--ref", default="A")
ap.add_argument("--split", default="pilot")
ap.add_argument("--splits-json", default="results/turing_stage/coco/splits.json")
a = ap.parse_args()

D = Data(a.base)
variants = list(json.load(open(f"{a.base}/manifest.json"))["ckpts"])
ids = sorted(D.df.image_id.unique())
pairs = [(v, a.ref) for v in variants if v != a.ref]
ms, md = modality_summary(D, "main", variants, ids, pairs)
pd.set_option("display.width", 250)
ms["s"] = ms.apply(lambda r: f"{r.value:.4f} [{r.lo:.4f},{r.hi:.4f}]", axis=1)
print(ms.pivot(index="metric", columns="variant", values="s").to_string())
md["s"] = md.apply(lambda r: f"{r['diff']:+.4f} [{r.lo:+.4f},{r.hi:+.4f}]{' *' if r.significant else ''}", axis=1)
print(md.pivot(index="metric", columns="comparison", values="s").to_string())
ms.to_csv(f"{a.base}/compare_v1.csv", index=False)
md.to_csv(f"{a.base}/compare_v1_diffs.csv", index=False)
print("\n== v2 (consistency checks)")
sys.stdout.flush()
subprocess.run([sys.executable, "scripts/analyze_v2.py", f"{a.base}/v2.csv", "--variants", ",".join(variants), "--ref", a.ref], check=True)
