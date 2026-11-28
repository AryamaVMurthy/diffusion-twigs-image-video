"""Diversity of an R5 image screen per variant: VLM object vocabulary size, share of the most common object, and the
fraction of images whose VLM object list is a single generic 'scene' word (sky/wall/...): the collapse signature."""
import json
import sys
from collections import Counter

import pandas as pd

d = sys.argv[1]
sub = int(sys.argv[2]) if len(sys.argv) > 2 else None
m = pd.DataFrame(json.load(open(f"{d}/manifest.json"))["rows"])
v = pd.read_csv(f"{d}/v2.csv").drop_duplicates("row")
v = v[["row", "vlm_objects"]].merge(m[["row", "variant", "subset"]], on="row")
if sub is not None:
    v = v[v.subset == sub]
SCENE = {"sky", "wall", "clouds", "cloud", "ceiling", "floor", "background", "ground", "water"}
for var, g in v.groupby("variant", sort=False):
    objs = [[o.strip().lower() for o in str(x).replace(",", "|").split("|") if o.strip()] for x in g.vlm_objects.fillna("")]
    c = Counter(o for L in objs for o in set(L))
    top, n = c.most_common(1)[0] if c else ("-", 0)
    scene_only = sum(1 for L in objs if L and set(L) <= SCENE) / max(1, len(objs))
    print(f"{var:16s} n={len(objs):3d} vocab={len(c):3d} top='{top}' {n / max(1, len(objs)):.2f} scene_only={scene_only:.3f}")
