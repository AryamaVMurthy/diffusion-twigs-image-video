"""VLM 'change_done' ceiling: run the same edit judge on the REAL next frame of each pair (source -> real target, same
change text). Calibrates how often the judge says the change is done when it truly happened (small real motions).

usage: python scripts/judge_real.py <edit_scores.csv> <png_dir> <out.csv>
"""
import sys

import pandas as pd
from PIL import Image

from twigs.eval.v2 import Judge


def main():
    scores, png, out = sys.argv[1:4]
    d = pd.read_csv(scores)
    d = d[d.vlm_change_done.notna()].drop_duplicates("key")      # judged rows only, then one per pair
    j = Judge("cuda")
    src = [Image.open(f"{png}/{k}_src.png") for k in d.key]
    tgt = [Image.open(f"{png}/{k}_tgt.png") for k in d.key]
    res = j.rate_edit(src, tgt, list(d.text))
    r = pd.DataFrame(res)
    r.insert(0, "key", list(d.key))
    r.to_csv(out, index=False)
    print(out, len(r), "change_done mean", r["vlm_change_done"].mean())


if __name__ == "__main__":
    main()
