"""Side-by-side sheets for the R5 twig class-list loop: rows = images (random, seeded, not cherry-picked), columns =
variants; under each loop variant the twig's final class-list prompt. Depth-only sheets also show the depth input.

usage: python scripts/twig_sheet.py <local_eval_dir> --variants TB,TB_seg,TB_seg_shuf --subset 0 --n 8 --out x.jpg
The eval dir must hold manifest.json, loop_log.jsonl and gen/main/<variant>-cfg3/<id>_s<subset>_full.png
(fetch with --fetch <remote_eval_dir> to rsync only the needed files from Turing).
"""
import argparse
import json
import os
import random
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REF = "results/transfer/cache/ref512"


def font(sz):
    for f in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/TTF/DejaVuSans.ttf"):
        if os.path.exists(f):
            return ImageFont.truetype(f, sz)
    return ImageFont.load_default()


def wrap(d, text, f, w):
    out, line = [], ""
    for word in text.split():
        t = (line + " " + word).strip()
        if d.textlength(t, font=f) > w and line:
            out.append(line)
            line = word
        else:
            line = t
    return out + [line] if line else out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("d")
    ap.add_argument("--variants", required=True)
    ap.add_argument("--labels", default="")
    ap.add_argument("--subset", type=int, required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ids", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fetch", default="")
    ap.add_argument("--size", type=int, default=256)
    a = ap.parse_args()
    V = a.variants.split(",")
    labels = a.labels.split(",") if a.labels else V
    if a.fetch:
        os.makedirs(a.d, exist_ok=True)
        subprocess.run(["rsync", "-az", f"turing:{a.fetch}/manifest.json", f"turing:{a.fetch}/loop_log.jsonl", a.d + "/"],
                       check=True)
    rows = json.load(open(f"{a.d}/manifest.json"))["rows"]
    all_ids = sorted({r["image_id"] for r in rows if r["subset"] == a.subset})
    ids = [int(x) for x in a.ids.split(",")] if a.ids else random.Random(a.seed).sample(all_ids, a.n)
    if a.fetch:
        files = [f"{v}-cfg3/{i}_s{a.subset}_full.png" for v in V for i in ids]
        os.makedirs(f"{a.d}/gen/main", exist_ok=True)
        lst = f"{a.d}/.fetch_list"
        open(lst, "w").write("\n".join(files))
        subprocess.run(["rsync", "-az", f"--files-from={lst}", f"turing:{a.fetch}/gen/main/", f"{a.d}/gen/main/"], check=True)
    lists = {}
    if os.path.exists(f"{a.d}/loop_log.jsonl"):
        for line in open(f"{a.d}/loop_log.jsonl"):
            r = json.loads(line)
            if r["subset"] == a.subset:
                lists[(r["variant"], r["image_id"])] = r["text"].replace("a photo containing: ", "").replace("a photo", "(none)")
    S, cap = a.size, 46
    cols = (["depth input"] if a.subset & 4 else []) + labels
    f, fb = font(13), font(15)
    W, H = len(cols) * (S + 6) + 6, 30 + len(ids) * (S + cap + 6)
    sheet = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(sheet)
    for c, name in enumerate(cols):
        d.text((6 + c * (S + 6) + 4, 7), name, fill="black", font=fb)
    for r, iid in enumerate(ids):
        y = 30 + r * (S + cap + 6)
        c0 = 0
        if a.subset & 4:
            z = np.load(f"{REF}/{iid}.npz")
            dep = (z["depth512"].astype(np.float32) * 255).astype(np.uint8)
            sheet.paste(Image.fromarray(dep).convert("RGB").resize((S, S)), (6, y))
            c0 = 1
        for c, v in enumerate(V):
            x = 6 + (c + c0) * (S + 6)
            p = f"{a.d}/gen/main/{v}-cfg3/{iid}_s{a.subset}_full.png"
            im = Image.open(p).convert("RGB").resize((S, S), Image.BICUBIC) if os.path.exists(p) else Image.new("RGB", (S, S), (90, 90, 90))
            sheet.paste(im, (x, y))
            t = lists.get((v, iid))
            if t:
                for k, ln in enumerate(wrap(d, "twig: " + t, f, S)[:3]):
                    d.text((x, y + S + 2 + k * 14), ln, fill=(20, 60, 140), font=f)
    sheet.save(a.out, quality=88)
    print(a.out, ids)


if __name__ == "__main__":
    main()
