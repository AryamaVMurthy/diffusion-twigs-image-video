"""Build labelled inspection sheets from downloaded generations (results/inspect) for manual review + the report."""
import json
import os

import numpy as np
import torch
from PIL import Image, ImageDraw

from twigs.data.masking import subset_name
from twigs.data.rasterize import seg_pool

ROOT = "results/inspect/eval"
REF = "results/transfer/cache/ref512"
OUT = "results/inspect/sheets"
PAL = np.random.default_rng(3).integers(30, 235, (256, 3)).astype(np.uint8)
PAL[255] = 0
os.makedirs(OUT, exist_ok=True)


def gen(name, group, tag, iid, s, mask="full", suffix=""):
    p = f"{ROOT}/{name}/gen/{group}/{tag}/{iid}_s{s}_{mask.replace(':', '')}{suffix}"
    return p


def img(p, size):
    if not os.path.exists(p):
        return Image.new("RGB", (size, size), (60, 60, 60))
    return Image.open(p).convert("RGB").resize((size, size), Image.BICUBIC)


def cond_panel(iid, s, size, mask_vis=None):
    z = np.load(f"{REF}/{iid}.npz")
    canvas = np.zeros((512, 512, 3), np.uint8)
    if s & 4:
        d = (z["depth512"].astype(np.float32) * 255).astype(np.uint8)
        canvas = np.stack([d] * 3, -1)
    if s & 2:
        canvas = (0.35 * canvas + 0.65 * PAL[z["seg_cls512"]]).astype(np.uint8)
    im = Image.fromarray(canvas)
    if s & 8:
        dr = ImageDraw.Draw(im)
        for x1, y1, x2, y2 in z["boxes"].tolist():
            dr.rectangle([x1, y1, x2, y2], outline=(255, 50, 50), width=5)
    if s & 1 and not (s & 14):
        ImageDraw.Draw(im).text((20, 240), "text only", fill=(220, 220, 220))
    return im.resize((size, size), Image.NEAREST)


def twig_panels(tw, size):
    """seg argmax colour, depth gray, box occupancy max -> 3 images (twig state in [-1,1])."""
    p = lambda x: ((x.float() + 1) / 2).clamp(0, 1).numpy()
    seg = PAL[p(tw["seg"]).argmax(0)]
    dep = (np.stack([p(tw["depth"])[0]] * 3, -1) * 255).astype(np.uint8)
    box = (np.stack([p(tw["box"]).max(0)] * 3, -1) * 255).astype(np.uint8)
    return [Image.fromarray(a).resize((size, size), Image.NEAREST) for a in (seg, dep, box)]


def gt_panels(iid, size):
    z = np.load(f"{REF}/{iid}.npz")
    frac, valid = seg_pool(z["seg_cls512"])
    seg = PAL[frac.argmax(0)]
    seg[valid[0] < 0.5] = 0
    d = torch.nn.functional.avg_pool2d(torch.from_numpy(z["depth512"].astype(np.float32))[None, None], 32)[0, 0].numpy()
    dep = (np.stack([d] * 3, -1) * 255).astype(np.uint8)
    occ = np.zeros((16, 16), np.float32)
    for x1, y1, x2, y2 in z["boxes"].tolist():
        occ[int(y1 // 32):int(np.ceil(y2 / 32)), int(x1 // 32):int(np.ceil(x2 / 32))] = 1
    box = (np.stack([occ] * 3, -1) * 255).astype(np.uint8)
    return [Image.fromarray(a).resize((size, size), Image.NEAREST) for a in (seg, dep, box)]


def grid(rows, labels, col_labels, size, path, quality=88):
    lab_h, lab_w = 22, 150
    W = lab_w + size * len(col_labels)
    H = lab_h + len(rows) * (size + 4)
    sheet = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(sheet)
    for j, c in enumerate(col_labels):
        d.text((lab_w + j * size + 6, 5), c, fill=(0, 0, 0))
    for i, (row, lab) in enumerate(zip(rows, labels)):
        y = lab_h + i * (size + 4)
        d.text((6, y + size // 2 - 6), lab, fill=(0, 0, 0))
        for j, im in enumerate(row):
            sheet.paste(im, (lab_w + j * size, y))
    sheet.save(path, quality=quality)
    return path


def per_image_sheet(iid, size=220):
    rows, labels = [], []
    for s in [1, 2, 4, 8, 3, 15]:
        row = [img(f"{REF}/{iid}.png", size), cond_panel(iid, s, size)]
        for v, n in [("A", "main"), ("B", "main"), ("C", "main"), ("Bsg", "followup"), ("Csg", "followup")]:
            row.append(img(gen(n, "main", f"{v}-cfg3", iid, s) + ".png", size))
        rows.append(row)
        labels.append(subset_name(s))
    return grid(rows, labels, ["reference", "supplied", "A", "B", "C", "B_sg", "C_sg"], size, f"{OUT}/img_{iid}.jpg")


def twig_sheet(iid, size=150):
    rows, labels = [], []
    rows.append([img(f"{REF}/{iid}.png", size)] + gt_panels(iid, size))
    labels.append("ground truth")
    for v, n in [("B", "main"), ("C", "main"), ("Csg", "followup")]:
        for s in (1, 3, 15):
            p = gen(n, "main", f"{v}-cfg3", iid, s)
            if not os.path.exists(p + "_twigs.pt"):
                continue
            tw = torch.load(p + "_twigs.pt", weights_only=True)
            rows.append([img(p + ".png", size)] + twig_panels(tw, size))
            labels.append(f"{v} | {subset_name(s)}")
    return grid(rows, labels, ["RGB", "seg twig", "depth twig", "box twig"], size, f"{OUT}/twig_{iid}.jpg")


def interventions_sheet(ids, size=200):
    rows, labels = [], []
    for iid in ids:
        for s in (15, 2, 8):
            row = [img(f"{REF}/{iid}.png", size), cond_panel(iid, s, size), img(gen("main", "main", "C-cfg3", iid, s) + ".png", size)]
            for fb in ("off", "frozen", "shuffled"):
                row.append(img(gen("main", "feedback", f"C-fb_{fb}-cfg3", iid, s) + ".png", size))
            row.append(img(gen("main", "feedback", "C-fb_oracle-cfg3", iid, s) + ".png", size) if s == 15 else Image.new("RGB", (size, size), "white"))
            rows.append(row)
            labels.append(f"{iid} {subset_name(s)}")
    return grid(rows, labels, ["reference", "supplied", "C (on)", "off", "frozen", "shuffled", "oracle"], size, f"{OUT}/interventions.jpg")


def interventions_sg_sheet(ids, size=200):
    rows, labels = [], []
    for iid in ids:
        for s in (15, 2):
            row = [img(f"{REF}/{iid}.png", size), cond_panel(iid, s, size), img(gen("followup", "main", "Csg-cfg3", iid, s) + ".png", size)]
            for fb in ("off", "shuffled"):
                row.append(img(gen("followup", "feedback", f"Csg-fb_{fb}-cfg3", iid, s) + ".png", size))
            rows.append(row)
            labels.append(f"{iid} {subset_name(s)}")
    return grid(rows, labels, ["reference", "supplied", "C_sg (on)", "off", "shuffled"], size, f"{OUT}/interventions_sg.jpg")


def traj_sheet(ids, size=170):
    rows, labels = [], []
    for iid in ids:
        for v in ("B", "C"):
            row = []
            for st in (5, 10, 15):
                row.append(img(f"{ROOT}/main/gen/traj/{v}-cfg3/{iid}_s15_full_snap{st}.png", size))
            row.append(img(f"{ROOT}/main/gen/traj/{v}-cfg3/{iid}_s15_full.png", size))
            for st in (5, 10, 15):
                p = f"{ROOT}/main/gen/traj/{v}-cfg3/{iid}_s15_full_snap{st}_twigs.pt"
                row.append(twig_panels(torch.load(p, weights_only=True), size)[0] if os.path.exists(p) else Image.new("RGB", (size, size)))
            p = f"{ROOT}/main/gen/traj/{v}-cfg3/{iid}_s15_full_twigs.pt"
            row.append(twig_panels(torch.load(p, weights_only=True), size)[0] if os.path.exists(p) else Image.new("RGB", (size, size)))
            rows.append(row)
            labels.append(f"{iid} {v}")
    return grid(rows, labels, ["x0 @5", "x0 @10", "x0 @15", "final", "seg twig @5", "@10", "@15", "final"], size, f"{OUT}/trajectory.jpg")


def partial_sheet(ids, size=170):
    rows, labels = [], []
    for iid in ids:
        for v in "ABC":
            row = [img(f"{REF}/{iid}.png", size)]
            for m in ("cells:25", "cells:50", "cells:75", "boxes:50"):
                row.append(img(gen("main", "partial", f"{v}-cfg3", iid, 14, m) + ".png", size))
            rows.append(row)
            labels.append(f"{iid} {v} seg+depth+box")
    return grid(rows, labels, ["reference", "25% cells hidden", "50%", "75%", "50% boxes removed"], size, f"{OUT}/partial.jpg")


def baseline_sheet(ids, size=220):
    rows, labels = [], []
    for iid in ids:
        rows.append([img(f"{REF}/{iid}.png", size), img(gen("main", "baseline", "sana-cfg3", iid, 1) + ".png", size),
                     img(gen("main", "baseline", "sana-cfg4.5", iid, 1) + ".png", size), img(gen("main", "main", "A-cfg3", iid, 1) + ".png", size)])
        labels.append(str(iid))
    return grid(rows, labels, ["reference", "frozen Sana cfg3", "frozen Sana cfg4.5", "A (text only, cfg3)"], size, f"{OUT}/baseline.jpg")


if __name__ == "__main__":
    sp = json.load(open("results/transfer/coco/splits.json"))["splits"]
    sel = [57149, 230450, 460333, 29984, 222455, 193429, 189828, 492968, 581615, 125850]
    for i in sel:
        per_image_sheet(i)
        twig_sheet(i)
    interventions_sheet(sp["test"][:4])
    interventions_sg_sheet(sp["test"][:4])
    traj_sheet(sp["test"][:4])
    partial_sheet(sp["test"][:3])
    baseline_sheet(sp["test"][:4])
    print(sorted(os.listdir(OUT)))
