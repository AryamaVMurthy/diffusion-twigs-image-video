"""Re-score saved generations with eval suite v2 (plan R0.4) and validate the VLM judge (R0.3)."""
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter

from twigs.eval.manifest import fname, PILOT7
from twigs.eval.v2 import seg_v2, clip_iqa, Judge


def load_png(p):
    return torch.from_numpy(np.asarray(Image.open(p).convert("RGB")).copy()).permute(2, 0, 1)


def ref_m2f_maps(ev, ref_dir, out_dir, ids, device="cuda", bs=16):
    """Mask2Former on the ORIGINAL photos (same-segmenter reference), cached as uint8 512 maps."""
    os.makedirs(out_dir, exist_ok=True)
    todo = [i for i in ids if not os.path.exists(f"{out_dir}/{i}.npy")]
    for k in range(0, len(todo), bs):
        x = torch.stack([load_png(f"{ref_dir}/{i}.png") for i in todo[k:k + bs]]).to(device)
        lab = ev.seg_full(x)[:, 0].long()
        for i, l in zip(todo[k:k + bs], lab):
            l = l.clone()
            l[l < 0] = 255
            np.save(f"{out_dir}/{i}.npy", l.byte().cpu().numpy())


def corrupt(img, kind, rng):
    if kind == "shuffle":
        a = np.asarray(img)
        t = [a[y:y + 64, x:x + 64] for y in range(0, 512, 64) for x in range(0, 512, 64)]
        rng.shuffle(t)
        rows = [np.concatenate(t[r * 8:(r + 1) * 8], 1) for r in range(8)]
        return Image.fromarray(np.concatenate(rows, 0))
    if kind == "blur":
        return img.filter(ImageFilter.GaussianBlur(8))
    a = 255 - np.asarray(img).astype(np.int16)
    a = np.clip(a + rng.normal(0, 40, a.shape), 0, 255).astype(np.uint8)
    return Image.fromarray(a)


def validate_judge(judge, kid_dir, gen_paths, out_csv, n=300, seed=0):
    rng = np.random.default_rng(seed)
    real = sorted(os.listdir(kid_dir))[:n]
    imgs, labels = [], []
    for k, f in enumerate(real):
        im = Image.open(f"{kid_dir}/{f}").convert("RGB")
        imgs.append(im), labels.append("real")
        imgs.append(corrupt(im, ("shuffle", "blur", "invert")[k % 3], rng)), labels.append("corrupt_" + ("shuffle", "blur", "invert")[k % 3])
    for p in gen_paths[:n]:
        imgs.append(Image.open(p).convert("RGB")), labels.append("generated_A")
    res = judge.rate(imgs)
    df = pd.DataFrame(res)
    df["set"] = labels
    df.to_csv(out_csv, index=False)
    from twigs.eval.metrics import spearman  # noqa
    r = df[df.set == "real"]["vlm_legible"].dropna().to_numpy()
    c = df[df.set.str.startswith("corrupt")]["vlm_legible"].dropna().to_numpy()
    auroc = float(((r[:, None] > c[None, :]).mean() + 0.5 * (r[:, None] == c[None, :]).mean()))
    summ = df.groupby("set")[["vlm_legible", "vlm_artifacts", "vlm_nonexistent_objects", "vlm_raw_ok"]].mean().round(3)
    return auroc, summ


def rescore(runs, ref_dir, m2f_dir, val_meta, names, ids, out_csv, vlm_subsets=PILOT7, device="cuda", bs=16, judge=None, ev=None):
    """runs: list of (eval_dir, variant_filter). Scores group=='main' rows on `ids` and 'real' ceiling rows."""
    recs, arrays = [], {}
    caps = val_meta["captions"]
    idset = set(ids)
    for base, variants in runs:
        rows = [r for r in json.load(open(f"{base}/manifest.json"))["rows"]
                if r["image_id"] in idset and ((r["group"] == "main" and r["variant"] in variants) or
                                               (r["group"] == "ceiling" and "real" in variants))]
        for k in range(0, len(rows), bs):
            chunk = rows[k:k + bs]
            paths = [f"{ref_dir}/{r['image_id']}.png" if r["variant"] == "real" else f"{base}/gen/{fname(r)}.png" for r in chunk]
            img = torch.stack([load_png(p) for p in paths]).to(device)
            sf = ev.seg_full(img)
            iqa = clip_iqa(ev, img)
            want_vlm = [r["subset"] in vlm_subsets or r["variant"] == "real" for r in chunk]
            vlm = {}
            if judge is not None and any(want_vlm):
                sel = [i for i, w in enumerate(want_vlm) if w]
                for i, v in zip(sel, judge.rate([img[i] for i in sel])):
                    vlm[i] = v
            for i, r in enumerate(chunk):
                ref = np.load(f"{ref_dir}/{r['image_id']}.npz")
                gt = torch.from_numpy(ref["seg_cls512"].astype(np.int64)).to(device)
                m2f = torch.from_numpy(np.load(f"{m2f_dir}/{r['image_id']}.npy").astype(np.int64)).to(device)
                keep = torch.ones_like(gt, dtype=torch.bool)
                pred = sf[i, 0].long()
                o, arr = seg_v2(pred, gt, m2f, keep, sf[i, 1], caps[str(r["image_id"])][0], names)
                rec = dict(row=r["row"], eval=os.path.basename(base), variant=r["variant"], image_id=r["image_id"],
                           subset=r["subset"], iqa_quality=float(iqa[i, 0]), iqa_sharp=float(iqa[i, 1]),
                           iqa_natural=float(iqa[i, 2]), **o, **vlm.get(i, {}))
                recs.append(rec)
                key = f"{rec['eval']}:{r['row']}"
                arrays[key] = {k2: (a.int().cpu(), b.int().cpu()) for k2, (a, b) in arr.items()}
        print(f"[rescore_v2] {base} {variants}: {len(rows)} rows", flush=True)
    df = pd.DataFrame(recs)
    df.to_csv(out_csv, index=False)
    torch.save(arrays, out_csv.replace(".csv", "_arrays.pt"))
    return df
