"""Frame-pair mining for the editing task (plan R3.2): one object moves, camera roughly static."""
import glob
import hashlib
import json
import os
import random

import numpy as np
from PIL import Image

LOW = 4                 # analysis downsample factor
MIN_SHIFT = 0.03        # centroid shift (fraction of crop side) counted as motion
MAX_IOU = 0.75          # or mask IoU below this
BG_MAE = 8.0 / 255      # static-camera threshold (outside dilated object masks)


def change_text(cat, dx, dy, scale, iou):
    parts = []
    if dx > 0.04:
        parts.append("moves to the right")
    elif dx < -0.04:
        parts.append("moves to the left")
    if dy < -0.04:
        parts.append("moves up")
    elif dy > 0.04:
        parts.append("moves down")
    if scale > 1.15:
        parts.append("comes closer to the camera")
    elif scale < 0.87:
        parts.append("moves away from the camera")
    if not parts:
        parts.append("changes its pose" if iou < MAX_IOU else "moves slightly")
    s = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
    return f"the {cat.replace('_', ' ')} {s}"


def _load_ann(p):
    return np.asarray(Image.open(p))  # palette png -> instance ids


def _stats(m):
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return None
    return dict(area=len(xs), cx=xs.mean(), cy=ys.mean(), x1=xs.min(), y1=ys.min(), x2=xs.max() + 1, y2=ys.max() + 1)


def mine_video(vid_dir, ann_dir, objects, max_pairs=6, seed=0, deltas=(1, 2, 3, 4)):
    """objects: {oid(str): category}. Returns list of pair dicts (coordinates in full-res pixels)."""
    frames = sorted(f[:-4] for f in os.listdir(ann_dir) if f.endswith(".png"))
    if len(frames) < 2:
        return []
    anns = {f: _load_ann(f"{ann_dir}/{f}.png")[::LOW, ::LOW] for f in frames}
    grays = {}
    rng = random.Random(f"{seed}{vid_dir}")
    H, W = next(iter(anns.values())).shape
    S = min(H, W)
    out = []
    for oid, cat in objects.items():
        oid_i = int(oid)
        cands = []
        for i, f in enumerate(frames):
            for d in deltas:
                if i + d >= len(frames):
                    continue
                g = frames[i + d]
                a, b = anns[f] == oid_i, anns[g] == oid_i
                sa, sb = _stats(a), _stats(b)
                if sa is None or sb is None:
                    continue
                inter = (a & b).sum()
                iou = inter / max(1, (a | b).sum())
                dx, dy = (sb["cx"] - sa["cx"]) / S, (sb["cy"] - sa["cy"]) / S
                if iou > MAX_IOU and (dx * dx + dy * dy) ** 0.5 < MIN_SHIFT:
                    continue
                ux1, uy1 = min(sa["x1"], sb["x1"]), min(sa["y1"], sb["y1"])
                ux2, uy2 = max(sa["x2"], sb["x2"]), max(sa["y2"], sb["y2"])
                if ux2 - ux1 > S or uy2 - uy1 > S:
                    continue
                cx, cy = (ux1 + ux2) / 2, (uy1 + uy2) / 2
                x0 = int(np.clip(cx - S / 2, 0, W - S))
                y0 = int(np.clip(cy - S / 2, 0, H - S))
                fa, fb = sa["area"] / (S * S), sb["area"] / (S * S)
                if not (0.015 <= fa <= 0.6 and 0.015 <= fb <= 0.6):
                    continue
                cands.append((f, g, d, float(iou), float(dx), float(dy), float((fb / fa) ** 0.5), x0, y0))
        rng.shuffle(cands)
        kept = 0
        for f, g, d, iou, dx, dy, sc, x0, y0 in cands:
            if kept >= max_pairs:
                break
            for fr in (f, g):
                if fr not in grays:
                    im = Image.open(f"{vid_dir}/{fr}.jpg").convert("L")
                    grays[fr] = np.asarray(im.resize((W, H), Image.BILINEAR), dtype=np.float32) / 255
            objm = (anns[f] > 0) | (anns[g] > 0)
            objm = np.pad(objm, 3, mode="edge")
            dil = np.zeros_like(objm[3:-3, 3:-3])
            for yy in range(7):
                for xx in range(7):
                    dil |= objm[yy:yy + H, xx:xx + W]
            sl = (slice(y0, y0 + S), slice(x0, x0 + S))
            bg = ~dil[sl]
            if bg.mean() < 0.3:
                continue
            mae = np.abs(grays[f][sl] - grays[g][sl])[bg].mean()
            if mae > BG_MAE:
                continue
            out.append(dict(vid=os.path.basename(vid_dir), oid=oid_i, cat=cat, src=f, tgt=g, delta=d, iou=iou, dx=dx, dy=dy,
                            scale=sc, crop=[x0 * LOW, y0 * LOW, S * LOW], bg_mae=float(mae), text=change_text(cat, dx, dy, sc, iou)))
            kept += 1
    return out


def split_of(vid, n_test_mod=17):
    return "test" if int(hashlib.sha256(vid.encode()).hexdigest(), 16) % n_test_mod == 0 else "train"


def mine_ytvos(root, workers=16):
    from multiprocessing import Pool
    meta_p = glob.glob(f"{root}/**/meta.json", recursive=True)
    meta_p = [p for p in meta_p if "train" in p][0]
    base = os.path.dirname(meta_p)
    meta = json.load(open(meta_p))["videos"]
    jobs = [(f"{base}/JPEGImages/{v}", f"{base}/Annotations/{v}", {o: d["category"] for o, d in m["objects"].items()})
            for v, m in meta.items() if os.path.isdir(f"{base}/Annotations/{v}")]
    with Pool(workers) as p:
        res = p.starmap(mine_video, jobs, chunksize=8)
    pairs = [x for r in res for x in r]
    for x in pairs:
        x["split"] = split_of(x["vid"])
        x["src_path"] = f"{base}/JPEGImages/{x['vid']}/{x['src']}.jpg"
        x["tgt_path"] = f"{base}/JPEGImages/{x['vid']}/{x['tgt']}.jpg"
        x["ann_src"] = f"{base}/Annotations/{x['vid']}/{x['src']}.png"
        x["ann_tgt"] = f"{base}/Annotations/{x['vid']}/{x['tgt']}.png"
        x["dataset"] = "ytvos"
    return pairs


def mine_davis(root, workers=16, max_pairs=10):
    from multiprocessing import Pool
    base = f"{root}/DAVIS"
    vids = open(f"{base}/ImageSets/2017/val.txt").read().split()
    jobs = []
    for v in vids:
        ids = set()
        for p in sorted(glob.glob(f"{base}/Annotations/480p/{v}/*.png"))[:1]:
            ids = set(np.unique(_load_ann(p)).tolist()) - {0}
        jobs.append((f"{base}/JPEGImages/480p/{v}", f"{base}/Annotations/480p/{v}", {str(i): "object" for i in ids}, max_pairs, 0, (2, 4, 6)))
    with Pool(workers) as p:
        res = p.starmap(mine_video, jobs)
    pairs = [x for r in res for x in r]
    for x in pairs:
        x.update(split="davis", dataset="davis",
                 src_path=f"{base}/JPEGImages/480p/{x['vid']}/{x['src']}.jpg", tgt_path=f"{base}/JPEGImages/480p/{x['vid']}/{x['tgt']}.jpg",
                 ann_src=f"{base}/Annotations/480p/{x['vid']}/{x['src']}.png", ann_tgt=f"{base}/Annotations/480p/{x['vid']}/{x['tgt']}.png")
    return pairs
