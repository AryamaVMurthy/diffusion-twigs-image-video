"""COCO 2017 acquisition, category maps and split selection (plan Phase 2)."""
import json
import os
import random
import subprocess
import time
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from twigs.data.geometry import crop_params, transform_boxes

ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
PAN_URL = "http://images.cocodataset.org/annotations/panoptic_annotations_trainval2017.zip"
IMG_URL = "http://images.cocodataset.org/{split}/{file}"


def _fetch(url, dst, tries=5):
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return dst
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    for k in range(tries):
        try:
            tmp = dst + ".part"
            urllib.request.urlretrieve(url, tmp)
            os.replace(tmp, dst)
            return dst
        except Exception:
            time.sleep(2 * (k + 1))
    raise RuntimeError(f"failed: {url}")


def download_annotations(root):
    z = os.path.join(root, "zips")
    os.makedirs(z, exist_ok=True)
    ann = os.path.join(root, "annotations")
    if not os.path.exists(os.path.join(ann, "instances_val2017.json")):
        subprocess.run(["wget", "-q", "-c", "-O", f"{z}/ann.zip", ANN_URL], check=True)
        subprocess.run(["unzip", "-q", "-o", f"{z}/ann.zip", "annotations/captions_*", "annotations/instances_*", "-d", root], check=True)
    if not os.path.exists(os.path.join(ann, "panoptic_val2017.json")):
        subprocess.run(["wget", "-q", "-c", "-O", f"{z}/pan.zip", PAN_URL], check=True)
        subprocess.run(["unzip", "-q", "-o", f"{z}/pan.zip", "-d", root], check=True)


def category_maps(pan_json, inst_json):
    pcats = sorted(pan_json["categories"], key=lambda c: c["id"])
    icats = sorted(inst_json["categories"], key=lambda c: c["id"])
    assert len(pcats) == 133 and len(icats) == 80
    return ({c["id"]: i for i, c in enumerate(pcats)}, [c["name"] for c in pcats],
            {c["id"]: i for i, c in enumerate(icats)}, [c["name"] for c in icats])


def build_records(root, split):
    a = os.path.join(root, "annotations")
    pan = json.load(open(f"{a}/panoptic_{split}.json"))
    inst = json.load(open(f"{a}/instances_{split}.json"))
    caps = json.load(open(f"{a}/captions_{split}.json"))
    pmap, pnames, imap, inames = category_maps(pan, inst)
    capd = defaultdict(list)
    for c in sorted(caps["annotations"], key=lambda c: c["id"]):
        capd[c["image_id"]].append(c["caption"].strip())
    boxd = defaultdict(list)
    for o in inst["annotations"]:
        if not o["iscrowd"]:
            boxd[o["image_id"]].append([*o["bbox"], imap[o["category_id"]]])
    pand = {p["image_id"]: p for p in pan["annotations"]}
    recs = []
    for im in inst["images"]:
        iid = im["id"]
        recs.append(dict(id=iid, file=im["file_name"], W=im["width"], H=im["height"], captions=capd.get(iid, []),
                         boxes=boxd.get(iid, []),
                         pan_file=pand[iid]["file_name"] if iid in pand else None,
                         segments={str(s["id"]): pmap[s["category_id"]] for s in pand[iid]["segments_info"]} if iid in pand else {}))
    del inst, pan, caps
    return recs, pnames, inames


def eligible(r, min_side=400):
    if min(r["W"], r["H"]) < min_side or len(r["captions"]) < 5 or r["pan_file"] is None or not r["boxes"]:
        return False
    c = crop_params(r["W"], r["H"])
    _, keep = transform_boxes(np.array([b[:4] for b in r["boxes"]]), c)
    return bool(keep.any())


def select(recs, n, seed, exclude=(), predicate=eligible):
    pool = sorted([r for r in recs if r["id"] not in exclude and predicate(r)], key=lambda r: r["id"])
    rnd = random.Random(seed)
    rnd.shuffle(pool)
    assert len(pool) >= n, (len(pool), n)
    return pool[:n]


def download_images(recs, split, root, workers=64):
    def one(r):
        _fetch(IMG_URL.format(split=split, file=r["file"]), os.path.join(root, "images", split, r["file"]))
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, recs))


def extract_panoptic(recs, split, root):
    zp = os.path.join(root, "annotations", f"panoptic_{split}.zip")
    out = os.path.join(root, "panoptic", split)
    os.makedirs(out, exist_ok=True)
    want = {f"panoptic_{split}/{r['pan_file']}" for r in recs}
    with zipfile.ZipFile(zp) as z:
        for name in z.namelist():
            if name in want and not os.path.exists(os.path.join(out, os.path.basename(name))):
                with z.open(name) as src, open(os.path.join(out, os.path.basename(name)), "wb") as dst:
                    dst.write(src.read())


def prepare(root, n_train, n_val, n_kid, seed=0):
    download_annotations(root)
    tr, pnames, inames = build_records(root, "train2017")
    train = select(tr, n_train, seed)
    del tr
    va, _, _ = build_records(root, "val2017")
    val = select(va, n_val, seed)
    kid = select(va, n_kid, seed + 1, exclude={r["id"] for r in val}, predicate=lambda r: min(r["W"], r["H"]) >= 400)
    ids_val = [r["id"] for r in val]
    splits = dict(debug=ids_val[:10], pilot=ids_val[10:60], test=ids_val[60:260], reserve=ids_val[260:])
    assert not ({r["id"] for r in train} & {r["id"] for r in val + kid})
    assert not ({r["id"] for r in val} & {r["id"] for r in kid})
    for name, recs in (("train", train), ("val", val), ("kid", kid)):
        json.dump(recs, open(os.path.join(root, f"meta_{name}.json"), "w"))
    json.dump(dict(splits=splits, seg_names=pnames, box_names=inames), open(os.path.join(root, "splits.json"), "w"))
    download_images(train, "train2017", root)
    download_images(val + kid, "val2017", root)
    extract_panoptic(train, "train2017", root)
    extract_panoptic(val, "val2017", root)
    return {k: len(v) for k, v in (("train", train), ("val", val), ("kid", kid))}
