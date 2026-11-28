"""Build report/tgen/<setting>/<id>/<variant>.jpg + report/tdata.json for the Part C twig viewer (test split, seed-1 ids)."""
import json
import os

import numpy as np
from PIL import Image

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
OUT = os.path.dirname(os.path.abspath(__file__))
IDS = [80932, 417043, 566282, 50006, 180383, 78565, 373315, 565877, 329041, 353027]
S = 384
SETTINGS = {
    "uncond": dict(sub=0, label="Unconditional (no inputs)", cols=[
        ("R5_main_uncond_test", "TB", "No loop", "base"),
        ("R5_main_uncond_test", "TB_samp_early_shuf", "Shuffled list (control)", "ctrl"),
        ("R5_main_uncond_test", "TB_samp_early", "Twig loop: sampled read", "twig"),
        ("R5_main_prec_test", "TB_top3", "Twig loop: top-3 presence", "twig")]),
    "depth": dict(sub=4, label="Depth only", cols=[
        ("R5_main_depth_test", "TB", "No loop", "base"),
        ("R5_main_depth_test", "TB_pres_shuf", "Shuffled list (control)", "ctrl"),
        ("R5_main_depth_test", "TB_seg", "Twig loop: seg twig", "twig"),
        ("R5_main_depth_test", "TB_pres_samp", "Twig loop: presence twig", "twig"),
        ("R5_main_depth_test", "TB_oracle", "Oracle list (ceiling)", "oracle")]),
}


def lists(run, sub):
    out = {}
    p = f"{REPO}/results/inspect/eval/{run}/loop_log.jsonl"
    for line in open(p):
        r = json.loads(line)
        if r["subset"] == sub:
            t = r["text"].replace("a photo containing: ", "").replace("a photo", "(empty)")
            out[(r["variant"], r["image_id"])] = t
    return out


data = {}
for key, cfg in SETTINGS.items():
    cols = []
    for run, var, lab, kind in cfg["cols"]:
        L = lists(run, cfg["sub"])
        cols.append(dict(v=var, label=lab, kind=kind,
                         lists={str(i): ("true classes of the real photo" if kind == "oracle" else L.get((var, i), ""))
                                for i in IDS if kind != "base"}))
        for i in IDS:
            src = f"{REPO}/results/inspect/eval/{run}/gen/main/{var}-cfg3/{i}_s{cfg['sub']}_full.png"
            d = f"{OUT}/tgen/{key}/{i}"
            os.makedirs(d, exist_ok=True)
            Image.open(src).convert("RGB").resize((S, S), Image.BICUBIC).save(f"{d}/{var}.jpg", quality=84)
    if cfg["sub"] & 4:
        for i in IDS:
            z = np.load(f"{REPO}/results/transfer/cache/ref512/{i}.npz")
            dep = (z["depth512"].astype(np.float32) * 255).astype(np.uint8)
            Image.fromarray(dep).convert("RGB").resize((S, S)).save(f"{OUT}/tgen/{key}/{i}/depth.jpg", quality=84)
    data[key] = dict(label=cfg["label"], ids=IDS, cols=cols, depth=bool(cfg["sub"] & 4))
json.dump(data, open(f"{OUT}/tdata.json", "w"))
print("ok", sum(len(f) for _, _, f in os.walk(f"{OUT}/tgen")))
