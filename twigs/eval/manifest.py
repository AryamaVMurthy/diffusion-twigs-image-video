"""Frozen generation manifests (plan §7.2-7.3)."""
import hashlib
import json

from twigs.rng import hash64

ALL15 = list(range(1, 16))
PILOT7 = [1, 2, 4, 8, 3, 5, 15]                # text, seg, depth, box, T+S, T+D, all four
D5 = [15, 2, 4, 8, 3]                          # all four, S, D, B, T+S
PARTIAL_SUBSETS = [14, 2, 4, 8]                # seg+depth+box, singles
PARTIAL_MASKS = ["cells:25", "cells:50", "cells:75", "boxes:50"]


def row(image_id, subset, variant, group, cfg=1.0, solver="dpm2m", steps=20, feedback="on", mask="full",
        snap=False, score_all=False, kid=False):
    return dict(image_id=int(image_id), subset=int(subset), variant=variant, group=group, cfg=float(cfg), solver=solver,
                steps=int(steps), feedback=feedback, mask=mask, snap=bool(snap), score_all=bool(score_all), kid=bool(kid),
                seed=hash64(image_id, "noise"), mask_seed=hash64(image_id, mask))


def tag(r):
    t = r["variant"]
    if r["feedback"] != "on":
        t += f"-fb_{r['feedback']}"
    if r["solver"] != "dpm2m" or r["steps"] != 20:
        t += f"-{r['solver']}{r['steps']}"
    t += f"-cfg{r['cfg']:g}"
    return t


def fname(r):
    return f"{r['group']}/{tag(r)}/{r['image_id']}_s{r['subset']}_{r['mask'].replace(':', '')}"


def debug_rows(ids):
    rows = [row(i, s, v, "debug", cfg=3.0) for v in "ABC" for i in ids for s in ALL15]
    rows += [row(i, s, "C", "debug", cfg=3.0, solver="euler", steps=50) for i in ids for s in ALL15]
    return rows


def pilot_sweep_rows(ids):
    return [row(i, s, "A", "pilot_sweep", cfg=c) for c in (1.0, 2.0, 3.0, 4.5) for i in ids for s in PILOT7]


def pilot_rows(ids, cfg, solver_ids):
    rows = [row(i, s, v, "pilot", cfg=cfg) for v in "BC" for i in ids for s in PILOT7]
    rows += [row(i, s, v, "pilot", cfg=cfg, solver="euler") for v in "ABC" for i in solver_ids for s in PILOT7]
    return rows


def main_rows(test_ids, cfg, agree_ids, partial_ids, traj_ids, kid_ids):
    agree = set(agree_ids)
    rows = [row(i, s, v, "main", cfg=cfg, score_all=i in agree, kid=True) for v in "ABC" for i in test_ids for s in ALL15]
    rows += [row(i, 1, "sana", "baseline", cfg=c, kid=True) for c in sorted({4.5, cfg}) for i in test_ids]
    rows += [row(i, s, "C", "feedback", cfg=cfg, feedback=fb) for fb in ("off", "frozen", "shuffled") for i in test_ids for s in D5]
    rows += [row(i, 15, "C", "feedback", cfg=cfg, feedback="oracle") for i in test_ids[:20]]
    rows += [row(i, s, v, "partial", cfg=cfg, mask=m) for v in "ABC" for i in partial_ids for s in PARTIAL_SUBSETS for m in PARTIAL_MASKS]
    rows += [row(i, s, v, "traj", cfg=cfg, snap=True) for v in "BC" for i in traj_ids for s in (15, 3)]
    rows += [row(i, 15, "real", "ceiling", kid=True) for i in test_ids]
    rows += [row(i, 0, "kidref", "kidref", kid=True) for i in kid_ids]
    return rows


def followup_rows(test_ids, cfg, kid_ids):
    """Stop-gradient follow-up: A vs Bsg vs Csg on the frozen test split + Csg feedback interventions."""
    rows = [row(i, s, v, "main", cfg=cfg, kid=True) for v in ("A", "Bsg", "Csg") for i in test_ids for s in ALL15]
    rows += [row(i, s, "Csg", "feedback", cfg=cfg, feedback=fb) for fb in ("off", "shuffled") for i in test_ids for s in D5]
    rows += [row(i, 0, "kidref", "kidref", kid=True) for i in kid_ids]
    return rows


def compare_rows(ids, variants, subsets, cfg=3.0, mask="full"):
    """Generic matched comparison (autoresearch harness): same images, seeds and subsets for every variant."""
    return [row(i, s, v, "main", cfg=cfg, mask=mask) for v in variants for i in ids for s in subsets]


def finalize(rows):
    for k, r in enumerate(rows):
        r["row"] = k
    blob = json.dumps(rows, sort_keys=True).encode()
    return rows, hashlib.sha256(blob).hexdigest()


def shard(rows, n_shards, k):
    """Split by generation group so batches stay full; round-robin over groups of identical settings."""
    keys = {}
    for r in rows:
        keys.setdefault((r["variant"], r["feedback"], r["solver"], r["steps"], r["cfg"], r["mask"], r["snap"], r["subset"]), []).append(r)
    groups = sorted(keys.values(), key=len, reverse=True)
    loads = [0] * n_shards
    assign = [[] for _ in range(n_shards)]
    for g in groups:
        j = loads.index(min(loads))
        assign[j].extend(g)
        loads[j] += len(g) * (3 if g[0]["variant"] not in ("real", "kidref") else 1)
    return assign[k]
