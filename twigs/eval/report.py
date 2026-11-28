"""Aggregate shard scores into tables, paired-bootstrap CIs, plots, contact sheets and a preference page."""
import ast
import base64
import glob
import io
import json
import os
import random

import numpy as np
import pandas as pd
import torch

from twigs.constants import N_SEG
from twigs.data.masking import subset_name
from twigs.eval.bootstrap import paired_bootstrap, mean_stat, ratio_stat, miou_stat
from twigs.eval.manifest import fname, tag
from twigs.eval.metrics import kid, ap50

MOD_BIT = {"text": 0, "seg": 1, "depth": 2, "box": 3}
# name, modality, kind, higher_is_better
METRICS = [("clip", "text", "mean", True), ("miou", "seg", "miou", True), ("seg_pix_acc", "seg", "mean", True),
           ("depth_rmse", "depth", "mean", False), ("depth_spearman", "depth", "mean", True),
           ("depth_rmse16", "depth", "mean", False), ("depth_spearman16", "depth", "mean", True),
           ("box_recall", "box", "ratio", True), ("box_match_iou", "box", "ratio", True)]
HEADLINE = ["clip", "miou", "depth_spearman", "box_recall"]


class Data:
    def __init__(self, base):
        man = json.load(open(f"{base}/manifest.json"))
        self.rows = pd.DataFrame(man["rows"]).set_index("row")
        recs = [pd.read_csv(f) for f in sorted(glob.glob(f"{base}/scores/shard_*.csv"))]
        self.rec = pd.concat(recs, ignore_index=True)
        self.inter, self.union, self.inc, self.dets = {}, {}, {}, {}
        for f in sorted(glob.glob(f"{base}/scores/shard_*_arrays.pt")):
            a = torch.load(f, weights_only=True)
            for k, v in a.get("inter", {}).items():
                self.inter[ast.literal_eval(k)] = v.numpy()
            for k, v in a.get("union", {}).items():
                self.union[ast.literal_eval(k)] = v.numpy()
            for k, v in a.get("inc", {}).items():
                self.inc[int(k)] = v.float().numpy()
            for k, v in a.get("dets", {}).items():
                self.dets[int(k)] = v
        r = self.rows.reset_index()
        self.df = self.rec.merge(r, on="row", how="left")
        self.df["final"] = self.df["step"].isna() | (self.df["step"] == self.df["steps"])
        self.df["tag"] = [tag(x) for x in self.df[list(r.columns)].to_dict("records")]

    def cell(self, **sel):
        d = self.df[self.df["final"]]
        for k, v in sel.items():
            d = d[d[k] == v]
        return d

    def vectors(self, d, ids, metric, step=None):
        """Per-image data aligned to ids for one cell."""
        d = d.drop_duplicates("image_id").set_index("image_id").reindex(ids)
        if metric == "miou":
            st = d["steps"] if step is None else pd.Series(step, index=d.index)
            I = np.stack([self.inter.get((int(r), int(s)), np.full(N_SEG, np.nan)) if pd.notna(r) else np.full(N_SEG, np.nan)
                          for r, s in zip(d["row"], st.fillna(20))])
            U = np.stack([self.union.get((int(r), int(s)), np.full(N_SEG, np.nan)) if pd.notna(r) else np.full(N_SEG, np.nan)
                          for r, s in zip(d["row"], st.fillna(20))])
            ok = ~np.isnan(I).any(1)
            return (np.nan_to_num(I) * ok[:, None], np.nan_to_num(U) * ok[:, None]), ok
        if metric == "box_recall":
            num, den = d.get("box_matched"), d.get("box_n")
        elif metric == "box_match_iou":
            num, den = d.get("box_iou_sum"), d.get("box_matched")
        else:
            v = d[metric].to_numpy(float) if metric in d else np.full(len(ids), np.nan)
            return v, np.isfinite(v)
        if num is None:
            return (np.zeros(len(ids)), np.zeros(len(ids))), np.zeros(len(ids), bool)
        num, den = num.to_numpy(float), den.to_numpy(float)
        ok = np.isfinite(num) & np.isfinite(den)
        return (np.nan_to_num(num), np.nan_to_num(den)), ok


STAT = {"mean": mean_stat, "ratio": ratio_stat, "miou": miou_stat}


def _boot(kind, a, b=None, n=None, seed=0):
    return paired_bootstrap(STAT[kind], a, b, n_ids=n, seed=seed)


def _restrict(kind, v, ok):
    if kind == "mean":
        return np.where(ok, v, np.nan)
    return v


def cell_table(D, group, variants, subsets, ids, cfg=None, extra=None):
    """Long table: group, subset, variant, metric, supplied, value, lo, hi, n."""
    out = []
    for s in subsets:
        for v in variants:
            sel = dict(group=group, subset=s, variant=v, **(extra or {}))
            if cfg is not None:
                sel["cfg"] = cfg
            d = D.cell(**sel)
            if d.empty:
                continue
            for name, mod, kind, _ in METRICS:
                sup = bool((s >> MOD_BIT[mod]) & 1)
                dd = d if sup else d[d["score_all"]]
                ii = ids if sup else [i for i in ids if i in set(dd["image_id"])]
                if dd.empty or not ii:
                    continue
                vec, ok = D.vectors(dd, ii, name)
                if not ok.any():
                    continue
                val, lo, hi = _boot(kind, _restrict(kind, vec, ok), n=len(ii))
                out.append(dict(group=group, subset=s, subset_name=subset_name(s), variant=v, metric=name,
                                supplied=sup, value=val, lo=lo, hi=hi, n=int(ok.sum())))
    return pd.DataFrame(out)


def diff_table(D, group, pairs, subsets, ids, common=None):
    """Paired differences a-b per subset; `common` adds selectors (e.g. solver) to both cells."""
    out = []
    for s in subsets:
        for a, b in pairs:
            da = D.cell(group=group, subset=s, variant=a, **(common or {}))
            db = D.cell(group=group, subset=s, variant=b, **(common or {}))
            if da.empty or db.empty:
                continue
            for name, mod, kind, hib in METRICS:
                if not (s >> MOD_BIT[mod]) & 1:
                    continue
                va, oka = D.vectors(da, ids, name)
                vb, okb = D.vectors(db, ids, name)
                ok = oka & okb
                if not ok.any():
                    continue
                if kind == "mean":
                    va, vb = np.where(ok, va, np.nan), np.where(ok, vb, np.nan)
                else:
                    va = tuple(x * (ok[:, None] if x.ndim == 2 else ok) for x in va)
                    vb = tuple(x * (ok[:, None] if x.ndim == 2 else ok) for x in vb)
                d, lo, hi = _boot(kind, va, vb, n=len(ids))
                out.append(dict(group=group, subset=s, subset_name=subset_name(s), comparison=f"{a}-{b}", metric=name,
                                diff=d, lo=lo, hi=hi, better=(d > 0) == hib, significant=(lo > 0) or (hi < 0)))
    return pd.DataFrame(out)


def modality_summary(D, group, variants, ids, pairs):
    """Per modality: average each image over the subsets that supply it, then bootstrap (plan §7.5)."""
    out, diffs = [], []
    for name, mod, kind, hib in METRICS:
        subs = [s for s in range(1, 16) if (s >> MOD_BIT[mod]) & 1]
        per_v = {}
        for v in variants:
            vecs = []
            for s in subs:
                d = D.cell(group=group, subset=s, variant=v)
                if d.empty:
                    continue
                vecs.append(D.vectors(d, ids, name))
            if not vecs:
                continue
            if kind == "mean":
                arr = np.stack([np.where(ok, x, np.nan) for x, ok in vecs])
                with np.errstate(all="ignore"):
                    agg = np.nanmean(arr, 0)
            else:
                agg = tuple(sum(x[k] for x, _ in vecs) for k in range(2))
            per_v[v] = agg
            val, lo, hi = _boot(kind, agg, n=len(ids))
            out.append(dict(metric=name, modality=mod, variant=v, value=val, lo=lo, hi=hi, n_subsets=len(subs)))
        for a, b in pairs:
            if a in per_v and b in per_v:
                d, lo, hi = _boot(kind, per_v[a], per_v[b], n=len(ids))
                diffs.append(dict(metric=name, modality=mod, comparison=f"{a}-{b}", diff=d, lo=lo, hi=hi,
                                  better=(d > 0) == hib, significant=(lo > 0) or (hi < 0)))
    return pd.DataFrame(out), pd.DataFrame(diffs)


def choose_cfg(D, ids):
    """Pilot sweep on A only: mean rank over (subset, supplied headline metric); ties -> lower s."""
    rows = []
    for c in sorted(D.df[D.df.group == "pilot_sweep"]["cfg"].unique()):
        tc = cell_table(D, "pilot_sweep", ["A"], sorted(D.df["subset"].unique()), ids, cfg=c)
        tc["cfg"] = c
        rows.append(tc)
    t = pd.concat(rows)
    t = t[t.supplied & t.metric.isin(HEADLINE)]
    hib = {m: h for m, _, _, h in METRICS}
    t["score"] = [v if hib[m] else -v for v, m in zip(t.value, t.metric)]
    t["rank"] = t.groupby(["subset", "metric"])["score"].rank(ascending=False)
    mr = t.groupby("cfg")["rank"].mean().sort_index()
    best = float(mr.idxmin())
    return best, mr.to_dict(), t


def kid_table(D):
    ref = np.stack([D.inc[r] for r in D.cell(variant="kidref")["row"] if r in D.inc]) if len(D.inc) else None
    out = []
    if ref is None or not len(ref):
        return pd.DataFrame()
    for (g, t), d in D.df[D.df["kid"] & D.df["final"] & (D.df.variant != "kidref")].groupby(["group", "tag"]):
        f = np.stack([D.inc[r] for r in d["row"] if r in D.inc])
        if len(f) < 10:
            continue
        m, s = kid(f, ref, subsets=50, subset_size=min(1000, len(f), len(ref)))
        out.append(dict(group=g, tag=t, kid=m, kid_std=s, n=len(f)))
    return pd.DataFrame(out)


def ap_table(D, group="main"):
    out = []
    for v, d in D.cell(group=group).groupby("variant"):
        dets, gts = [], []
        for r in d["row"]:
            if r in D.dets:
                pb, ps, pl, gb, gc = D.dets[r]
                dets.append((pb, ps, pl))
                gts.append((gb, gc))
        if dets:
            out.append(dict(variant=v, ap50=ap50(dets, gts, 80), n=len(dets)))
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------------------- figures
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


COL = {"A": "#7f7f7f", "B": "#1f77b4", "C": "#d62728", "sana": "#2ca02c"}


def plot_cells(t, out, title):
    plt = _plt()
    t = t[t.supplied]
    mets = [m for m in HEADLINE + ["depth_rmse"] if m in set(t.metric)]
    fig, axes = plt.subplots(len(mets), 1, figsize=(14, 3.2 * len(mets)))
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, mets):
        tm = t[t.metric == m]
        subs = sorted(tm.subset.unique())
        vs = [v for v in ["A", "B", "C"] if v in set(tm.variant)]
        w = 0.8 / max(1, len(vs))
        for j, v in enumerate(vs):
            tv = tm[tm.variant == v].set_index("subset").reindex(subs)
            x = np.arange(len(subs)) + j * w
            ax.bar(x, tv.value, w, color=COL.get(v), label=v,
                   yerr=[tv.value - tv.lo, tv.hi - tv.value], capsize=2)
        ax.set_xticks(np.arange(len(subs)) + 0.4 - w / 2)
        ax.set_xticklabels([subset_name(s) for s in subs], rotation=30, ha="right", fontsize=8)
        ax.set_title(m)
        ax.legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def plot_traj(D, ids, out):
    plt = _plt()
    d = D.df[D.df.group == "traj"]
    if d.empty:
        return None
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.5))
    res = []
    for ax, (m, kind) in zip(axes, [("clip", "mean"), ("miou", "miou"), ("depth_spearman", "mean"), ("box_recall", "ratio")]):
        for v in ("B", "C"):
            xs, ys = [], []
            for st in (5, 10, 15, 20):
                dd = d[(d.variant == v) & (d.subset == 15) & (d.step == st)]
                if dd.empty:
                    continue
                vec, ok = D.vectors(dd, ids, m, step=st)
                val = STAT[kind](_restrict(kind, vec, ok), np.arange(len(ids)))
                xs.append(st), ys.append(val)
                res.append(dict(variant=v, step=st, metric=m, value=val))
            ax.plot(xs, ys, "o-", color=COL[v], label=v)
        ax.set_title(f"{m} (all four)")
        ax.set_xlabel("step (of 20)")
        ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return pd.DataFrame(res)


def _png(path, size=256):
    from PIL import Image
    im = Image.open(path).convert("RGB").resize((size, size), Image.BICUBIC)
    return im


def _cond_panel(ref, subset, size=256):
    import numpy as np
    from PIL import Image, ImageDraw
    pal = np.random.default_rng(0).integers(40, 255, (256, 3)).astype(np.uint8)
    canvas = np.zeros((512, 512, 3), np.uint8)
    if subset & 4:
        dpt = (ref["depth512"].astype(np.float32) * 255).astype(np.uint8)
        canvas = np.stack([dpt] * 3, -1)
    if subset & 2:
        seg = pal[ref["seg_cls512"]]
        seg[ref["seg_cls512"] == 255] = 0
        canvas = (0.4 * canvas + 0.6 * seg).astype(np.uint8)
    im = Image.fromarray(canvas)
    if subset & 8:
        d = ImageDraw.Draw(im)
        for x1, y1, x2, y2 in ref["boxes"].tolist():
            d.rectangle([x1, y1, x2, y2], outline=(255, 40, 40), width=4)
    return im.resize((size, size))


def contact_sheet(D, base, ref_dir, ids, subsets, out, variants=("A", "B", "C"), group="main", size=256):
    from PIL import Image, ImageDraw
    cols = 2 + len(variants)
    tiles = []
    for iid in ids:
        ref = dict(np.load(f"{ref_dir}/{iid}.npz"))
        for s in subsets:
            row_imgs = [_png(f"{ref_dir}/{iid}.png", size), _cond_panel(ref, s, size)]
            for v in variants:
                d = D.cell(group=group, subset=s, variant=v, image_id=iid)
                if d.empty:
                    row_imgs.append(Image.new("RGB", (size, size)))
                    continue
                r = D.rows.loc[int(d.iloc[0]["row"])].to_dict()
                r["row"] = int(d.iloc[0]["row"])
                row_imgs.append(_png(f"{base}/gen/{fname(r)}.png", size))
            strip = Image.new("RGB", (cols * size, size + 18), "white")
            for k, im in enumerate(row_imgs):
                strip.paste(im, (k * size, 18))
            ImageDraw.Draw(strip).text((4, 3), f"id {iid} | {subset_name(s)} | ref, conds, " + ", ".join(variants), fill=(0, 0, 0))
            tiles.append(strip)
    sheet = Image.new("RGB", (cols * size, len(tiles) * (size + 18)), "white")
    for k, t in enumerate(tiles):
        sheet.paste(t, (0, k * (size + 18)))
    sheet.save(out, quality=85)


def preference_page(D, base, ref_dir, ids, out_html, out_key, n=40, seed=0):
    rnd = random.Random(seed)
    pairs = []
    cand = [(i, s) for i in ids for s in (15, 3, 2, 8)]
    rnd.shuffle(cand)
    for iid, s in cand[:n]:
        imgs = {}
        for v in ("B", "C"):
            d = D.cell(group="main", subset=s, variant=v, image_id=iid)
            if d.empty:
                break
            r = D.rows.loc[int(d.iloc[0]["row"])].to_dict()
            buf = io.BytesIO()
            _png(f"{base}/gen/{fname(r)}.png", 384).save(buf, format="JPEG", quality=85)
            imgs[v] = base64.b64encode(buf.getvalue()).decode()
        if len(imgs) < 2:
            continue
        ref = dict(np.load(f"{ref_dir}/{iid}.npz"))
        buf = io.BytesIO()
        _cond_panel(ref, s, 256).save(buf, format="JPEG", quality=85)
        left = rnd.random() < 0.5
        pairs.append(dict(id=iid, subset=s, cond=base64.b64encode(buf.getvalue()).decode(),
                          L=imgs["B"] if left else imgs["C"], R=imgs["C"] if left else imgs["B"],
                          key="B|C" if left else "C|B", name=subset_name(s)))
    json.dump([dict(id=p["id"], subset=p["subset"], left_right=p["key"]) for p in pairs], open(out_key, "w"), indent=1)
    items = "".join(
        f"""<div class=item data-i="{k}"><p>#{k + 1} · conditions: {p['name']}</p><img class=c src="data:image/jpeg;base64,{p['cond']}">
<img src="data:image/jpeg;base64,{p['L']}"><img src="data:image/jpeg;base64,{p['R']}">
<div><button onclick="pick({k},'L')">Left better</button><button onclick="pick({k},'T')">Tie</button><button onclick="pick({k},'R')">Right better</button></div></div>"""
        for k, p in enumerate(pairs))
    html = f"""<!doctype html><html><head><meta charset=utf-8><title>Blind preference</title>
<style>body{{font-family:sans-serif;margin:16px}}.item{{margin:18px 0;padding:8px;border:1px solid #ccc}}img{{width:31%;margin:0.5%}}.c{{opacity:.9}}button{{margin:4px}}.done{{background:#e8f5e9}}</style></head>
<body><h2>Blind pairwise preference: realism + adherence to the shown conditions</h2>
<p>Each row: supplied conditions (depth=gray, seg=colors, boxes=red), then two generated images in random order.</p>
{items}<button onclick="dl()">Download choices CSV</button>
<script>const ch={{}};function pick(i,v){{ch[i]=v;document.querySelector('[data-i="'+i+'"]').classList.add('done')}}
function dl(){{let s='item,choice\\n';for(const k in ch)s+=k+','+ch[k]+'\\n';const a=document.createElement('a');a.href='data:text/csv,'+encodeURIComponent(s);a.download='choices.csv';a.click()}}</script></body></html>"""
    open(out_html, "w").write(html)
    return len(pairs)


# ------------------------------------------------------------------------------------------- main
def build_report(base, splits_path, ref_dir):
    sp = json.load(open(splits_path))["splits"]
    D = Data(base)
    rep = f"{base}/report"
    os.makedirs(rep, exist_ok=True)
    kind = json.load(open(f"{base}/manifest.json"))["kind"]
    summary = {"kind": kind, "n_records": len(D.df)}
    D.df.to_csv(f"{rep}/per_image.csv", index=False)
    if kind == "pilot_sweep":
        best, mr, t = choose_cfg(D, sp["pilot"])
        t.to_csv(f"{rep}/cfg_sweep.csv", index=False)
        summary.update(best_cfg=best, mean_rank=mr)
    elif kind == "debug":
        ids = sp["debug"]
        t = cell_table(D, "debug", ["A", "B", "C"], list(range(1, 16)), ids)
        t.to_csv(f"{rep}/cells.csv", index=False)
        e = cell_table(D, "debug", ["C"], list(range(1, 16)), ids, extra={"solver": "euler"})
        e.to_csv(f"{rep}/cells_euler50.csv", index=False)
        contact_sheet(D, base, ref_dir, ids[:6], [15, 3, 2, 8], f"{rep}/contact_debug.jpg", group="debug")
        summary["mean_sec_per_img"] = float(D.df["sec_per_img"].replace(0, np.nan).mean())
    elif kind == "pilot":
        ids = sp["pilot"]
        cfg = json.load(open(f"{base}/manifest.json"))["cfg"]
        t = cell_table(D, "pilot", ["B", "C"], sorted(D.df.subset.unique()), ids, extra={"solver": "dpm2m"})
        t.to_csv(f"{rep}/cells_dpm.csv", index=False)
        te = cell_table(D, "pilot", ["A", "B", "C"], sorted(D.df.subset.unique()), ids[:25], extra={"solver": "euler"})
        te.to_csv(f"{rep}/cells_euler.csv", index=False)
        dd = diff_table(D, "pilot", [("C", "B")], sorted(D.df.subset.unique()), ids, common={"solver": "dpm2m"})
        dd.to_csv(f"{rep}/diff_dpm.csv", index=False)
        de = diff_table(D, "pilot", [("C", "B"), ("B", "A")], sorted(D.df.subset.unique()), ids[:25],
                        common={"solver": "euler"})
        de.to_csv(f"{rep}/diff_euler.csv", index=False)
        summary["cfg"] = cfg
    elif kind == "main":
        ids = sp["test"]
        subs = list(range(1, 16))
        t = cell_table(D, "main", ["A", "B", "C"], subs, ids)
        t.to_csv(f"{rep}/cells_main.csv", index=False)
        plot_cells(t, f"{rep}/main_by_subset.png", "Main: supplied-condition metrics by subset (95% CI)")
        dd = diff_table(D, "main", [("C", "B"), ("B", "A"), ("C", "A")], subs, ids)
        dd.to_csv(f"{rep}/diffs_main.csv", index=False)
        ms, md = modality_summary(D, "main", ["A", "B", "C"], ids, [("C", "B"), ("B", "A"), ("C", "A")])
        ms.to_csv(f"{rep}/modality_summary.csv", index=False)
        md.to_csv(f"{rep}/modality_diffs.csv", index=False)
        # unprovided agreement (score_all subset)
        agree_ids = sorted(set(D.df[D.df.score_all & (D.df.group == "main")]["image_id"]))
        ua = t[~t.supplied]
        ua.to_csv(f"{rep}/unprovided_agreement.csv", index=False)
        # baseline: frozen Sana text-only vs A/B/C text-only
        bt = []
        for c in sorted(D.df[D.df.group == "baseline"]["cfg"].unique()):
            x = cell_table(D, "baseline", ["sana"], [1], ids, cfg=c)
            x["cfg"] = c
            bt.append(x)
        pd.concat(bt + [t[t.subset == 1]]).to_csv(f"{rep}/baseline_text_only.csv", index=False)
        # feedback interventions vs C-on (inference interventions; same weights)
        rows = []
        for f in ("off", "frozen", "shuffled", "oracle"):
            for s in ([15, 2, 4, 8, 3] if f != "oracle" else [15]):
                da = D.cell(group="main", subset=s, variant="C")
                db = D.cell(group="feedback", subset=s, variant="C", feedback=f)
                if db.empty:
                    continue
                sub_ids = sorted(set(db.image_id))
                for name, mod, kind_, hib in METRICS:
                    if not (s >> MOD_BIT[mod]) & 1:
                        continue
                    va, oka = D.vectors(da, sub_ids, name)
                    vb, okb = D.vectors(db, sub_ids, name)
                    ok = oka & okb
                    if not ok.any():
                        continue
                    if kind_ == "mean":
                        va, vb = np.where(ok, va, np.nan), np.where(ok, vb, np.nan)
                    d, lo, hi = _boot(kind_, va, vb, n=len(sub_ids))
                    rows.append(dict(intervention=f, subset=s, subset_name=subset_name(s), metric=name,
                                     on_minus_intervention=d, lo=lo, hi=hi, significant=(lo > 0) or (hi < 0),
                                     feedback_helps=(d > 0) == hib))
        pd.DataFrame(rows).to_csv(f"{rep}/feedback_interventions.csv", index=False)
        # partial masking
        pt = []
        for m in ("cells:25", "cells:50", "cells:75", "boxes:50"):
            x = cell_table(D, "partial", ["A", "B", "C"], [14, 2, 4, 8], sp["test"][:20], extra={"mask": m})
            x["mask"] = m
            pt.append(x)
        pd.concat(pt).to_csv(f"{rep}/partial_masking.csv", index=False)
        # ceilings, KID, AP, trajectories, timing
        cell_table(D, "ceiling", ["real"], [15], ids).to_csv(f"{rep}/ceilings.csv", index=False)
        kid_table(D).to_csv(f"{rep}/kid.csv", index=False)
        ap_table(D).to_csv(f"{rep}/ap50.csv", index=False)
        tj = plot_traj(D, sp["test"][:10], f"{rep}/trajectory.png")
        if tj is not None:
            tj.to_csv(f"{rep}/trajectory.csv", index=False)
        contact_sheet(D, base, ref_dir, ids[:8], [15, 3, 2, 8], f"{rep}/contact_main.jpg",
                      variants=("A", "B", "C"))
        summary["n_pref_pairs"] = preference_page(D, base, ref_dir, ids, f"{rep}/preference.html", f"{rep}/preference_key.json")
        summary["sec_per_img"] = D.df[D.df.group == "main"].groupby("variant")["sec_per_img"].mean().to_dict()
    elif kind == "followup":
        ids = sp["test"]
        subs = list(range(1, 16))
        vs = ["A", "Bsg", "Csg"]
        pairs = [("Csg", "Bsg"), ("Bsg", "A"), ("Csg", "A")]
        t = cell_table(D, "main", vs, subs, ids)
        t.to_csv(f"{rep}/cells_followup.csv", index=False)
        diff_table(D, "main", pairs, subs, ids).to_csv(f"{rep}/diffs_followup.csv", index=False)
        ms, md = modality_summary(D, "main", vs, ids, pairs)
        ms.to_csv(f"{rep}/modality_summary.csv", index=False)
        md.to_csv(f"{rep}/modality_diffs.csv", index=False)
        rows = []
        for f in ("off", "shuffled"):
            for s in [15, 2, 4, 8, 3]:
                da = D.cell(group="main", subset=s, variant="Csg")
                db = D.cell(group="feedback", subset=s, variant="Csg", feedback=f)
                if db.empty:
                    continue
                for name, mod, kind_, hib in METRICS:
                    if not (s >> MOD_BIT[mod]) & 1:
                        continue
                    va, oka = D.vectors(da, ids, name)
                    vb, okb = D.vectors(db, ids, name)
                    ok = oka & okb
                    if not ok.any():
                        continue
                    if kind_ == "mean":
                        va, vb = np.where(ok, va, np.nan), np.where(ok, vb, np.nan)
                    d, lo, hi = _boot(kind_, va, vb, n=len(ids))
                    rows.append(dict(intervention=f, subset=s, subset_name=subset_name(s), metric=name,
                                     on_minus_intervention=d, lo=lo, hi=hi, significant=(lo > 0) or (hi < 0),
                                     feedback_helps=(d > 0) == hib))
        pd.DataFrame(rows).to_csv(f"{rep}/feedback_interventions.csv", index=False)
        kid_table(D).to_csv(f"{rep}/kid.csv", index=False)
        ap_table(D).to_csv(f"{rep}/ap50.csv", index=False)
        contact_sheet(D, base, ref_dir, ids[:8], [15, 3, 2, 8], f"{rep}/contact_followup.jpg", variants=tuple(vs))
    json.dump(summary, open(f"{rep}/summary.json", "w"), indent=1, default=str)
    return summary
