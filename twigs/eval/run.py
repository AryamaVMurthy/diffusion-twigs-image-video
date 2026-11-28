"""Generate + score one manifest shard in a single GPU container (plan §7)."""
import json
import os
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from twigs.constants import TWIGS, CH, VAE_SCALE, GRID
from twigs.data.masking import spec_from_eval, build_conditions, null_conditions, CondSpec, class_text_source
from twigs.data.store import Store
from twigs.eval.manifest import fname
from twigs.eval.metrics import seg_inter_union, depth_align, match_boxes
from twigs.rng import hash64, gen
from twigs.sample.sample import sample
from twigs.train.loss import clean_states


def _sub(spec, sl):
    return CondSpec(spec.present[sl], {k: v[sl] for k, v in spec.cellvis.items()}, spec.box_keep[sl], spec.caption_idx[sl])


def load_variant(variant, ckpts, device):
    from twigs.model.sana import build_model
    if variant == "sana":
        return build_model("A", device=device).eval()          # zero-init == frozen Sana exactly
    spec = ckpts[variant]
    sd = torch.load(spec if isinstance(spec, str) else spec["path"], map_location="cpu", weights_only=True)
    cfg = sd["cfg"]
    m = build_model(cfg["variant"], twigs=cfg["twigs"], device=device, lora_rank=cfg["lora_rank"],
                    twig_param=cfg.get("twig_param", "v"), twig_stopgrad=cfg.get("twig_stopgrad", False),
                    hints=cfg.get("hints", False), class_emb=cfg.get("class_emb", False),
                    cnet_blocks=cfg.get("cnet_blocks", 0)).eval()
    m.load_trainable_state_dict(sd["model"])
    m.class_text = cfg.get("class_text", False)
    m.class_text_append = cfg.get("class_text_append", False)
    # optional compositional guidance: {"path", "cfg_c": scale on conditions, "cfg_t": scale on the caption}
    m.cfg_c = None if isinstance(spec, str) else spec.get("cfg_c")
    m.cfg_t = None if isinstance(spec, str) else spec.get("cfg_t")
    # R5 twig loops: {"loop": {"mode": pred|oracle|shuffled|step0, "points": [...], "tau": float}, "loop_w": float}
    m.loop = None if isinstance(spec, str) else spec.get("loop")
    m.loop_w = 0.0 if isinstance(spec, str) else float(spec.get("loop_w", 0.0))
    m.feedback = None if isinstance(spec, str) else spec.get("feedback")     # on | off | frozen | shuffled | oracle
    m.route = None if isinstance(spec, str) else spec.get("route")           # R5 T-R: {"points", "conf", "erode", "mode"}
    return m


def _u8(x):
    return ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)


@torch.no_grad()
def decode(vae, z, chunk=8):
    """Chunked DC-AE decode -> uint8 (the fp32 decoder needs ~4 GB per 32 images at 512 px)."""
    return torch.cat([_u8(vae.decode(z[i:i + chunk] / VAE_SCALE).sample) for i in range(0, z.shape[0], chunk)])


def _vis512(cellvis):
    return cellvis.repeat_interleave(32, -1).repeat_interleave(32, -2)[:, 0] > 0


class Runner:
    def __init__(self, val_paths, ref_dir, kid_dir, out_dir, splits, ckpts, device="cuda", bs=32):
        from twigs.eval.evaluators import Evaluators
        from twigs.model.sana import load_vae
        self.dev, self.bs = device, bs
        self.val = Store(val_paths)
        self.ref_dir, self.kid_dir, self.out = ref_dir, kid_dir, out_dir
        self.ckpts = ckpts
        self.ev = Evaluators(splits["seg_names"], splits["box_names"], device)
        self.seg_names = splits["seg_names"]
        self.textenc = None
        self.vae = load_vae(device=device)
        self.models = {}
        self.records, self.arrays = [], defaultdict(dict)

    def model(self, v):
        if v not in self.models:
            self.models = {v: load_variant(v, self.ckpts, self.dev)}   # keep one resident to bound memory
            torch.cuda.empty_cache()
        return self.models[v]

    def _presence(self, path):
        if not path:
            return None
        if getattr(self, "_pres_path", None) != path:
            from twigs.train.presence import PresenceTwig
            sd = torch.load(path, map_location="cpu", weights_only=True)
            head = PresenceTwig().to(self.dev).eval()
            head.load_state_dict(sd["head"])
            self._pres, self._pres_path = head, path
        return self._pres

    def ref(self, iid):
        z = np.load(os.path.join(self.ref_dir, f"{iid}.npz"))
        return {k: torch.from_numpy(z[k]) for k in z.files}

    # ---------------------------------------------------------------------------------------------
    def generate(self, rows):
        r0 = rows[0]
        ids = [r["image_id"] for r in rows]
        B = len(rows)
        idx = self.val.rows(ids)
        nb = self.val.t["n_boxes"][idx]
        spec = spec_from_eval([r["subset"] for r in rows], nb, self.val.nmax, r0["mask"], [r["mask_seed"] for r in rows])
        b = self.val.gather(idx, self.dev)
        model = self.model(r0["variant"])
        cond = build_conditions(spec, b, self.dev)
        self.val.append_class_text = getattr(model, "class_text_append", False)
        cs = class_text_source(spec.present, self.val.append_class_text) if getattr(model, "class_text", False) else None
        text = self.val.text(idx, spec.caption_idx, spec.present[:, 0], self.dev, class_src=cs)
        ntext = self.val.text(idx, spec.caption_idx, torch.zeros(B, dtype=torch.bool), self.dev)
        comp = getattr(model, "cfg_t", None) is not None
        mtext = self.val.text(idx, spec.caption_idx, torch.zeros(B, dtype=torch.bool), self.dev,
                              class_src=class_text_source(spec.present, True) if getattr(model, "class_text", False) else None) if comp else None
        z0 = {"rgb": torch.stack([torch.randn(32, 16, 16, generator=gen(r["seed"])) for r in rows]).to(self.dev)}
        for m in TWIGS:
            z0[m] = torch.stack([torch.randn(CH[m], 16, 16, generator=gen(hash64(r["seed"], m))) for r in rows]).to(self.dev)
        x0 = clean_states(b)
        perm = torch.roll(torch.arange(B), 1).to(self.dev)
        snaps_at = (5, 10, 15) if r0["snap"] else ()
        loop = None
        if getattr(model, "loop", None):
            from twigs.sample.loop import ClassListLoop, TextEncoder
            lc = model.loop
            if lc.get("mode", "pred") != "oracle" and self.textenc is None:
                self.textenc = TextEncoder(self.dev)
            elig = ~spec.present[:, 1]
            if lc.get("rows", "noseg") == "nocap":        # R5: never append to a caption (oracle lists hurt CLIP there)
                elig = elig & ~spec.present[:, 0]
            loop = ClassListLoop(self.val, idx, spec.caption_idx, spec.present[:, 0], elig, self.seg_names,
                                 self.textenc, self.dev, mode=lc.get("mode", "pred"), tau=lc.get("tau", 0.03),
                                 points=lc.get("points", (6, 10, 14)), append=self.val.append_class_text,
                                 presence=self._presence(lc.get("presence")), thr=lc.get("thr", 0.5), read=lc.get("read", "thr"),
                                 seed=hash64("loop", r0["variant"], ids[0]), topk=lc.get("topk", 3), accum=lc.get("accum", "union"))
        route = None
        if getattr(model, "route", None):
            from twigs.sample.route import SegRoute
            rc = model.route
            relig = ~spec.present[:, 1]
            if rc.get("rows", "noseg") == "nocap":
                relig = relig & ~spec.present[:, 0]
            route = SegRoute(relig, self.vae, points=rc.get("points", (8, 12)), conf=rc.get("conf", 0.4),
                             erode=rc.get("erode", 1), mode=rc.get("mode", "pred"))
        t0 = time.time()
        z, snaps = sample(model, cond, text, z0, loop=loop, route=route, loop_w=getattr(model, "loop_w", 0.0), solver=r0["solver"], n_steps=r0["steps"], feedback=getattr(model, "feedback", None) or r0["feedback"],
                          cfg_scale=model.cfg_c if comp else r0["cfg"], null_cond=null_conditions(cond), null_text=ntext, perm=perm,
                          mid_text=mtext, cfg_text=model.cfg_t if comp else None,
                          oracle={m: x0[m] for m in TWIGS}, snapshot_steps=snaps_at)
        img = decode(self.vae, z["rgb"])
        dt = time.time() - t0
        if loop is not None and loop.log:
            with open(os.path.join(self.out, "loop_log.jsonl"), "a") as f:
                for e in loop.log:
                    r = rows[e["k"]]
                    f.write(json.dumps(dict(variant=r["variant"], image_id=r["image_id"], subset=r["subset"], step=e["step"],
                                            text=e["text"])) + "\n")
        tw = {m: z[m].half().cpu() for m in model.twigs}
        snap_imgs = {}
        for s, st in snaps.items():
            snap_imgs[s] = (decode(self.vae, st["rgb"].to(self.dev)),
                            {m: st[m].half() for m in model.twigs})
        return img, tw, spec, snap_imgs, dt / B

    def load_images(self, rows, kind):
        d = self.kid_dir if kind == "kidref" else self.ref_dir
        ims = [np.asarray(Image.open(os.path.join(d, f"{r['image_id']}.png")).convert("RGB")) for r in rows]
        return torch.from_numpy(np.stack(ims)).permute(0, 3, 1, 2).to(self.dev)

    # ---------------------------------------------------------------------------------------------
    def score(self, rows, img, spec, step=None):
        recs = []
        B = len(rows)
        kidrow = rows[0]["variant"] == "kidref"
        if rows[0]["kid"] and step is None:
            feats = self.ev.inception(img)
        if kidrow:
            for r, f in zip(rows, feats):
                self.arrays["inc"][r["row"]] = f.half()
                recs.append(dict(row=r["row"]))
            return recs
        caps = [self.val.meta["captions"][str(r["image_id"])][0] for r in rows]
        clip = self.ev.clip_score(img, caps)
        sup = spec.present
        need_seg = [bool(sup[i, 1]) or r["score_all"] for i, r in enumerate(rows)]
        need_dep = [bool(sup[i, 2]) or r["score_all"] for i, r in enumerate(rows)]
        need_box = [bool(sup[i, 3]) or r["score_all"] for i, r in enumerate(rows)]
        segp = self.ev.seg(img) if any(need_seg) else None
        depp = self.ev.inv_depth(img) if any(need_dep) else None
        boxp = self.ev.boxes(img) if any(need_box) else None
        vis = {m: _vis512(spec.cellvis[m]).to(self.dev) for m in ("seg", "depth", "box")}
        for i, r in enumerate(rows):
            ref = self.ref(r["image_id"])
            rec = dict(row=r["row"], step=step if step is not None else r["steps"], clip=float(clip[i]),
                       text_sup=bool(sup[i, 0]), seg_sup=bool(sup[i, 1]), depth_sup=bool(sup[i, 2]), box_sup=bool(sup[i, 3]))
            if need_seg[i]:
                keep = vis["seg"][i] if sup[i, 1] else torch.ones_like(vis["seg"][i])
                inter, union = seg_inter_union(segp[i], ref["seg_cls512"].to(self.dev).long(), keep)
                self.arrays["inter"][(r["row"], rec["step"])] = inter.int().cpu()
                self.arrays["union"][(r["row"], rec["step"])] = union.int().cpu()
                rec["seg_pix_acc"] = float(inter.sum() / max(1, (keep & (ref["seg_cls512"].to(self.dev) != 255)).sum()))
            if need_dep[i]:
                keep = vis["depth"][i] if sup[i, 2] else torch.ones_like(vis["depth"][i])
                refd = ref["depth512"].to(self.dev).float()
                rec["depth_rmse"], rec["depth_spearman"] = depth_align(depp[i], refd, keep, seed=r["row"])
                p16 = F.avg_pool2d(depp[i][None, None], 32)[0, 0]
                r16 = F.avg_pool2d(refd[None, None], 32)[0, 0]
                k16 = spec.cellvis["depth"][i, 0].to(self.dev) > 0 if sup[i, 2] else torch.ones(GRID, GRID, dtype=torch.bool, device=self.dev)
                rec["depth_rmse16"], rec["depth_spearman16"] = depth_align(p16, r16, k16)
            if need_box[i]:
                gb, gc = ref["boxes"].float(), ref["box_cls"].long()
                if sup[i, 3]:
                    kb = spec.box_keep[i, :len(gb)]
                    gb, gc = gb[kb], gc[kb]
                    if r["mask"].startswith("cells"):
                        v = vis["box"][i].float().cpu()
                        frac = torch.tensor([v[int(y1):max(int(y1) + 1, int(y2)), int(x1):max(int(x1) + 1, int(x2))].mean().item()
                                             for x1, y1, x2, y2 in gb.tolist()]) if len(gb) else torch.zeros(0)
                        gb, gc = gb[frac >= 0.5], gc[frac >= 0.5]
                pb, ps, pl = boxp[i]
                hi = ps >= 0.5
                n, nm, siou = match_boxes(pb[hi], pl[hi], gb, gc)
                rec.update(box_n=n, box_matched=nm, box_iou_sum=siou)
                if sup[i, 3] and r["mask"] == "full" and step is None:
                    self.arrays["dets"][r["row"]] = (pb, ps, pl, gb, gc)
            recs.append(rec)
        if rows[0]["kid"] and step is None:
            for r, f in zip(rows, feats):
                self.arrays["inc"][r["row"]] = f.half()
        return recs

    # ---------------------------------------------------------------------------------------------
    def run(self, rows, commit=lambda: None):
        groups = defaultdict(list)
        for r in rows:
            groups[(r["variant"], r["feedback"], r["solver"], r["steps"], r["cfg"], r["mask"], r["snap"], r["subset"])].append(r)
        order = sorted(groups, key=lambda k: (k[0], str(k[1:])))
        t_start = time.time()
        done = 0
        for key in order:
            g = groups[key]
            for s in range(0, len(g), self.bs):
                chunk = g[s:s + self.bs]
                v = chunk[0]["variant"]
                if v in ("real", "kidref"):
                    img = self.load_images(chunk, v)
                    idx_ok = v == "real"
                    spec = spec_from_eval([r["subset"] for r in chunk], self.val.t["n_boxes"][self.val.rows([r["image_id"] for r in chunk])],
                                          self.val.nmax, "full", [0] * len(chunk)) if idx_ok else None
                    recs = self.score(chunk, img, spec)
                    for r, rec in zip(chunk, recs):
                        rec["sec_per_img"] = 0.0
                else:
                    img, tw, spec, snaps, spi = self.generate(chunk)
                    recs = self.score(chunk, img, spec)
                    for k, (r, rec) in enumerate(zip(chunk, recs)):
                        rec["sec_per_img"] = spi
                        p = os.path.join(self.out, "gen", fname(r))
                        os.makedirs(os.path.dirname(p), exist_ok=True)
                        Image.fromarray(img[k].permute(1, 2, 0).cpu().numpy()).save(p + ".png")
                        if tw and (r["group"] in ("traj", "debug") or (r["group"] == "main" and r["subset"] in (15, 1, 3))):
                            torch.save({m: x[k] for m, x in tw.items()}, p + "_twigs.pt")
                    for s_step, (simg, stw) in snaps.items():
                        srecs = self.score(chunk, simg, spec, step=s_step)
                        recs.extend(srecs)
                        for k, r in enumerate(chunk):
                            p = os.path.join(self.out, "gen", fname(r) + f"_snap{s_step}")
                            Image.fromarray(simg[k].permute(1, 2, 0).cpu().numpy()).save(p + ".png")
                            torch.save({m: x[k] for m, x in stw.items()}, p + "_twigs.pt")
                self.records.extend(recs)
                done += len(chunk)
            print(f"[eval] {key} done={done}/{len(rows)} elapsed={time.time() - t_start:.0f}s", flush=True)
        return self.records

    def save(self, path):
        import pandas as pd
        os.makedirs(os.path.dirname(path), exist_ok=True)
        pd.DataFrame(self.records).to_csv(path + ".csv", index=False)
        arr = {k: {str(kk): vv for kk, vv in v.items()} for k, v in self.arrays.items()}
        torch.save(arr, path + "_arrays.pt")


def rescore_depth(base, ref_dir, splits, device="cuda", bs=16):
    """Recompute depth metrics from saved PNGs (used after the Depth Pro sign fix). Updates shard CSVs in place."""
    import glob
    import pandas as pd
    from twigs.eval.evaluators import Evaluators
    from twigs.data.masking import spec_from_eval
    ev = Evaluators(splits["seg_names"], splits["box_names"], device, need=("depth",))
    rows = {r["row"]: r for r in json.load(open(f"{base}/manifest.json"))["rows"]}
    for f in sorted(glob.glob(f"{base}/scores/shard_*.csv")):
        df = pd.read_csv(f)
        todo = [i for i in range(len(df)) if "depth_rmse" in df and pd.notna(df.loc[i, "depth_rmse"])]
        for s in range(0, len(todo), bs):
            ii = todo[s:s + bs]
            imgs, keeps, keeps16, refs = [], [], [], []
            for i in ii:
                r = rows[int(df.loc[i, "row"])]
                step = df.loc[i, "step"]
                if r["variant"] == "real":
                    path = os.path.join(ref_dir, f"{r['image_id']}.png")
                else:
                    snap = pd.notna(step) and int(step) != r["steps"]
                    path = os.path.join(base, "gen", fname(r) + (f"_snap{int(step)}" if snap else "") + ".png")
                imgs.append(np.asarray(Image.open(path).convert("RGB")))
                sup = (r["subset"] >> 2) & 1 and r["variant"] != "real"
                spec = spec_from_eval([r["subset"]], torch.tensor([1]), 1, r["mask"], [r["mask_seed"]])
                cv = spec.cellvis["depth"][0, 0] > 0 if sup else torch.ones(GRID, GRID, dtype=torch.bool)
                keeps16.append(cv)
                keeps.append(cv.repeat_interleave(32, 0).repeat_interleave(32, 1))
                refs.append(torch.from_numpy(np.load(os.path.join(ref_dir, f"{r['image_id']}.npz"))["depth512"]).float())
            x = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).to(device)
            pred = ev.inv_depth(x)
            for k, i in enumerate(ii):
                refd = refs[k].to(device)
                df.loc[i, "depth_rmse"], df.loc[i, "depth_spearman"] = depth_align(pred[k], refd, keeps[k].to(device), seed=int(df.loc[i, "row"]))
                p16 = F.avg_pool2d(pred[k][None, None], 32)[0, 0]
                r16 = F.avg_pool2d(refd[None, None], 32)[0, 0]
                df.loc[i, "depth_rmse16"], df.loc[i, "depth_spearman16"] = depth_align(p16, r16, keeps16[k].to(device))
        df.to_csv(f, index=False)
        print(f"[rescore] {f}: {len(todo)} rows", flush=True)


def sweep_kid(base, kid_dir, splits, device="cuda", bs=32, key="cfg"):
    """Inception features for every generated PNG in a sweep + the KID reference set -> KID per cfg."""
    from collections import defaultdict
    from twigs.eval.evaluators import Evaluators
    from twigs.eval.metrics import kid
    ev = Evaluators(splits["seg_names"], splits["box_names"], device, need=("kid",))
    rows = json.load(open(f"{base}/manifest.json"))["rows"]

    def feats(paths):
        out = []
        for i in range(0, len(paths), bs):
            x = torch.from_numpy(np.stack([np.asarray(Image.open(p).convert("RGB")) for p in paths[i:i + bs]]))
            out.append(ev.inception(x.permute(0, 3, 1, 2).to(device)))
        return torch.cat(out).numpy()
    ref = feats(sorted(os.path.join(kid_dir, f) for f in os.listdir(kid_dir)))
    by = defaultdict(list)
    for r in rows:                                     # key "variant+subset": one KID per (variant, condition subset)
        k = f"{r['variant']}|s{r['subset']}" if key == "variant+subset" else r[key]
        by[k].append(os.path.join(base, "gen", fname(r) + ".png"))
    res = {}
    for c, paths in sorted(by.items()):
        m, sd = kid(feats(paths), ref, subsets=100, subset_size=min(len(paths), 1000))
        res[str(c)] = dict(kid=m, kid_std=sd, n=len(paths))
        print(f"[kid] {key}={c} kid={m:.5f}±{sd:.5f} n={len(paths)}", flush=True)
    os.makedirs(f"{base}/report", exist_ok=True)
    json.dump(res, open(f"{base}/report/kid_by_{key.replace('+', '_')}.json", "w"), indent=1)
    return res
