"""Frame-editing evaluation (plan R3.4-R3.5): generation for E-variants + baselines, fidelity / change / identity / consistency."""
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from twigs.constants import VAE_SCALE
from twigs.edit.model import build_edit_model
from twigs.edit.train import EditStore, build_edit_conditions, present_from_bits, edit_sample, change_region, supplied_target_box
from twigs.rng import gen, hash64

EDIT_SUBSETS = {1: "mask", 2: "box", 4: "pose", 8: "text", 9: "mask+text", 15: "all"}


def key_of(p):
    return f"{p['vid']}_{p['oid']}_{p['src']}_{p['tgt']}"


def load_u8(path):
    return torch.from_numpy(np.asarray(Image.open(path).convert("RGB")).copy()).permute(2, 0, 1)


def warp_object(src_u8, src_mask, src_box, tgt_box):
    """Source object scaled from its source box into tgt_box, pasted over the source frame -> (image u8 (3,H,W), warped
    object mask bool (H,W))."""
    H, W = src_mask.shape
    s = Image.fromarray(src_u8.permute(1, 2, 0).numpy())
    x1, y1, x2, y2 = [int(round(float(v))) for v in src_box]
    X1, Y1, X2, Y2 = [int(round(float(v))) for v in tgt_box]
    wm = np.zeros((H, W), bool)
    if x2 <= x1 or y2 <= y1 or X2 <= X1 or Y2 <= Y1:
        return src_u8, wm
    obj = s.crop((x1, y1, x2, y2)).resize((X2 - X1, Y2 - Y1), Image.BICUBIC)
    m = Image.fromarray((src_mask[y1:y2, x1:x2] * 255).astype(np.uint8)).resize((X2 - X1, Y2 - Y1), Image.NEAREST)
    out = s.copy()
    out.paste(obj, (X1, Y1), m)
    canvas = Image.new("L", (W, H))
    canvas.paste(m, (X1, Y1))
    return torch.from_numpy(np.asarray(out).copy()).permute(2, 0, 1), np.asarray(canvas) > 127


def cut_paste(src_u8, src_mask, src_box, tgt_box):
    """Naive baseline: paste the source object, scaled from its source box to the target box, over the source frame."""
    return warp_object(src_u8, src_mask, src_box, tgt_box)[0]


class Metrics:
    def __init__(self, splits_names, device="cuda", vlm=True):
        import lpips
        from transformers import AutoModel
        from twigs.eval.evaluators import Evaluators
        from twigs.edit.labels import PoseModel
        self.dev = device
        self.ev = Evaluators(splits_names["seg_names"], splits_names["box_names"], device, need=("seg", "clip"))
        self.lp = lpips.LPIPS(net="alex").to(device).eval()
        self.dino = AutoModel.from_pretrained("facebook/dinov2-base").to(device).eval()
        self.pose = PoseModel(device)
        self.judge = None
        if vlm:
            from twigs.eval.v2 import Judge
            self.judge = Judge(device)

    @torch.no_grad()
    def dino_emb(self, imgs):
        x = self.ev._imnet(imgs, (224, 224), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        o = self.dino(pixel_values=x)
        return F.normalize(o.pooler_output.float(), dim=-1)

    @torch.no_grad()
    def crop224(self, imgs, boxes):
        out = []
        for im, b in zip(imgs, boxes):
            x1, y1, x2, y2 = [int(v) for v in b.tolist()]
            x2, y2 = max(x2, x1 + 2), max(y2, y1 + 2)
            out.append(F.interpolate(im[None, :, y1:y2, x1:x2].float(), size=(224, 224), mode="bilinear", align_corners=False)[0])
        return torch.stack(out).round().clamp(0, 255).to(torch.uint8)

    @torch.no_grad()
    def score(self, gen_u8, src_u8, tgt_u8, src_m, tgt_m, src_box, tgt_box, kp, has_pose, texts, use_vlm):
        from torchmetrics.functional.image import peak_signal_noise_ratio as psnr, structural_similarity_index_measure as ssim
        d = self.dev
        g, t, s = gen_u8.to(d), tgt_u8.to(d), src_u8.to(d)
        gf, tf = g.float() / 255, t.float() / 255
        B = g.shape[0]
        rec = [dict() for _ in range(B)]
        lp = self.lp(gf * 2 - 1, tf * 2 - 1).flatten()
        union = torch.from_numpy(np.stack(src_m) | np.stack(tgt_m)).to(d)
        bg = F.max_pool2d(union.float()[:, None], 31, 1, 15)[:, 0] < 0.5
        dg, dt = self.dino_emb(g), self.dino_emb(t)
        og, os_ = self.dino_emb(self.crop224(g, tgt_box)), self.dino_emb(self.crop224(s, src_box))
        seg = self.ev.seg_full(g)[:, 0].long()
        iqa = None
        from twigs.eval.v2 import clip_iqa
        iqa = clip_iqa(self.ev, g)
        for i in range(B):
            r = rec[i]
            r["psnr"] = float(psnr(gf[i:i + 1], tf[i:i + 1], data_range=1.0))
            r["ssim"] = float(ssim(gf[i:i + 1], tf[i:i + 1], data_range=1.0))
            r["lpips"] = float(lp[i])
            mse_bg = ((gf[i] - tf[i]) ** 2).mean(0)[bg[i]].mean()
            r["bg_psnr"] = float(10 * torch.log10(1 / mse_bg.clamp_min(1e-10)))
            r["dino_full"] = float((dg[i] * dt[i]).sum())
            r["dino_identity"] = float((og[i] * os_[i]).sum())
            tm = torch.from_numpy(tgt_m[i]).to(d)
            best = 0.0
            for c in torch.unique(seg[i]).tolist():
                if c < 0:
                    continue
                region = seg[i] == c
                best = max(best, float((region & tm).sum() / (region | tm).sum().clamp_min(1)))
            r["mask_iou"] = best
            r["iqa_quality"], r["iqa_natural"] = float(iqa[i, 0]), float(iqa[i, 2])
        if has_pose.any():
            sel = [i for i in range(B) if bool(has_pose[i])]
            pil = [Image.fromarray(g[i].permute(1, 2, 0).cpu().numpy()) for i in sel]
            kpp = self.pose(pil, tgt_box[sel].cpu().numpy())
            for j, i in enumerate(sel):
                gt = kp[i].cpu().numpy()
                vis = gt[:, 2] > 0.3
                size = float(max(tgt_box[i, 2] - tgt_box[i, 0], tgt_box[i, 3] - tgt_box[i, 1]))
                dist = np.linalg.norm(kpp[j, :, :2] - gt[:, :2], axis=1)
                rec[i]["pose_pck"] = float((dist[vis] < 0.1 * size).mean()) if vis.any() else float("nan")
        if self.judge is not None and any(use_vlm):
            sel = [i for i in range(B) if use_vlm[i]]
            res = self.judge.rate_edit([s[i] for i in sel], [g[i] for i in sel], [texts[i] for i in sel])
            for i, v in zip(sel, res):
                rec[i].update({k: v[k] for k in ("vlm_change_done", "vlm_same_scene", "vlm_legible")})
        return rec


def _wan_variant(vname, spec, st, pairs, srcs, sm, tm, subsets, out_dir, add, device, test_dir, bs=8):
    from twigs.wan.model import WanEditor, TextBank, build_context, paste_back, stay_context
    ed = WanEditor(device, lora_rank=spec.get("lora_rank", 0), ckpt=spec.get("ckpt"))
    bank = TextBank(spec.get("texts", os.path.join(os.path.dirname(test_dir.rstrip("/")), "wan_text.safetensors")), device)
    twig, twig_log = None, []
    if spec.get("twig"):            # R5 V-D: silhouette twig loop
        from twigs.wan.twig import MaskTwig
        sd = torch.load(spec["twig"], map_location="cpu", weights_only=True)
        from twigs.wan.twig import IN_CH
        twig = MaskTwig(sd["cfg"].get("ch", 96), IN_CH + bool(sd["cfg"].get("skel", False)),
                        int(sd["cfg"].get("txt_dim", 0))).to(device).eval()
        twig.skel = bool(sd["cfg"].get("skel", False))
        twig.load_state_dict(sd["head"])
    N = len(pairs)
    for subset in subsets:
        for k in range(0, N, bs):
            idx = list(range(k, min(N, k + bs)))
            b = st.gather(torch.tensor(idx), "cpu")
            pres = present_from_bits([subset] * len(idx), b["has_pose"])
            keep = [i for i, p in zip(idx, pres) if subset != 4 or bool(p[2])]
            if not keep:
                continue
            ti = torch.tensor(keep)
            b = st.gather(ti, "cpu")
            pres = present_from_bits([subset] * len(keep), b["has_pose"])
            src_m = torch.from_numpy(np.stack([sm[i] for i in keep]))
            tgt_m = torch.from_numpy(np.stack([tm[i] for i in keep]))
            video, mask, R = build_context(srcs[keep], src_m, tgt_m, b, pres, device=device)
            ctrl = ed.control(video, mask)
            tix = [pairs[i]["text_idx"] for i in keep]
            text, null = bank.get(tix, pres[:, 3]), bank.get(tix, torch.zeros(len(keep), dtype=torch.bool))
            noise = torch.stack([torch.randn(16, 2, 64, 64, generator=gen(hash64(key_of(pairs[i]), "wan" + str(spec.get("noise_seed", ""))))) for i in keep])
            cfg = spec.get("cfg", 5.0) if bool(pres[:, 3].any()) else 1.0      # text CFG is a no-op without text
            mv = spec.get("move_cfg", 0.0)
            neg = ed.control(stay_context(video, srcs[keep], src_m, R), mask) if mv else None
            hook = twig_hook(ed, twig, spec, srcs[keep], src_m, tgt_m, b, pres, R, device, twig_log, keep,
                             text=text) if twig is not None else None
            K = int(spec.get("twig_seeds", 1)) if hook is not None else 1
            if K > 1:
                lat = _seed_search(ed, hook, spec, ctrl, text, null, noise, keep, pairs, cfg, neg, mv, K, device)
                img = paste_back(ed.decode_last(lat), srcs[keep], R.cpu())
                d = os.path.join(out_dir, "gen", vname, f"s{subset}")
                os.makedirs(d, exist_ok=True)
                for i, im in zip(keep, img):
                    Image.fromarray(im.permute(1, 2, 0).numpy()).save(f"{d}/{key_of(pairs[i])}.png")
                add(vname, subset, keep, img)
                hook.captured = None
                del hook, lat
                torch.cuda.empty_cache()
                continue
            try:
                lat = ed.sample(ctrl, text, null, noise, n_steps=spec.get("steps", 25), cfg=cfg,
                                ctrl_scale=spec.get("ctrl_scale", 1.0), src_cfg=spec.get("src_cfg"), ctrl_neg=neg, move_cfg=mv,
                                on_step=hook, twig_w=spec.get("twig_w", 0.0) if twig is not None else 0.0)
            except StopPass1:
                lat = None
            if hook is not None and getattr(hook, "captured", None) is None and lat is None:
                raise RuntimeError("pass 1 stopped without a captured twig context")
            if hook is not None and getattr(hook, "captured", None) is not None:
                # R5 V-R outer loop: pass 1 only READ the twig near the end; pass 2 re-samples from the SAME noise with the
                # twig's silhouette supplied as a mask condition from step 0 (a mode decision the late inner loop cannot make)
                print(f"[restart] {vname} s{subset} batch of {len(keep)}", flush=True)
                rel = spec.get("twig_release")       # twig-anchored release: the twig's mask anchors the commitment
                release = None                        # steps (H4), then the original no-mask context finishes the edit
                if rel:
                    release = lambda i, tt, x, vc, _c=ctrl, _k=int(rel): _c if i == _k - 1 else None
                lat = ed.sample(hook.captured, text, null, noise, n_steps=spec.get("steps", 25), cfg=cfg,
                                ctrl_scale=spec.get("ctrl_scale", 1.0), src_cfg=spec.get("src_cfg"), ctrl_neg=neg, move_cfg=mv,
                                on_step=release)
            img = paste_back(ed.decode_last(lat), srcs[keep], R.cpu())
            d = os.path.join(out_dir, "gen", vname, f"s{subset}")
            os.makedirs(d, exist_ok=True)
            for i, im in zip(keep, img):
                Image.fromarray(im.permute(1, 2, 0).numpy()).save(f"{d}/{key_of(pairs[i])}.png")
            add(vname, subset, keep, img)
            if hook is not None:                      # free the captured twig context (restart) before the next batch
                hook.captured = None
                del hook, lat
                torch.cuda.empty_cache()
        print(f"[edit-eval] {vname} subset {subset} done", flush=True)
    if twig_log:
        import json as _json
        with open(os.path.join(out_dir, f"twig_log_{vname}.jsonl"), "w") as f:
            for r in twig_log:
                f.write(_json.dumps(r) + "\n")
    del ed
    torch.cuda.empty_cache()


@torch.no_grad()
def _seed_search(ed, hook, spec, ctrl, text, null, noise, keep, pairs, cfg, neg, mv, K, device):
    """SPROUT-R seed search: the silhouette twig reads one pass-1 step for K seeds (seed 0 = the default noise).
    twig_pick: 'first' (seed 0), 'score' (most confident twig read), 'random' (control: seed chosen by a fixed hash).
    twig_consensus: restart with the mean twig probability over the K reads instead of the picked seed's read."""
    steps = spec.get("steps", 25)
    noises, probs = [noise], []
    for k in range(1, K):
        noises.append(torch.stack([torch.randn(16, 2, 64, 64, generator=gen(hash64(key_of(pairs[i]), f"wan_k{k}")))
                                   for i in keep]))
    hook.probe = True
    for nz in noises:
        hook.last_prob = None
        try:
            ed.sample(ctrl, text, null, nz, n_steps=steps, cfg=cfg, ctrl_scale=spec.get("ctrl_scale", 1.0),
                      src_cfg=spec.get("src_cfg"), ctrl_neg=neg, move_cfg=mv, on_step=hook, twig_w=0.0)
        except StopPass1:
            pass
        if hook.last_prob is None:
            raise RuntimeError("seed search: twig read did not happen")
        probs.append(hook.last_prob)
    hook.probe = False
    P = torch.stack(probs)                                   # (K, B, 1, 64, 64)
    region = ((P > 0.1).any(0) | (hook.src64 > 0.5)).float()  # pixels where the twig or the source puts the object
    conf = ((2 * P - 1).abs() * region).flatten(2).sum(2) / region.flatten(1).sum(1).clamp_min(1)   # (K, B)
    pick_mode = spec.get("twig_pick", "first")
    B = len(keep)
    if pick_mode == "score":
        pick = conf.argmax(0)
    elif pick_mode == "random":
        pick = torch.tensor([hash64(key_of(pairs[i]), "pick") % K for i in keep], device=P.device)
    else:
        pick = torch.zeros(B, dtype=torch.long, device=P.device)
    rows = torch.arange(B, device=P.device)
    prob = P.mean(0) if spec.get("twig_consensus") else P[pick, rows]
    hook.captured = None
    try:
        new = hook.build(prob)
    except StopPass1:                 # restart + early-exit specs raise after capturing the twig context
        new = hook.captured
    nz = torch.stack([noises[int(pick[b])][b] for b in range(B)])
    ctx = new if new is not None else ctrl
    return ed.sample(ctx, text, null, nz, n_steps=steps, cfg=cfg, ctrl_scale=spec.get("ctrl_scale", 1.0),
                     src_cfg=spec.get("src_cfg"), ctrl_neg=neg, move_cfg=mv, on_step=None)


def run_edit_eval(ckpts, test_dir, out_dir, splits, subsets=(1, 2, 4, 8, 9, 15), cfg_scale=2.0, n_pairs=None,
                  device="cuda", bs=16, vlm_subsets=(1, 8, 15), baselines=True):
    os.makedirs(out_dir, exist_ok=True)
    st = EditStore(test_dir)
    pairs = st.meta["pairs"][:n_pairs] if n_pairs else st.meta["pairs"]
    N = len(pairs)
    met = Metrics(splits, device)
    png = os.path.join(test_dir, "png")
    tgts = torch.stack([load_u8(f"{png}/{key_of(p)}_tgt.png") for p in pairs])
    srcs = torch.stack([load_u8(f"{png}/{key_of(p)}_src.png") for p in pairs])
    masks = [np.load(f"{png}/{key_of(p)}_masks.npz") for p in pairs]
    sm, tm = [m["src"] for m in masks], [m["tgt"] for m in masks]
    recs = []

    def add(variant, subset, idx, outs):
        b = st.gather(torch.tensor(idx), "cpu")
        texts = [pairs[i]["text"] for i in idx]
        use_vlm = [subset in vlm_subsets] * len(idx)
        r = met.score(outs, srcs[idx], tgts[idx], [sm[i] for i in idx], [tm[i] for i in idx], b["src_box"], b["tgt_box"],
                      b["kp"], b["has_pose"], texts, use_vlm)
        for i, x in zip(idx, r):
            x.update(variant=variant, subset=subset, pair=i, key=key_of(pairs[i]), cat=pairs[i]["cat"], text=pairs[i]["text"],
                     is_person=bool(b["has_pose"][idx.index(i)]))
            recs.append(x)

    if baselines:
        for k in range(0, N, bs):
            idx = list(range(k, min(N, k + bs)))
            add("copy_source", 0, idx, srcs[idx])
            b = st.gather(torch.tensor(idx), "cpu")
            cp = torch.stack([cut_paste(srcs[i], sm[i], b["src_box"][j], b["tgt_box"][j]) for j, i in enumerate(idx)])
            add("cut_paste", 0, idx, cp)
            add("oracle_target", 0, idx, tgts[idx])   # the real next frame: ceiling for identity / VLM / IQA
        print("[edit-eval] baselines done", flush=True)
    from twigs.model.sana import load_vae
    vae = load_vae(device=device)
    if baselines:   # VAE round trip of the source: the best any latent-space editor can do on the background
        for k in range(0, N, bs):
            idx = list(range(k, min(N, k + bs)))
            b = st.gather(torch.tensor(idx), device)
            with torch.no_grad():
                rec = ((vae.decode(b["src_latent"].float() / VAE_SCALE).sample.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).cpu()
            add("vae_copy", 0, idx, rec)
    for vname, spec in ckpts.items():
        if isinstance(spec, dict) and spec.get("kind") == "wan":   # R4: Wan 2.1 VACE editor (zero-shot or LoRA)
            _wan_variant(vname, spec, st, pairs, srcs, sm, tm, subsets, out_dir, add, device, test_dir)
            pd.DataFrame(recs).to_csv(os.path.join(out_dir, "edit_scores_partial.csv"), index=False)
            print(f"[edit-eval] partial scores saved after {vname}", flush=True)
            continue
        path, blend = (spec, "none") if isinstance(spec, str) else (spec["path"], spec.get("blend", "none"))
        src_cfg = None if isinstance(spec, str) else spec.get("src_cfg")
        anchor_t = None if isinstance(spec, str) else spec.get("anchor")
        cfg_v = cfg_scale if isinstance(spec, str) else spec.get("cfg", cfg_scale)
        sd = torch.load(path, map_location="cpu", weights_only=True)
        model = build_edit_model(twig=sd["cfg"]["twig"], device=device, lora_rank=sd["cfg"]["lora_rank"],
                                 feedback_after=sd["cfg"]["feedback_after"], src_mode=sd["cfg"].get("src_mode", "channel")).eval()
        model.load_trainable_state_dict(sd["model"])
        for subset in subsets:
            for k in range(0, N, bs):
                idx = list(range(k, min(N, k + bs)))
                ti = torch.tensor(idx)
                b = st.gather(ti, device)
                pres = present_from_bits([subset] * len(idx), b["has_pose"])
                keep = [i for i, p in zip(idx, pres) if subset != 4 or bool(p[2])]     # pose subset: persons only
                if not keep:
                    continue
                ti = torch.tensor(keep)
                b = st.gather(ti, device)
                pres = present_from_bits([subset] * len(keep), b["has_pose"])
                cond = build_edit_conditions(b, pres, device)
                ncond = build_edit_conditions(b, torch.zeros_like(pres), device)
                text = st.text(ti, pres[:, 3], device)
                ntext = st.text(ti, torch.zeros(len(keep), dtype=torch.bool), device)
                z0 = torch.stack([torch.randn(32, 16, 16, generator=gen(hash64(key_of(pairs[i]), "noise"))) for i in keep]).to(device)
                zt = torch.stack([torch.randn(1, 16, 16, generator=gen(hash64(key_of(pairs[i]), "twig"))) for i in keep]).to(device)
                has_target = pres[:, 0] | pres[:, 1] | pres[:, 2]
                region = change_region(b, has_target, pres=pres) if blend != "none" else None
                anc = am = None
                if anchor_t is not None:   # warp the source object into the SUPPLIED target box; encode; token mask
                    tbox, ok = supplied_target_box(b, pres)
                    warped = [warp_object(srcs[i], sm[i], b["src_box"][j].cpu(), tbox[j].cpu()) if bool(ok[j])
                              else (srcs[i], np.zeros_like(sm[i], dtype=bool)) for j, i in enumerate(keep)]
                    with torch.no_grad():
                        x = torch.stack([w[0] for w in warped]).to(device).float() / 127.5 - 1
                        anc = torch.cat([vae.encode(x[j:j + 8]).latent for j in range(0, len(keep), 8)]) * VAE_SCALE
                    wm = torch.from_numpy(np.stack([w[1] for w in warped])).to(device).float()[:, None]
                    am = (F.avg_pool2d(wm, 32) > 0.5).float()
                use_twig = blend.startswith("twig") and model.twig
                src_region = change_region(b, torch.zeros_like(has_target), dil_none=1) if use_twig else None
                if use_twig:   # target-less changes: let the twig's motion plan define the editable region
                    region = torch.where(has_target.view(-1, 1, 1, 1).to(region.device), region, src_region)
                z = edit_sample(model, b["src_latent"].float(), text, ntext, cond, ncond, cfg_scale=cfg_v, seed_noise=z0,
                                twig_noise=zt, src_cfg=src_cfg, anchor=anc, anchor_mask=am, anchor_t=anchor_t or 0.0, region=region, twig_region=use_twig and not bool(has_target.all()),
                                src_region=src_region)
                with torch.no_grad():
                    img = torch.cat([((vae.decode(z["rgb"][j:j + 8] / VAE_SCALE).sample.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
                                     for j in range(0, len(keep), 8)]).cpu()
                if blend in ("latent+pixel", "twig+pixel"):   # paste source pixels back outside a feathered change region
                    r512 = F.interpolate(z.get("_region", region).float(), size=(512, 512), mode="nearest")
                    soft = F.avg_pool2d(F.max_pool2d(r512, 33, 1, 16), 33, 1, 16).cpu()
                    src_px = srcs[keep].float()
                    img = (soft * img.float() + (1 - soft) * src_px).round().clamp(0, 255).to(torch.uint8)
                d = os.path.join(out_dir, "gen", vname, f"s{subset}")
                os.makedirs(d, exist_ok=True)
                for i, im in zip(keep, img):
                    Image.fromarray(im.permute(1, 2, 0).numpy()).save(f"{d}/{key_of(pairs[i])}.png")
                add(vname, subset, keep, img)
            print(f"[edit-eval] {vname} subset {subset} done", flush=True)
        del model
        torch.cuda.empty_cache()
    df = pd.DataFrame(recs)
    df.to_csv(os.path.join(out_dir, "edit_scores.csv"), index=False)
    return df

class StopPass1(Exception):
    pass


def _iou(a, b):
    return (a * b).flatten(1).sum(1) / ((a + b) > 0).flatten(1).sum(1).clamp_min(1)


def twig_hook(ed, twig, spec, src_u8, src_m, tgt_m, b, pres, R, device, log, keep, text=None):
    """R5 V-D silhouette loop for one batch: at spec['twig_steps'] the twig reads x0_hat and its silhouette is fed back as a
    supplied mask condition (rows that already have a mask are left alone, Prop. 1). twig_mode: pred | shift | oracle."""
    from twigs.wan.model import build_context
    from twigs.wan.twig import twig_inputs, twig_hint, target64, feedback_conditions, pool_text
    steps, mode = tuple(spec.get("twig_steps", (6, 10))), spec.get("twig_mode", "pred")
    restart = bool(spec.get("twig_restart", False))
    gate = spec.get("twig_gate")
    src64 = target64(src_m.to(device))
    elig = ~pres[:, 0]
    bd = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in b.items()}
    hint = twig_hint(bd, pres.to(device), getattr(twig, "skel", False))
    tgt64 = target64(tgt_m.to(device))

    @torch.no_grad()
    def hook(i, tt, x, vc):
        if i not in steps or not bool(elig.any()):
            return None
        x0h = x - tt.view(-1, 1, 1, 1, 1) * vc
        prob = None
        if mode != "oracle":
            ptxt = pool_text(text) if getattr(twig, "txt_dim", 0) else None
            prob = torch.sigmoid(twig(twig_inputs(x0h, R, src_m.to(device), hint, tt), ptxt))
        if getattr(hook, "probe", False):   # seed search: only record the read, do not build or continue
            hook.last_prob = prob
            raise StopPass1()
        return hook.build(prob, i, tt)

    @torch.no_grad()
    def build(prob, i=None, tt=None):
        if mode == "oracle":
            pred = tgt64
        else:
            pred = (prob > 0.5).float()
            if mode == "shift":
                pred = torch.roll(pred, shifts=(8, 8), dims=(2, 3))
        s_iou = _iou(pred, src64)                                       # agreement of the RAW twig read with "object stays"
        lam = float(spec.get("twig_extrap", 0.0))
        raw_iou = _iou(pred, tgt64)
        if lam and mode != "oracle":   # extrapolated read: push away from the null-edit prediction (source mask), CFG-style
            pred = ((prob + lam * (prob - src64)) > 0.5).float()
        for k in range(len(keep)):
            log.append(dict(row=int(keep[k]), step=i, t=float(tt[k]) if tt is not None else -1.0, iou=float(_iou(pred, tgt64)[k]), elig=bool(elig[k]),
                            stay_iou=float(s_iou[k]), iou_raw=float(raw_iou[k]), stay_iou_read=float(_iou(pred, src64)[k])))
        m512, b2, p2, use = feedback_conditions(pred, R, b, pres)
        use = use & elig
        if gate is not None:          # gated restart: only rows where the twig predicts a move (silhouette != source)
            use = use & (s_iou.cpu() < gate)
        if not bool(use.any()):
            return None
        p2 = torch.where(use[:, None], p2, pres)
        tm = torch.where(use.view(-1, 1, 1), m512, tgt_m)
        b2["tgt_mask128"] = torch.where(use.view(-1, 1, 1), b2["tgt_mask128"], b["tgt_mask128"])
        video, mask, _ = build_context(src_u8, src_m, tm, b2, p2, device=device)
        new = ed.control(video, mask)
        if restart:                      # outer loop: remember the twig context, leave this pass unchanged
            hook.captured = new
            if spec.get("twig_early_exit"):
                raise StopPass1()        # pass 1 is only needed up to the read
            return None
        return new
    hook.captured = None
    hook.build = build
    hook.src64 = src64
    return hook
