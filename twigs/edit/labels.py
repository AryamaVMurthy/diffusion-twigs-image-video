"""GPU labelling for edit pairs (plan R3.2): crops, DC-AE latents, change hints (mask/box/pose), low-res maps, text."""
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from twigs.data.hints import encode_hints

SKELETON = [(15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11), (6, 12), (5, 6), (5, 7), (6, 8), (7, 9), (8, 10),
            (1, 2), (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6)]
LIMB_PAL = np.random.default_rng(5).integers(80, 256, (len(SKELETON), 3))


def crop_resize(img, crop, size=512, nearest=False):
    x0, y0, S = crop
    im = img.crop((x0, y0, x0 + S, y0 + S))
    return im.resize((size, size), Image.NEAREST if nearest else Image.BICUBIC)


def render_mask(m):
    return np.stack([m.astype(np.uint8) * 255] * 3, -1)


def render_box(b, size=512):
    im = Image.new("RGB", (size, size))
    ImageDraw.Draw(im, "RGBA").rectangle(list(map(float, b)), fill=(255, 255, 255, 90), outline=(255, 255, 255, 255), width=5)
    return np.asarray(im)


def render_pose(kp, size=512, thr=0.3):
    im = Image.new("RGB", (size, size))
    d = ImageDraw.Draw(im)
    for (a, b), c in zip(SKELETON, LIMB_PAL):
        if kp[a, 2] > thr and kp[b, 2] > thr:
            d.line([tuple(kp[a, :2]), tuple(kp[b, :2])], fill=tuple(int(v) for v in c), width=7)
    for x, y, s in kp:
        if s > thr:
            d.ellipse([x - 5, y - 5, x + 5, y + 5], fill=(255, 255, 255))
    return np.asarray(im)


def mask_box(m):
    ys, xs = np.nonzero(m)
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], np.float32) if len(xs) else np.zeros(4, np.float32)


class PoseModel:
    def __init__(self, device="cuda", repo="usyd-community/vitpose-base-simple"):
        from transformers import AutoProcessor, VitPoseForPoseEstimation
        self.proc = AutoProcessor.from_pretrained(repo)
        self.model = VitPoseForPoseEstimation.from_pretrained(repo).to(device).eval()
        self.dev = device

    @torch.no_grad()
    def __call__(self, imgs, boxes_xyxy):
        """imgs: list of PIL 512; boxes: (N,4) xyxy. Returns (N,17,3) keypoints (x, y, score)."""
        bx = [[[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])]] for b in boxes_xyxy]
        inp = self.proc(imgs, boxes=bx, return_tensors="pt").to(self.dev)
        out = self.model(**inp)
        res = self.proc.post_process_pose_estimation(out, boxes=bx)
        kps = []
        for r in res:
            p = r[0]
            kps.append(np.concatenate([p["keypoints"].cpu().numpy(), p["scores"].cpu().numpy()[:, None]], 1))
        return np.stack(kps).astype(np.float32)


def label_pairs(pairs, out_dir, enc, pose_model, save_png=False, bs=16):
    """enc: twigs.data.preprocess.Encoders (vae + depth). Writes maps.safetensors + meta.json into out_dir."""
    from safetensors.torch import save_file
    os.makedirs(out_dir, exist_ok=True)
    acc = {k: [] for k in ("src_latent", "tgt_latent", "hint_mask", "hint_box", "hint_pose", "src_mask128", "tgt_mask128",
                           "src_box", "tgt_box", "kp", "has_pose")}
    for k0 in range(0, len(pairs), bs):
        chunk = pairs[k0:k0 + bs]
        srcs, tgts, ms, mt = [], [], [], []
        for p in chunk:
            s = Image.open(p["src_path"]).convert("RGB")
            t = Image.open(p["tgt_path"]).convert("RGB")
            asrc = np.asarray(Image.open(p["ann_src"])) == p["oid"]
            atgt = np.asarray(Image.open(p["ann_tgt"])) == p["oid"]
            crop = p["crop"]
            if s.size != Image.fromarray(asrc).size:   # annotations may be at a different resolution
                s, t = s.resize(Image.fromarray(asrc).size, Image.BICUBIC), t.resize(Image.fromarray(asrc).size, Image.BICUBIC)
            srcs.append(crop_resize(s, crop))
            tgts.append(crop_resize(t, crop))
            ms.append(np.asarray(crop_resize(Image.fromarray(asrc.astype(np.uint8) * 255), crop, nearest=True)) > 127)
            mt.append(np.asarray(crop_resize(Image.fromarray(atgt.astype(np.uint8) * 255), crop, nearest=True)) > 127)
        u8 = lambda ims: torch.from_numpy(np.stack([np.asarray(i) for i in ims]))
        acc["src_latent"].append(enc.latents(u8(srcs)).float().cpu())
        acc["tgt_latent"].append(enc.latents(u8(tgts)).float().cpu())
        tb = np.stack([mask_box(m) for m in mt])
        acc["hint_mask"].append(encode_hints(enc.vae, u8([render_mask(m) for m in mt])).half().cpu())
        acc["hint_box"].append(encode_hints(enc.vae, u8([render_box(b) for b in tb])).half().cpu())
        is_person = [p["cat"] == "person" for p in chunk]
        kp = np.zeros((len(chunk), 17, 3), np.float32)
        if any(is_person):
            sel = [i for i, f in enumerate(is_person) if f]
            kp[sel] = pose_model([tgts[i] for i in sel], tb[sel])
        acc["hint_pose"].append(encode_hints(enc.vae, u8([render_pose(k) for k in kp])).half().cpu())
        pool = lambda m: F.avg_pool2d(torch.from_numpy(np.stack(m)).float()[:, None], 4)[:, 0]
        acc["src_mask128"].append((pool(ms) * 255).round().byte())
        acc["tgt_mask128"].append((pool(mt) * 255).round().byte())
        acc["src_box"].append(torch.from_numpy(np.stack([mask_box(m) for m in ms])))
        acc["tgt_box"].append(torch.from_numpy(tb))
        acc["kp"].append(torch.from_numpy(kp))
        acc["has_pose"].append(torch.tensor(is_person))
        if save_png:
            d = os.path.join(out_dir, "png")
            os.makedirs(d, exist_ok=True)
            for p, s, t, a, b in zip(chunk, srcs, tgts, ms, mt):
                key = f"{p['vid']}_{p['oid']}_{p['src']}_{p['tgt']}"
                s.save(f"{d}/{key}_src.png")
                t.save(f"{d}/{key}_tgt.png")
                np.savez_compressed(f"{d}/{key}_masks.npz", src=a, tgt=b)
    save_file({k: torch.cat(v).contiguous() for k, v in acc.items()}, os.path.join(out_dir, "maps.safetensors"))
    return {k: tuple(torch.cat(v).shape) for k, v in acc.items()}
