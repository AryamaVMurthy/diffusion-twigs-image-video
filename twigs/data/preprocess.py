"""GPU preprocessing: crops, seg/box/depth maps, DC-AE latents, Gemma text embeddings (plan Task 2.6)."""
import inspect
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from twigs.constants import N_SEG, N_BOX, VOID, VAE_SCALE, SANA_REPO
from twigs.data.geometry import crop_params, crop_rgb, crop_label, transform_boxes
from twigs.data.rasterize import seg_pool, mode_downsample, box_occupancy
from twigs.data.store import save_shard


class ImgDS(torch.utils.data.Dataset):
    def __init__(self, recs, root, split, with_pan=True):
        self.recs, self.root, self.split, self.with_pan = recs, root, split, with_pan

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, i):
        r = self.recs[i]
        c = crop_params(r["W"], r["H"])
        img = Image.open(os.path.join(self.root, "images", self.split, r["file"]))
        rgb = np.asarray(crop_rgb(img, c), dtype=np.uint8).copy()
        out = {"rgb": torch.from_numpy(rgb), "id": r["id"]}
        if not self.with_pan:
            return out
        pan = np.asarray(Image.open(os.path.join(self.root, "panoptic", self.split, r["pan_file"])).convert("RGB"), dtype=np.int64)
        sid = pan[..., 0] + 256 * pan[..., 1] + 65536 * pan[..., 2]
        lut = {int(k): v for k, v in r["segments"].items()}
        cls = np.full(sid.shape, VOID, np.uint8)
        for k, v in lut.items():
            cls[sid == k] = v
        cls = crop_label(cls, c)
        frac, valid = seg_pool(cls)
        b = np.array([x[:4] for x in r["boxes"]], np.float64)
        bc = np.array([x[4] for x in r["boxes"]], np.int64)
        bx, keep = transform_boxes(b, c)
        out.update(seg_cls512=torch.from_numpy(cls), seg_frac=torch.from_numpy(frac), seg_valid=torch.from_numpy(valid),
                   seg_cls128=torch.from_numpy(mode_downsample(cls, 128)),
                   boxes=torch.from_numpy(bx[keep]), box_cls=torch.from_numpy(bc[keep]))
        return out


def _collate(items):
    return items


class Encoders:
    def __init__(self, device="cuda", need_text=True):
        from diffusers import AutoencoderDC
        from transformers import AutoModelForDepthEstimation
        self.dev = device
        self.vae = AutoencoderDC.from_pretrained(SANA_REPO, subfolder="vae", torch_dtype=torch.float32).to(device).eval()
        self.da = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf").to(device).eval()
        self.pipe = None
        if need_text:
            from diffusers import SanaPipeline
            self.pipe = SanaPipeline.from_pretrained(SANA_REPO, transformer=None, vae=None, torch_dtype=torch.bfloat16)
            self.pipe.text_encoder.to(device)
            self.chi = inspect.signature(SanaPipeline.__call__).parameters["complex_human_instruction"].default

    @torch.no_grad()
    def latents(self, rgb_u8):  # (B,512,512,3) uint8
        x = rgb_u8.to(self.dev).permute(0, 3, 1, 2).float() / 127.5 - 1
        return self.vae.encode(x).latent * VAE_SCALE

    @torch.no_grad()
    def depth(self, rgb_u8):
        x = rgb_u8.to(self.dev).permute(0, 3, 1, 2).float() / 255.0
        x = F.interpolate(x, size=(518, 518), mode="bicubic", align_corners=False)
        mean = torch.tensor([0.485, 0.456, 0.406], device=self.dev).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=self.dev).view(1, 3, 1, 1)
        d = self.da(pixel_values=(x - mean) / std).predicted_depth[:, None]
        d = F.interpolate(d, size=(512, 512), mode="bicubic", align_corners=False)[:, 0]
        flat = d.flatten(1)
        lo, hi = torch.quantile(flat, 0.02, dim=1), torch.quantile(flat, 0.98, dim=1)
        return ((d - lo[:, None, None]) / (hi - lo + 1e-6)[:, None, None]).clamp(0, 1)

    @torch.no_grad()
    def text(self, prompts, bs=64):
        """Compacted positive-prompt embeddings (list of [L_i,2304] bf16 cpu)."""
        out = []
        for i in range(0, len(prompts), bs):
            e, m, _, _ = self.pipe.encode_prompt(prompts[i:i + bs], do_classifier_free_guidance=False, device=self.dev,
                                                 max_sequence_length=300, complex_human_instruction=self.chi)
            for k in range(e.shape[0]):
                out.append(e[k][m[k].bool()].to(torch.bfloat16).cpu())
        return out

    @torch.no_grad()
    def null(self):
        """Native negative-prompt path: '' without CHI (D7). Returns full + compacted."""
        _, _, ne, nm = self.pipe.encode_prompt("", do_classifier_free_guidance=True, negative_prompt="", device=self.dev,
                                               max_sequence_length=300, complex_human_instruction=self.chi)
        return ne[0].to(torch.bfloat16).cpu(), nm[0].cpu(), ne[0][nm[0].bool()].to(torch.bfloat16).cpu()


def run_shard(root, out_dir, split_name, recs, n_caps, need_text=True, ref512_dir=None, bs=16, workers=4):
    dev = "cuda"
    enc = Encoders(dev, need_text=need_text)
    split = "train2017" if split_name == "train" else "val2017"
    dl = torch.utils.data.DataLoader(ImgDS(recs, root, split), batch_size=bs, num_workers=workers, collate_fn=_collate)
    acc = {k: [] for k in ("latent", "seg_frac", "seg_valid", "seg_cls128", "depth", "depth64", "box_occ", "image_id")}
    boxes_all, cls_all = [], []
    for items in dl:
        rgb = torch.stack([it["rgb"] for it in items])
        lat = enc.latents(rgb)
        d = enc.depth(rgb)
        acc["latent"].append(lat.float().cpu())
        acc["depth"].append(F.avg_pool2d(d[:, None], 32).half().cpu())
        acc["depth64"].append(F.avg_pool2d(d[:, None], 8).half().cpu())
        for it, dd in zip(items, d):
            nb = it["boxes"].shape[0]
            occ = box_occupancy(it["boxes"][None].to(dev), it["box_cls"][None].to(dev), res=512, out=16)
            acc["box_occ"].append(occ.half().cpu())
            acc["seg_frac"].append(it["seg_frac"][None].half())
            acc["seg_valid"].append(it["seg_valid"][None].half())
            acc["seg_cls128"].append(it["seg_cls128"][None])
            acc["image_id"].append(torch.tensor([it["id"]]))
            boxes_all.append(it["boxes"])
            cls_all.append(it["box_cls"])
            if ref512_dir:
                os.makedirs(ref512_dir, exist_ok=True)
                np.savez_compressed(os.path.join(ref512_dir, f"{it['id']}.npz"), seg_cls512=it["seg_cls512"].numpy(),
                                    depth512=dd.half().cpu().numpy(), boxes=it["boxes"].numpy(), box_cls=it["box_cls"].numpy())
                Image.fromarray(it["rgb"].numpy()).save(os.path.join(ref512_dir, f"{it['id']}.png"))
    nmax = max(1, max(b.shape[0] for b in boxes_all))
    boxes = torch.zeros(len(boxes_all), nmax, 4)
    bcls = torch.full((len(boxes_all), nmax), N_BOX, dtype=torch.long)
    nbox = torch.zeros(len(boxes_all), dtype=torch.long)
    for i, (b, c) in enumerate(zip(boxes_all, cls_all)):
        boxes[i, :len(b)] = b
        bcls[i, :len(b)] = c
        nbox[i] = len(b)
    tensors = {k: torch.cat(v, 0) for k, v in acc.items()}
    tensors.update(boxes=boxes, box_cls=bcls, n_boxes=nbox)
    meta = dict(n=len(recs), n_caps=n_caps, ids=[r["id"] for r in recs])
    text_list = []
    if need_text:
        prompts = [c for r in recs for c in r["captions"][:n_caps]]
        embs = enc.text(prompts)
        text_list = [embs[i * n_caps:(i + 1) * n_caps] for i in range(len(recs))]
        meta["captions"] = {str(r["id"]): r["captions"][:n_caps] for r in recs}
        meta["text_lens"] = [int(e.shape[0]) for e in embs]
        full, fmask, compact = enc.null()
        os.makedirs(out_dir, exist_ok=True)
        torch.save(dict(full=full, mask=fmask, compact=compact), os.path.join(out_dir, "null.pt"))
    save_shard(out_dir, tensors, text_list, meta)
    return dict(n=len(recs), nmax=nmax, max_text=max(meta.get("text_lens", [0])))


def save_kid_crops(root, recs, out_dir, workers=8):
    os.makedirs(out_dir, exist_ok=True)
    ds = ImgDS(recs, root, "val2017", with_pan=False)
    dl = torch.utils.data.DataLoader(ds, batch_size=32, num_workers=workers, collate_fn=_collate)
    for items in dl:
        for it in items:
            Image.fromarray(it["rgb"].numpy()).save(os.path.join(out_dir, f"{it['id']}.png"))


def run_hints(root, out_dir, split_name, recs, bs=16, workers=4):
    """Hint latents for an existing cache shard (same record order). Writes <out_dir>/hints.safetensors."""
    from safetensors.torch import save_file
    from twigs.data.hints import render_seg, render_depth, render_boxes, encode_hints
    dev = "cuda"
    enc = Encoders(dev, need_text=False)
    split = "train2017" if split_name == "train" else "val2017"
    dl = torch.utils.data.DataLoader(ImgDS(recs, root, split), batch_size=bs, num_workers=workers, collate_fn=_collate)
    acc = {"hint_seg": [], "hint_depth": [], "hint_box": [], "image_id": []}
    for items in dl:
        rgb = torch.stack([it["rgb"] for it in items])
        d = enc.depth(rgb).cpu().numpy()
        seg = torch.from_numpy(np.stack([render_seg(it["seg_cls512"].numpy()) for it in items]))
        dep = torch.from_numpy(np.stack([render_depth(x) for x in d]))
        box = torch.from_numpy(np.stack([render_boxes(it["boxes"].numpy(), it["box_cls"].numpy()) for it in items]))
        for k, im in (("hint_seg", seg), ("hint_depth", dep), ("hint_box", box)):
            acc[k].append(encode_hints(enc.vae, im).half().cpu())
        acc["image_id"].append(torch.tensor([it["id"] for it in items]))
    save_file({k: torch.cat(v).contiguous() for k, v in acc.items()}, os.path.join(out_dir, "hints.safetensors"))
    return {k: tuple(torch.cat(v).shape) for k, v in acc.items()}


def class_list_text(names, ids):
    clean = [names[i].replace("-merged", "").replace("-other", "").replace("-", " ") for i in ids]
    seen, out = set(), []
    for c in clean:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return "a photo containing: " + ", ".join(out) if out else ""


def run_class_texts(cache_dir, seg_names, box_names, min_frac=0.01):
    """H4: per image, a prompt listing the classes in its seg map (area > 1%) and in its boxes; Gemma-embedded, compacted."""
    from safetensors.torch import load_file, save_file
    from twigs.constants import N_SEG, N_BOX
    m = load_file(os.path.join(cache_dir, "maps.safetensors"))
    frac = (m["seg_frac"].float() * m["seg_valid"].float()).mean((2, 3))           # (N,133) area fraction
    texts = []
    for i in range(frac.shape[0]):
        order = torch.argsort(frac[i], descending=True)
        segs = [int(c) for c in order if frac[i, c] > min_frac][:12]
        bc = m["box_cls"][i][m["box_cls"][i] < N_BOX].tolist()
        boxes = sorted(set(bc), key=bc.index)
        texts.append(class_list_text(seg_names, segs) or "a photo")
        texts.append(class_list_text(box_names, boxes) or "a photo")
    enc = Encoders("cuda", need_text=True)
    embs = enc.text(texts)
    lens = torch.tensor([e.shape[0] for e in embs])
    offsets = torch.zeros(len(embs) + 1, dtype=torch.long)
    offsets[1:] = torch.cumsum(lens, 0)
    save_file({"cls_text_packed": torch.cat(embs).contiguous(), "cls_text_offsets": offsets},
              os.path.join(cache_dir, "classtext.safetensors"))
    return dict(n=len(texts), example=texts[:4], max_len=int(lens.max()))
