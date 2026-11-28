"""Evaluation suite v2 (plan R0): same-segmenter / grid / class-agnostic segmentation metrics and consistency checks."""
import json
import re

import numpy as np
import torch
import torch.nn.functional as F

from twigs.constants import N_SEG, VOID


# ------------------------------------------------------------------------------------------- segmentation
def confusion(pred, gt, keep, n=N_SEG):
    """pred/gt (H,W) long, gt may be VOID; keep bool. -> (n,n) confusion [gt, pred]."""
    m = keep & (gt != VOID) & (gt >= 0) & (gt < n) & (pred >= 0) & (pred < n)
    return torch.bincount(gt[m] * n + pred[m], minlength=n * n).view(n, n)


def inter_union(conf):
    inter = conf.diag()
    return inter, conf.sum(0) + conf.sum(1) - inter


def grid_labels(lab, grid, n=N_SEG):
    """Area-pool a (H,W) label map to grid×grid by majority over valid pixels; cells with no valid pixel -> VOID."""
    H = lab.shape[-1]
    k = H // grid
    l = lab.clone()
    l[(l < 0) | (l >= n)] = n
    cell = (torch.arange(H, device=lab.device) // k)
    idx = (cell[:, None] * grid + cell[None, :]).flatten()
    counts = torch.zeros(grid * grid, n + 1, device=lab.device, dtype=torch.long)
    counts.index_put_((idx, l.flatten()), torch.ones_like(idx), accumulate=True)
    out = counts[:, :n].argmax(1)
    out[counts[:, :n].sum(1) == 0] = VOID
    return out.view(grid, grid)


def class_agnostic_iou(conf):
    """For each GT class region, best IoU with any predicted class region; area-weighted mean over GT regions."""
    gt_area = conf.sum(1).float()
    pr_area = conf.sum(0).float()
    inter = conf.float()
    union = gt_area[:, None] + pr_area[None, :] - inter
    best = (inter / union.clamp_min(1)).max(1).values
    ok = gt_area > 0
    return float((best[ok] * gt_area[ok]).sum() / gt_area[ok].sum()) if ok.any() else float("nan")


def hallucination(pred, ref_classes, caption, names, min_frac=0.01):
    """Classes covering > min_frac of the image that are in neither the reference map nor the caption."""
    caption = caption.lower()
    area = torch.bincount(pred[(pred >= 0) & (pred < N_SEG)].flatten(), minlength=N_SEG).float() / pred.numel()
    hall, frac = [], 0.0
    for c in torch.nonzero(area > min_frac).flatten().tolist():
        if c in ref_classes:
            continue
        words = [w for w in re.split(r"[-\s]", names[c].replace("-merged", "").replace("-other", "")) if len(w) > 2]
        if any(w in caption for w in words):
            continue
        hall.append(names[c])
        frac += float(area[c])
    return hall, frac


def seg_v2(pred, gt, ref_m2f, keep, maxprob, caption, names):
    """All v2 seg numbers for one image. Returns scalars and per-class inter/union arrays keyed by reference."""
    out, arr = {}, {}
    c_gt = confusion(pred, gt, keep)
    arr["gt"] = inter_union(c_gt)
    out["class_agnostic_iou"] = class_agnostic_iou(c_gt)
    if ref_m2f is not None:
        arr["m2f"] = inter_union(confusion(pred, ref_m2f, keep))
    for g in (16, 64):
        pg, gg = grid_labels(pred, g), grid_labels(gt, g)
        kg = F.adaptive_max_pool2d(keep[None, None].float(), g)[0, 0] > 0
        arr[f"g{g}"] = inter_union(confusion(pg, gg, kg))
    out["unrecognisable_frac"] = float((maxprob < 0.5).float().mean())
    ref_classes = set(torch.unique(gt[(gt >= 0) & (gt < N_SEG)]).tolist())
    hall, frac = hallucination(pred, ref_classes, caption, names)
    out["halluc_count"], out["halluc_frac"] = len(hall), frac
    out["halluc_classes"] = "|".join(hall)
    return out, arr


# ------------------------------------------------------------------------------------------- CLIP-IQA
CLIPIQA_PAIRS = [("Good photo.", "Bad photo."), ("Sharp photo.", "Blurry photo."), ("Natural photo.", "Synthetic photo.")]


@torch.no_grad()
def clip_iqa(ev, img):
    """CLIP-IQA (antonym-prompt softmax) with the CLIP-L evaluator. img uint8 (B,3,H,W). Returns (B,3)."""
    x = ev._imnet(img, (224, 224), [0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]).half()
    feat = lambda o: o if torch.is_tensor(o) else o.pooler_output
    ie = F.normalize(feat(ev.clip.get_image_features(pixel_values=x)).float(), dim=-1)
    texts = [t for p in CLIPIQA_PAIRS for t in p]
    tok = ev.clip_tok(texts, padding=True, return_tensors="pt").to(ev.dev)
    te = F.normalize(feat(ev.clip.get_text_features(**tok)).float(), dim=-1).view(len(CLIPIQA_PAIRS), 2, -1)
    logits = 100 * torch.einsum("bd,pkd->bpk", ie, te)
    return logits.softmax(-1)[..., 0].cpu()


# ------------------------------------------------------------------------------------------- VLM judge
JUDGE_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
JUDGE_PROMPT = (
    "You are a strict image quality inspector. Look at the image and answer in JSON only, with keys:\n"
    '"legible": integer 1-5 (5 = every object is clearly recognisable and well formed; 1 = mostly unrecognisable shapes),\n'
    '"artifacts": integer 1-5 (5 = no visual artifacts; 1 = severe distortions, melted or garbled parts),\n'
    '"nonexistent_objects": true if the image contains things that do not look like any real object, else false,\n'
    '"main_objects": short list of the main objects you see.\n'
    "Answer with the JSON object only."
)
EDIT_PROMPT = (
    "Image A is a video frame and image B is supposed to be a later frame of the same video after this change: "
    "\"{change}\". Answer in JSON only with keys:\n"
    '"change_done": true if B shows A after the described change, else false,\n'
    '"same_scene": true if B plausibly comes from the same video shortly after A, else false,\n'
    '"legible": integer 1-5 for how clearly recognisable and well formed everything in B is.\n'
    "Answer with the JSON object only."
)


class Judge:
    def __init__(self, device="cuda", model=JUDGE_MODEL, size=448):
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        self.proc = AutoProcessor.from_pretrained(model, min_pixels=size * size, max_pixels=size * size)
        self.proc.tokenizer.padding_side = "left"
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model, torch_dtype=torch.bfloat16).to(device).eval()
        self.dev, self.size = device, size

    def _pil(self, x):
        from PIL import Image
        if isinstance(x, Image.Image):
            return x.convert("RGB").resize((self.size, self.size))
        return Image.fromarray(x.permute(1, 2, 0).cpu().numpy()).resize((self.size, self.size))

    @torch.no_grad()
    def _run(self, convs, images, max_new_tokens=96):
        texts = [self.proc.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in convs]
        inp = self.proc(text=texts, images=images, return_tensors="pt", padding=True).to(self.dev)
        out = self.model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False)
        return self.proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)

    def rate(self, imgs, bs=16):
        res = []
        for i in range(0, len(imgs), bs):
            ims = [self._pil(x) for x in imgs[i:i + bs]]
            convs = [[{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": JUDGE_PROMPT}]}] for _ in ims]
            res += [parse_json(t) for t in self._run(convs, ims)]
        return res

    def rate_edit(self, srcs, outs, changes, bs=8):
        res = []
        for i in range(0, len(outs), bs):
            ims, convs = [], []
            for s, o, ch in zip(srcs[i:i + bs], outs[i:i + bs], changes[i:i + bs]):
                ims += [self._pil(s), self._pil(o)]
                convs.append([{"role": "user", "content": [{"type": "text", "text": "Image A:"}, {"type": "image"},
                                                          {"type": "text", "text": "Image B:"}, {"type": "image"},
                                                          {"type": "text", "text": EDIT_PROMPT.format(change=ch)}]}])
            res += [parse_json(t) for t in self._run(convs, ims)]
        return res


def parse_json(t):
    m = re.search(r"\{.*\}", t, re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
    except Exception:
        d = {}
    clean = {}
    for k in ("legible", "artifacts"):
        try:
            clean[f"vlm_{k}"] = float(d.get(k))
        except Exception:
            clean[f"vlm_{k}"] = float("nan")
    for k in ("nonexistent_objects", "change_done", "same_scene"):
        v = d.get(k)
        clean[f"vlm_{k}"] = float(v) if isinstance(v, bool) else (1.0 if str(v).lower() == "true" else 0.0 if str(v).lower() == "false" else float("nan"))
    clean["vlm_objects"] = "|".join(map(str, d.get("main_objects", [])))[:200] if isinstance(d.get("main_objects"), list) else ""
    clean["vlm_raw_ok"] = float(bool(d))
    return clean
