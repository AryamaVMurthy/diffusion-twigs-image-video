"""Frozen evaluator wrappers (plan §7.4). Inputs are uint8 RGB tensors (B,3,512,512) on GPU."""
import re

import torch
import torch.nn.functional as F

M2F = "facebook/mask2former-swin-large-coco-panoptic"
DETR = "facebook/detr-resnet-50"
DEPTHPRO = "apple/DepthPro-hf"
CLIP = "openai/clip-vit-large-patch14"


def _norm_name(s):
    return re.sub(r"[^a-z]", "", s.lower().replace("-merged", "").replace("-other", ""))


def name_lut(model_id2label: dict, our_names: list):
    """Map evaluator label ids -> our contiguous ids by name. Unmatched -> -1."""
    ours = {_norm_name(n): i for i, n in enumerate(our_names)}
    size = max(int(k) for k in model_id2label) + 1
    lut = torch.full((size + 1,), -1, dtype=torch.long)
    hit = 0
    for k, v in model_id2label.items():
        j = ours.get(_norm_name(v), -1)
        lut[int(k)] = j
        hit += j >= 0
    return lut, hit


def _chunked(n):
    """Run a batched evaluator method over sub-batches of size n and concatenate (tensors) / extend (lists)."""
    def deco(fn):
        def wrap(self, img, *args):
            outs = [fn(self, img[i:i + n], *[a[i:i + n] for a in args]) for i in range(0, img.shape[0], n)]
            return sum(outs, []) if isinstance(outs[0], list) else torch.cat(outs)
        return wrap
    return deco


class Evaluators:
    def __init__(self, seg_names, box_names, device="cuda", need=("clip", "seg", "depth", "box", "kid")):
        from transformers import (AutoImageProcessor, Mask2FormerForUniversalSegmentation, DetrForObjectDetection,
                                  DepthProForDepthEstimation, CLIPModel, CLIPTokenizer)
        self.dev = device
        self.need = set(need)
        if "seg" in need:
            self.m2f_proc = AutoImageProcessor.from_pretrained(M2F)
            self.m2f = Mask2FormerForUniversalSegmentation.from_pretrained(M2F).to(device).eval()
            self.seg_lut, hit = name_lut(self.m2f.config.id2label, seg_names)
            assert hit == 133, f"mask2former label map: only {hit}/133 matched"
            self.seg_lut = self.seg_lut.to(device)
        if "box" in need:
            self.detr = DetrForObjectDetection.from_pretrained(DETR, revision="no_timm").to(device).eval()
            self.box_lut, hit = name_lut(self.detr.config.id2label, box_names)
            assert hit == 80, f"detr label map: only {hit}/80 matched"
            self.box_lut = self.box_lut.to(device)
        if "depth" in need:
            self.dp_proc = AutoImageProcessor.from_pretrained(DEPTHPRO)
            self.dp = DepthProForDepthEstimation.from_pretrained(DEPTHPRO, torch_dtype=torch.float16).to(device).eval()
        if "clip" in need:
            self.clip = CLIPModel.from_pretrained(CLIP, torch_dtype=torch.float16).to(device).eval()
            self.clip_tok = CLIPTokenizer.from_pretrained(CLIP)
        if "kid" in need:
            from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3
            self.inc = FeatureExtractorInceptionV3(name="inception-v3-compat", features_list=["2048"]).to(device).eval()

    @staticmethod
    def _imnet(x, size, mean, std):
        x = F.interpolate(x.float() / 255.0, size=size, mode="bicubic", align_corners=False, antialias=True)
        m = torch.tensor(mean, device=x.device).view(1, 3, 1, 1)
        s = torch.tensor(std, device=x.device).view(1, 3, 1, 1)
        return (x - m) / s

    @_chunked(8)
    @torch.no_grad()
    def seg(self, img):
        """-> (B,512,512) long in our 133 ids (-1 unknown)."""
        x = self._imnet(img, (384, 384), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        out = self.m2f(pixel_values=x)
        cls = out.class_queries_logits.softmax(-1)[..., :-1]        # (B,Q,K)
        masks = F.interpolate(out.masks_queries_logits, size=(512, 512), mode="bilinear", align_corners=False).sigmoid()
        sem = torch.einsum("bqc,bqhw->bchw", cls, masks)
        return self.seg_lut[sem.argmax(1)]

    @_chunked(8)
    @torch.no_grad()
    def seg_full(self, img):
        """-> (labels (B,512,512) long in our ids, maxprob (B,512,512) float normalised over classes)."""
        x = self._imnet(img, (384, 384), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        out = self.m2f(pixel_values=x)
        cls = out.class_queries_logits.softmax(-1)[..., :-1]
        masks = F.interpolate(out.masks_queries_logits, size=(512, 512), mode="bilinear", align_corners=False).sigmoid()
        sem = torch.einsum("bqc,bqhw->bchw", cls, masks)
        prob = sem / sem.sum(1, keepdim=True).clamp_min(1e-6)
        mp, arg = prob.max(1)
        return torch.stack([self.seg_lut[arg].float(), mp], 1)

    @_chunked(8)
    @torch.no_grad()
    def boxes(self, img, keep_thr=0.05):
        """-> list of (boxes xyxy px [N,4], scores [N], labels ours [N]) with score >= keep_thr."""
        x = self._imnet(img, (800, 800), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        out = self.detr(pixel_values=x)
        prob = out.logits.softmax(-1)[..., :-1]
        scores, labels = prob.max(-1)
        cx, cy, w, h = out.pred_boxes.unbind(-1)
        b = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1) * 512
        res = []
        for i in range(img.shape[0]):
            lab = self.box_lut[labels[i]]
            k = (scores[i] >= keep_thr) & (lab >= 0)
            res.append((b[i][k].float().cpu(), scores[i][k].float().cpu(), lab[k].cpu()))
        return res

    @_chunked(4)
    @torch.no_grad()
    def inv_depth(self, img):
        """-> (B,512,512) inverse depth. HF Depth Pro's raw `predicted_depth` IS (canonical) inverse depth;
        its post-processor computes depth = 1/raw. The per-image affine fit absorbs the FOV scale."""
        x = self._imnet(img, (1536, 1536), [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]).half()
        out = self.dp(pixel_values=x)
        d = out.predicted_depth
        d = d[:, None] if d.ndim == 3 else d
        return F.interpolate(d.float(), size=(512, 512), mode="bilinear", align_corners=False)[:, 0]

    @_chunked(32)
    @torch.no_grad()
    def clip_score(self, img, texts):
        x = self._imnet(img, (224, 224), [0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]).half()
        tok = self.clip_tok(texts, padding=True, truncation=True, max_length=77, return_tensors="pt").to(self.dev)
        feat = lambda o: o if torch.is_tensor(o) else o.pooler_output
        ie = F.normalize(feat(self.clip.get_image_features(pixel_values=x)).float(), dim=-1)
        te = F.normalize(feat(self.clip.get_text_features(**tok)).float(), dim=-1)
        return (100 * (ie * te).sum(-1).clamp_min(0)).cpu()

    @_chunked(32)
    @torch.no_grad()
    def inception(self, img):
        return self.inc(img)[0].float().cpu()
