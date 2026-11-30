"""Twig self-prompting on frozen PixelDiT at native 1024 px, evaluated on the Sana unconditional suite.

The presence twig reads PixelDiT's last patch-block features (64x64 grid at 1024 px) at noise level t and predicts the
133 COCO-panoptic classes; at sampling steps 6/10/14 its class list is fed back as a prompt through PixelDiT's own text
pathway (CFG 3 against the empty prompt), exactly as the Sana T-B presence loop. Images are generated at 1024 and
downsampled to 512 before scoring with the same suite as the published Sana numbers.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from PIL import Image

import scripts.ada.frozen_presence as fp
from scripts.ada.compare_eval import SANA_PUBLISHED
from twigs.eval.manifest import finalize, fname, row
from twigs.eval.run import _u8
from twigs.model.presence_backbone import GEMMA, load_pixeldit
from twigs.rng import gen, hash64
from twigs.sample.loop import pad
from twigs.sample.solvers import make_solver
from twigs.train.presence import PresenceTwig

RES = 1024
ARMS = ("no_loop", "sample", "thr", "topk", "shuffled", "oracle")


class PixelDiT1k:
    """FrozenBackbone interface for PixelDiT at 1024 px, fp32 trunk, Gemma on CPU (keeps the 11 GB card free)."""

    def __init__(self, device):
        from transformers import AutoModel, AutoTokenizer
        import yaml
        self.name, self.device, self.dtype = "pixeldit", device, torch.float32
        self.tok = AutoTokenizer.from_pretrained(GEMMA, padding_side="right")
        self.encoder = AutoModel.from_pretrained(GEMMA, torch_dtype=torch.float32).eval().requires_grad_(False)
        cfg = Path(os.environ["PIXELDIT_SOURCE"]) / "t2i/configs/PixelDiT_1024px_pixel_diffusion_stage3.yaml"
        self.chi = "\n".join(yaml.safe_load(cfg.read_text())["text_encoder"]["chi_prompt"])
        self.net = load_pixeldit().to(device=device, dtype=torch.float32).eval().requires_grad_(False)
        self.net.patch_blocks[-1].register_forward_hook(self._capture)
        self.shape, self.width, self.grid = (3, RES, RES), 1536, RES // 16
        self.hidden, self.cache = None, {}

    def _capture(self, _m, _a, result):
        self.hidden = result[0]

    @torch.no_grad()
    def encode(self, prompts):
        for p in dict.fromkeys(prompts):
            if p in self.cache:
                continue
            if not p:   # null caption as NVIDIA inference.py
                t = self.tok("", max_length=300, padding="max_length", truncation=True, return_tensors="pt")
                self.cache[p] = self.encoder(**t).last_hidden_state[0]
            else:
                n = len(self.tok.encode(self.chi)) + 298
                t = self.tok(self.chi + p, max_length=n, padding="max_length", truncation=True, return_tensors="pt")
                h = self.encoder(**t).last_hidden_state[0]
                self.cache[p] = torch.cat([h[:1], h[-299:]])
        if len(self.cache) > 512:
            self.cache = {k: v for k, v in self.cache.items() if k in set(prompts) | {""}}
        return [self.cache[p] for p in prompts]

    def text(self, prompts):
        return pad(self.encode(prompts), self.device)

    @torch.no_grad()
    def read(self, z, t, text):
        emb, _mask = text
        v = self.net(z.float(), (t * 1000).float().view(-1).expand(len(z)), emb.float())
        h = self.hidden.transpose(1, 2).reshape(len(z), self.width, self.grid, self.grid)
        self.hidden = None
        return v.float(), h.float()

    @torch.no_grad()
    def clean(self, rgb):
        x = rgb.permute(0, 3, 1, 2).to(self.device, dtype=torch.float32) / 127.5 - 1
        return F.interpolate(x, size=(RES, RES), mode="bicubic", align_corners=False).clamp(-1, 1)

    @torch.no_grad()
    def decode(self, z):
        return _u8(F.interpolate(z.float(), size=(512, 512), mode="bicubic", antialias=True, align_corners=False))


@torch.no_grad()
def generate_pair(backbone, head, rows, arm, names, oracle_prompts=None):
    """frozen_presence.generate_pair with the extra top-3 read (Sana's best-legibility presence read)."""
    empty = backbone.text(["", ""])
    text = empty
    solver = make_solver("dpm2m", rows[0]["steps"], backbone.device, ["rgb"])
    z = torch.stack([torch.randn(backbone.shape, generator=gen(r["seed"])) for r in rows]).to(backbone.device)
    loop = None
    if arm != "no_loop":
        mode = arm if arm in ("oracle", "shuffled") else "pred"
        read = {"thr": "thr", "topk": "topk"}.get(arm, "sample")
        loop = fp.PresenceLoop(None, torch.arange(2), torch.zeros(2, dtype=torch.long), torch.zeros(2, dtype=torch.bool),
                               torch.ones(2, dtype=torch.bool), names, backbone.encode, backbone.device, mode=mode,
                               points=fp.POINTS, read=read, seed=hash64("loop", rows[0]["image_id"]))
        if arm == "oracle":
            loop.oracle_embeddings = backbone.encode(oracle_prompts)
    for i, t in enumerate(solver.ts[:-1]):
        vel, probs = [], []
        for j, state in enumerate(z.split(1)):
            v, h = backbone.read(state, t.view(1), tuple(x[j:j + 1] for x in text))
            if loop is not None and i in fp.POINTS and arm != "oracle":
                probs.append(head(h, t.view(1)).sigmoid().cpu())
            if text is not empty:
                u, _ = backbone.read(state, t.view(1), tuple(x[j:j + 1] for x in empty))
                v = u + fp.CFG * (v - u)
            vel.append(v)
        if loop is not None and i in fp.POINTS:
            new = loop(i, None, probs=torch.cat(probs) if probs else None)
            text = loop.compose(new, text)
        z = solver.step(i, "rgb", torch.cat(vel), z)
    if not torch.isfinite(z).all():
        raise FloatingPointError(f"{arm}: nonfinite samples for {[r['image_id'] for r in rows]}")
    return torch.cat([backbone.decode(x) for x in z.split(1)]).cpu()


def score(args, splits):
    """compare_eval.score generalised to these arms (baseline = no_loop)."""
    import scripts.ada.compare_eval as ce
    ce.ARMS = ARMS
    src = Path(ce.__file__).read_text()
    assert 'by["pixeldit_off"]' in src
    ns = {"__name__": "compare_eval_no_loop_base"}
    exec(compile(src.replace('by["pixeldit_off"]', 'by["pixeldit_no_loop"]').replace('"pixeldit_off"', '"pixeldit_no_loop"'),
                 ce.__file__, "exec"), ns)
    ns["ARMS"] = ARMS
    ns["score"](args, splits)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("train", "generate", "refs", "score"))
    p.add_argument("--coco", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--kid", type=Path)
    p.add_argument("--steps", type=int, default=3000)
    a = p.parse_args()
    a.backbone = "pixeldit"
    splits = fp.checked_splits(a.coco)
    if a.stage == "score":
        score(a, splits)
        return
    if a.stage == "refs":
        ids = splits["splits"]["test"]
        ds = fp.dataset(a.coco, "val", ids)
        (a.out / "refs").mkdir(parents=True, exist_ok=True)
        for j in range(len(ids)):
            item = ds[j]
            ref = a.out / "refs" / str(item["id"])
            Image.fromarray(item["rgb"].numpy()).save(ref.with_suffix(".png"))
            np.savez_compressed(ref.with_suffix(".npz"), seg_cls512=item["seg_cls512"].numpy())
        rows = json.loads((a.out / "pixeldit_manifest.json").read_text())["rows"]
        (a.out / "manifest.json").write_text(json.dumps({"rows": rows}))
        return
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl")
    fp.STEPS, fp.ARMS = a.steps, ARMS
    fp.FrozenBackbone = lambda name, dev: PixelDiT1k(dev)
    fp.generate_pair = generate_pair
    try:
        a.out.mkdir(parents=True, exist_ok=True)
        if a.stage == "train":
            if (a.out / "pixeldit_presence.pt").exists():
                print("presence twig already trained; skipping", flush=True)
            else:
                fp.train(a, device, rank)
        else:
            fp.generate(a, device, rank, splits)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
