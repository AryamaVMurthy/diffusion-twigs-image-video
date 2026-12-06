"""Head-to-head: PixelDiT trained with the Sana T-B recipe (Modal, LoRA r8 + seg/depth/presence twigs) vs Sana T-B.

Loads <tag>/ckpt_<step>.pt from the private HF repo, applies the LoRA to PixelDiT and samples at the training
resolution (512 px, 32x32 twig grid). Arms, all with the twig loop at steps 6/10/14, CFG 3 against the empty prompt:
  no_loop   - empty prompt throughout (Sana T-B "no loop")
  sample    - presence twig read, Bernoulli-sampled class list (Sana T-B presence loop)
  topk      - presence twig top-3 classes (Sana's best-legibility read)
  seg       - seg twig read: per-class max softmax over the grid used as presence probs, sampled
  shuffled  - presence-sized list of random classes (control: does the twig's content matter?)
  oracle    - ground-truth class list from step 0 (upper bound)
Generation, refs and scoring reuse presence1k / frozen_presence / compare_eval, so ids, KID refs and scorers match the
published Sana numbers.
"""
import argparse
import os
from pathlib import Path

import torch
import torch.nn.functional as F
import torch.distributed as dist

import scripts.ada.frozen_presence as fp
import scripts.ada.presence1k as p1k
from scripts.modal.train_tb import GridHead, add_lora, LoRALinear

ARMS = ("no_loop", "sample", "topk", "seg", "shuffled", "oracle")
SEG = {}


class PixelDiTTB(p1k.PixelDiT1k):
    def __init__(self, device):
        super().__init__(device)
        ck = SEG["ckpt"]
        add_lora(self.net, ck["rank"])
        missing = self.net.load_state_dict(ck["lora"], strict=False)
        assert not missing.unexpected_keys, missing.unexpected_keys
        n = sum(isinstance(m, LoRALinear) for m in self.net.modules())
        assert len(ck["lora"]) == 2 * n, (len(ck["lora"]), n)
        self.net.to(device=device, dtype=torch.float32).eval().requires_grad_(False)
        self.shape, self.grid = (3, p1k.RES, p1k.RES), p1k.RES // 16
        seg = GridHead(self.width, 133).to(device).eval()
        seg.load_state_dict({k[4:]: v for k, v in ck["heads"].items() if k.startswith("seg.")})
        SEG["head"] = seg
        depth = GridHead(self.width, 1).to(device).eval()
        depth.load_state_dict({k[6:]: v for k, v in ck["heads"].items() if k.startswith("depth.")})
        SEG["depth"] = depth


class SegAsPresence(torch.nn.Module):
    """Seg twig read in presence form: for each class, the max softmax prob over the 32x32 grid."""

    def forward(self, h, t):
        p = SEG["head"](h, t).softmax(1).flatten(2).amax(2).clamp(1e-4, 1 - 1e-4)
        return torch.log(p / (1 - p))   # logits, so the caller's .sigmoid() recovers p


_base_pair = p1k.generate_pair


def generate_pair(backbone, head, rows, arm, names, oracle_prompts=None):
    if arm == "seg":
        return _base_pair(backbone, SegAsPresence(), rows, "sample", names, oracle_prompts)
    return _base_pair(backbone, head, rows, arm, names, oracle_prompts)


CAP_ARMS = ("no_loop", "cap_twig", "cap_shuffled", "cap_oracle")   # caption mode: no_loop = caption only
CAPFIX_ARMS = ("cap_add", "cap_guide")   # caption kept intact: add only missing objects / twig list as extra guidance
CAPFIX_W = float(os.environ.get("TB_CAPFIX_W", "1.5"))


@torch.no_grad()
def generate_pair_cap(backbone, head, rows, arm, names, oracle_prompts, caps):
    """Caption-conditioned SPROUT: the twig's object list is appended to the caption as text (H6-style),
    "<caption>. a photo containing: ...", at steps fp.POINTS; CFG 3 against the empty prompt throughout."""
    from twigs.data.preprocess import class_list_text
    from twigs.rng import gen, hash64
    from twigs.sample.loop import ClassListLoop
    from twigs.sample.solvers import make_solver
    empty = backbone.text(["", ""])
    text = backbone.text(caps)
    solver = make_solver("dpm2m", rows[0]["steps"], backbone.device, ["rgb"])
    z = torch.stack([torch.randn(backbone.shape, generator=gen(r["seed"])) for r in rows]).to(backbone.device)
    reader = ClassListLoop(None, torch.arange(2), torch.zeros(2, dtype=torch.long), torch.zeros(2, dtype=torch.bool),
                           torch.ones(2, dtype=torch.bool), names, backbone.encode, backbone.device,
                           read="sample", seed=hash64("caploop", rows[0]["image_id"]))
    lists = [[], []]
    guide = None
    for i, t in enumerate(solver.ts[:-1]):
        vel, probs = [], []
        for j, state in enumerate(z.split(1)):
            v, h = backbone.read(state, t.view(1), tuple(x[j:j + 1] for x in text))
            if arm in ("cap_twig", "cap_shuffled", "cap_add", "cap_guide") and i in fp.POINTS:
                probs.append(head(h, t.view(1)).sigmoid().cpu())
            u, _ = backbone.read(state, t.view(1), tuple(x[j:j + 1] for x in empty))
            out = u + fp.CFG * (v - u)
            if arm == "cap_guide" and guide is not None:
                vg, _ = backbone.read(state, t.view(1), tuple(x[j:j + 1] for x in guide))
                out = out + CAPFIX_W * (vg - v)
            vel.append(out)
        if arm != "no_loop" and i in fp.POINTS:
            if arm == "cap_oracle":
                extra = list(oracle_prompts)
            else:
                pred = reader.ids_from_probs(torch.cat(probs))
                if arm == "cap_shuffled":
                    pred = pred[1:] + pred[:1]
                if arm == "cap_add":
                    pred = [[c for c in pred[k] if names[c].split("-")[0].lower() not in caps[k].lower()] for k in range(2)]
                lists = [list(dict.fromkeys(lists[k] + pred[k]))[:12] for k in range(2)]
                extra = [class_list_text(names, lists[k]) or "" for k in range(2)]
            if arm == "cap_guide":
                guide = backbone.text([f"{caps[k].rstrip('. ')}. {extra[k]}" if extra[k] else caps[k] for k in range(2)])
                z = solver.step(i, "rgb", torch.cat(vel), z)
                continue
            text = backbone.text([f"{caps[k].rstrip('. ')}. {extra[k]}" if extra[k] else caps[k] for k in range(2)])
        z = solver.step(i, "rgb", torch.cat(vel), z)
    if not torch.isfinite(z).all():
        raise FloatingPointError(f"{arm}: nonfinite samples")
    return torch.cat([backbone.decode(x) for x in z.split(1)]).cpu()


MULTI_ARMS = ("no_loop", "sample", "agree", "union", "depth_words")   # multi-twig reads, presence + seg (+ depth)


def _name(names, c):
    from twigs.data.preprocess import class_list_text
    return class_list_text(names, [c]).split(": ", 1)[-1]


@torch.no_grad()
def generate_pair_multi(backbone, head, rows, arm, names):
    """Reads combining twigs at fp.POINTS. agree: presence-sampled classes also present in the seg twig's map;
    union: presence-sampled plus seg-sampled classes; depth_words: presence-sampled classes tagged 'in the
    foreground/background' from the depth twig averaged over each class's seg region."""
    from twigs.rng import gen, hash64
    from twigs.sample.loop import ClassListLoop
    from twigs.sample.solvers import make_solver
    empty = backbone.text(["", ""])
    text = empty
    solver = make_solver("dpm2m", rows[0]["steps"], backbone.device, ["rgb"])
    z = torch.stack([torch.randn(backbone.shape, generator=gen(r["seed"])) for r in rows]).to(backbone.device)
    reader = ClassListLoop(None, torch.arange(2), torch.zeros(2, dtype=torch.long), torch.zeros(2, dtype=torch.bool),
                           torch.ones(2, dtype=torch.bool), names, backbone.encode, backbone.device,
                           read="sample", seed=hash64("multi", arm, rows[0]["image_id"]))
    lists, tags = [[], []], [{}, {}]
    for i, t in enumerate(solver.ts[:-1]):
        vel, reads = [], []
        for j, state in enumerate(z.split(1)):
            v, h = backbone.read(state, t.view(1), tuple(x[j:j + 1] for x in text))
            if arm != "no_loop" and i in fp.POINTS:
                tt = t.view(1)
                reads.append((head(h, tt).sigmoid().cpu(), SEG["head"](h, tt).softmax(1)[0].cpu(),
                              SEG["depth"](h, tt)[0, 0].float().cpu()))
            if text is not empty:
                u, _ = backbone.read(state, t.view(1), tuple(x[j:j + 1] for x in empty))
                v = u + fp.CFG * (v - u)
            vel.append(v)
        if arm != "no_loop" and i in fp.POINTS:
            prompts = []
            for k, (p, segp, dep) in enumerate(reads):
                pres = reader.ids_from_probs(p)[0]
                amax = segp.argmax(0)
                area = torch.bincount(amax.flatten(), minlength=segp.shape[0]).float() / amax.numel()
                if arm == "agree":
                    new = [c for c in pres if area[c] > 0.03]
                elif arm == "union":
                    new = pres + [c for c in reader.sample_layout_ids(segp) if c not in pres]
                else:
                    new = pres
                lists[k] = list(dict.fromkeys(lists[k] + new))[:12]
                if arm == "depth_words":
                    for c in lists[k]:
                        m = amax == c
                        if int(m.sum()) >= 4:
                            d = float(dep[m].mean())
                            tags[k][c] = " in the foreground" if d > 0.6 else (" in the background" if d < 0.35 else "")
                words = [_name(names, c) + tags[k].get(c, "") for c in lists[k]]
                prompts.append("a photo containing: " + ", ".join(words) if words else "a photo")
            text = backbone.text(prompts)
        z = solver.step(i, "rgb", torch.cat(vel), z)
    if not torch.isfinite(z).all():
        raise FloatingPointError(f"{arm}: nonfinite samples")
    return torch.cat([backbone.decode(x) for x in z.split(1)]).cpu()


import os
GUID_ARMS = tuple(os.environ.get("TB_GUID_ARMS", "pag,seg_attn,pag_sprout").split(","))   # training-free baselines; no_loop is shared with the main run
PERT = {"mode": None}
GUID_SCALE = float(os.environ.get("TB_GUID_SCALE", "3.0"))


def install_perturbation():
    """Patch PixelDiT's joint attention: PAG replaces image-image self-attention with identity (out_x = v_x);
    SEG (sigma -> inf) replaces every image query with the mean image query. Applied to the middle third of blocks."""
    import pixdit_core.pixeldit_t2i as pm
    if getattr(pm.MMDiTJointAttention, "_patched", False):
        return
    orig = pm.MMDiTJointAttention.forward

    def fwd(self, x, y, pos_img, pos_txt=None, attn_mask=None):
        mode = PERT["mode"] if getattr(self, "_pert_ok", False) else None
        if mode is None:
            return orig(self, x, y, pos_img, pos_txt, attn_mask)
        B, Nx, C = x.shape
        Ny = y.shape[1]
        qkv_x = self.qkv_x(x).reshape(B, Nx, 3, self.num_heads, C // self.num_heads).permute(2, 0, 1, 3, 4)
        qx, kx, vx = qkv_x[0], qkv_x[1], qkv_x[2]
        qx, kx = self.q_norm_x(qx), self.k_norm_x(kx)
        qkv_y = self.qkv_y(y).reshape(B, Ny, 3, self.num_heads, C // self.num_heads).permute(2, 0, 1, 3, 4)
        qy, ky, vy = qkv_y[0], qkv_y[1], qkv_y[2]
        qy, ky = self.q_norm_y(qy), self.k_norm_y(ky)
        qx, kx = pm.apply_rotary_emb(qx, kx, freqs_cis=pos_img)
        if pos_txt is not None:
            qy, ky = pm.apply_rotary_emb(qy, ky, freqs_cis=pos_txt)
        if mode == "seg_attn":
            qx = qx.mean(1, keepdim=True).expand_as(qx)
        qx, kx, vx, qy, ky, vy = (t.transpose(1, 2) for t in (qx, kx, vx, qy, ky, vy))
        out = F.scaled_dot_product_attention(torch.cat([qy, qx], 2), torch.cat([ky, kx], 2), torch.cat([vy, vx], 2),
                                             dropout_p=0.0, attn_mask=attn_mask)
        out_y, out_x = out[:, :, :Ny], out[:, :, Ny:]
        if mode == "pag":
            out_x = vx
        out_y = out_y.transpose(1, 2).reshape(B, Ny, C)
        out_x = out_x.transpose(1, 2).reshape(B, Nx, C)
        return self.proj_drop_x(self.proj_x(out_x)), self.proj_drop_y(self.proj_y(out_y))

    pm.MMDiTJointAttention.forward = fwd
    pm.MMDiTJointAttention._patched = True


@torch.no_grad()
def generate_pair_guid(backbone, head, rows, arm, names, oracle_prompts=None):
    """PAG / SEG guidance on the empty prompt: v = u + s (u - u_perturbed), s = 3. pag_sprout adds SPROUT's sampled
    presence loop on top: v = u + CFG (v_text - u) + s (u - u_perturbed)."""
    from twigs.rng import gen, hash64
    from twigs.sample.solvers import make_solver
    mode = "seg_attn" if arm == "seg_attn" else "pag"
    blocks = backbone.net.patch_blocks
    n = len(blocks)
    for b_i, blk in enumerate(blocks):
        blk.attn._pert_ok = n // 3 <= b_i < 2 * n // 3
    empty = backbone.text(["", ""])
    text = empty
    solver = make_solver("dpm2m", rows[0]["steps"], backbone.device, ["rgb"])
    z = torch.stack([torch.randn(backbone.shape, generator=gen(r["seed"])) for r in rows]).to(backbone.device)
    loop = None
    if arm == "pag_sprout":
        loop = fp.PresenceLoop(None, torch.arange(2), torch.zeros(2, dtype=torch.long), torch.zeros(2, dtype=torch.bool),
                               torch.ones(2, dtype=torch.bool), names, backbone.encode, backbone.device, mode="pred",
                               points=fp.POINTS, read="sample", seed=hash64("loop", rows[0]["image_id"]))
    for i, t in enumerate(solver.ts[:-1]):
        vel, probs = [], []
        for j, state in enumerate(z.split(1)):
            ej = tuple(x[j:j + 1] for x in empty)
            u, h = backbone.read(state, t.view(1), ej)
            PERT["mode"] = mode
            try:
                up, _ = backbone.read(state, t.view(1), ej)
            finally:
                PERT["mode"] = None
            v = u + GUID_SCALE * (u - up)
            if loop is not None:
                if i in fp.POINTS:
                    probs.append(head(h, t.view(1)).sigmoid().cpu())
                if text is not empty:
                    vt, _ = backbone.read(state, t.view(1), tuple(x[j:j + 1] for x in text))
                    v = v + fp.CFG * (vt - u)
            vel.append(v)
        if loop is not None and i in fp.POINTS:
            text = loop.compose(loop(i, None, probs=torch.cat(probs)), text)
        z = solver.step(i, "rgb", torch.cat(vel), z)
    if not torch.isfinite(z).all():
        raise FloatingPointError(f"{arm}: nonfinite samples")
    return torch.cat([backbone.decode(x) for x in z.split(1)]).cpu()


def generate_single(a, device, splits, arms, captions=None):
    """Single-GPU generation over all test ids, skipping images already on disk (resumable)."""
    import json
    from PIL import Image
    from twigs.data.preprocess import class_list_text
    from twigs.eval.manifest import finalize, fname, row
    ids, names = splits["splits"]["test"][:a.n_ids], splits["seg_names"]
    ds = fp.dataset(a.coco, "val", ids)
    rows, _ = finalize([row(i, 0, f"pixeldit_{arm}", "main", cfg=fp.CFG, kid=True) for arm in arms for i in ids])
    (a.out / "pixeldit_manifest.json").write_text(json.dumps({"rows": rows}))
    backbone, head = None, None
    todo = [k for k in range(0, len(ids), 2)
            if not all((a.out / "gen" / (fname(row(i, 0, f"pixeldit_{arm}", "main", cfg=fp.CFG)) + ".png")).exists()
                       for arm in arms for i in ids[k:k + 2])]
    print(f"{len(todo)} of {len(ids) // 2} pairs still to generate", flush=True)
    fp.report(phase="generate", of=len(todo), unit="pairs")
    for done, k in enumerate(todo, 1):
        if backbone is None:
            if a.mode == "guidance":
                install_perturbation()
            backbone = PixelDiTTB(device)
            head = fp.PresenceTwig(backbone.width).to(device).eval()
            head.load_state_dict(torch.load(a.out / "pixeldit_presence.pt", weights_only=True, map_location=device))
        oracle, caps = [], []
        for j in (k, k + 1):
            item = ds[j]
            area = (item["seg_frac"].float() * item["seg_valid"].float()).mean((1, 2))
            classes = [int(c) for c in area.argsort(descending=True) if area[c] > 0.01][:12]
            oracle.append(class_list_text(names, classes) or "a photo")
            if captions is not None:
                caps.append(captions[str(item["id"])][0])
        for arm in arms:
            pair = [row(i, 0, f"pixeldit_{arm}", "main", cfg=fp.CFG) for i in ids[k:k + 2]]
            if captions is not None:
                imgs = generate_pair_cap(backbone, head, pair, arm, names, oracle, caps)
            elif a.mode == "guidance":
                imgs = generate_pair_guid(backbone, head, pair, arm, names)
            elif a.mode == "multi":
                imgs = generate_pair_multi(backbone, head, pair, arm, names)
            else:
                imgs = generate_pair(backbone, head, pair, arm, names, oracle)
            for r, img in zip(pair, imgs):
                path = a.out / "gen" / (fname(r) + ".png")
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(img.permute(1, 2, 0).numpy()).save(path)
        fp.report(step=done)


def fetch(tag, step):
    from huggingface_hub import HfApi, hf_hub_download
    repo = f"{HfApi().whoami()['name']}/twigs-pixeldit-tb"
    return torch.load(hf_hub_download(repo, f"{tag}/ckpt_{step}.pt"), map_location="cpu", weights_only=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("train", "generate", "gen1", "refs", "score"))
    p.add_argument("--steps", type=int, default=15000, help="train: presence-twig updates (batch 32)")
    p.add_argument("--coco", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--kid", type=Path)
    p.add_argument("--tag", default="full")
    p.add_argument("--step", type=int, default=8000)
    p.add_argument("--n-ids", type=int, default=200, help="score only the first N frozen test ids (generation order)")
    p.add_argument("--mode", choices=("main", "caption", "multi", "guidance", "capfix"), default="main", help="caption: caption-conditioned arms")
    a = p.parse_args()
    a.backbone = "pixeldit"
    global ARMS
    if a.mode == "main" and os.environ.get("TB_MAIN_ARMS"):
        ARMS = tuple(os.environ["TB_MAIN_ARMS"].split(","))
        if a.stage not in ("generate", "gen1"):
            ARMS = ("no_loop",) + tuple(x for x in ARMS if x != "no_loop")
    if a.mode == "caption":
        ARMS = CAP_ARMS
    elif a.mode == "capfix":
        ARMS = CAPFIX_ARMS if a.stage in ("generate", "gen1") else ("no_loop",) + CAPFIX_ARMS
    elif a.mode == "multi":
        ARMS = MULTI_ARMS
    elif a.mode == "guidance":
        # generation makes only the guidance arms; scoring also reads the shared
        # no_loop / sample images (linked in from the main run) as baselines
        ARMS = GUID_ARMS if a.stage in ("generate", "gen1") else ("no_loop", "sample") + GUID_ARMS
    p1k.ARMS = ARMS
    splits = fp.checked_splits(a.coco)
    if a.stage in ("refs", "score") and a.n_ids < len(splits["splits"]["test"]):
        import json
        keep = splits["splits"]["test"][:a.n_ids]
        splits["splits"]["test"] = keep
        man = a.out / "pixeldit_manifest.json"
        rows = json.loads(man.read_text())["rows"]
        rows = [r for r in rows if r["image_id"] in set(keep)]
        missing = [r for r in rows if not (a.out / "gen" / (fp.fname(r) + ".png")).exists()]
        assert not missing, f"{len(missing)} images missing for the first {a.n_ids} ids"
        man.write_text(json.dumps({"rows": rows}))
        fp.checked_splits = lambda _c: splits
        print(f"scoring the first {a.n_ids} test ids ({len(rows)} images)", flush=True)
    if a.stage == "score":
        p1k.score(a, splits)
        return
    if a.stage == "refs":
        import sys
        sys.argv = [sys.argv[0], "refs", "--coco", str(a.coco), "--out", str(a.out)]
        p1k.main()
        return
    ck = fetch(a.tag, a.step)
    SEG["ckpt"] = ck
    print(f"checkpoint {a.tag}/ckpt_{a.step}: step {ck['step']}, cfg {ck['cfg']}", flush=True)
    p1k.RES = ck["cfg"]["res"]
    a.out.mkdir(parents=True, exist_ok=True)
    torch.save({k[9:]: v for k, v in ck["heads"].items() if k.startswith("presence.")}, a.out / "pixeldit_presence.pt")
    if os.environ.get("TB_PRESENCE") and a.stage != "train":
        import shutil
        shutil.copy(os.environ["TB_PRESENCE"], a.out / "pixeldit_presence.pt")
        print(f"presence twig replaced by {os.environ['TB_PRESENCE']}", flush=True)
    if a.stage == "gen1":
        import json
        device = torch.device("cuda", 0)
        caps = None
        if a.mode in ("caption", "capfix"):
            caps = {str(r["id"]): r["captions"] for r in json.loads((a.coco / "meta_val.json").read_text())}
        generate_single(a, device, splits, ARMS, caps)
        return
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl")
    if a.stage == "train":
        # Fresh presence twig on the frozen trunk (LoRA trunk unchanged; only the twig trains).
        fp.STEPS = a.steps
        fp.FrozenBackbone = lambda name, dev: PixelDiTTB(dev)
        a.backbone = "pixeldit_long"
        try:
            fp.train(a, device, rank)
        finally:
            dist.destroy_process_group()
        return
    fp.ARMS = ARMS
    fp.FrozenBackbone = lambda name, dev: PixelDiTTB(dev)
    fp.generate_pair = generate_pair
    try:
        fp.generate(a, device, rank, splits)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
