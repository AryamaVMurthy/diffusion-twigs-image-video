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


def fetch(tag, step):
    from huggingface_hub import HfApi, hf_hub_download
    repo = f"{HfApi().whoami()['name']}/twigs-pixeldit-tb"
    return torch.load(hf_hub_download(repo, f"{tag}/ckpt_{step}.pt"), map_location="cpu", weights_only=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("generate", "refs", "score"))
    p.add_argument("--coco", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--kid", type=Path)
    p.add_argument("--tag", default="full")
    p.add_argument("--step", type=int, default=8000)
    p.add_argument("--n-ids", type=int, default=200, help="score only the first N frozen test ids (generation order)")
    a = p.parse_args()
    a.backbone = "pixeldit"
    p1k.ARMS = ARMS
    splits = fp.checked_splits(a.coco)
    if a.stage != "generate" and a.n_ids < len(splits["splits"]["test"]):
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
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl")
    fp.ARMS = ARMS
    fp.FrozenBackbone = lambda name, dev: PixelDiTTB(dev)
    fp.generate_pair = generate_pair
    try:
        fp.generate(a, device, rank, splits)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
