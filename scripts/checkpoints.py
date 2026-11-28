"""Share the trained weights on the Hugging Face Hub and get them back in the layout the code expects.

The base models (Sana-0.6B, Wan 2.1 VACE-1.3B) stay frozen; only our LoRA adapters, condition encoders and twig heads
are released. Each checkpoint is stored as weights-only safetensors with its training config in the file metadata
(no optimizer / data-stream state, no pickle).

  export  RUNS_DIR OUT_DIR      .pt checkpoints under RUNS_DIR  ->  OUT_DIR/{image,video}/*.safetensors
  fetch   RUNS_DIR [--repo ID]  download from the Hub and rebuild RUNS_DIR/<run>/<file>.pt, ready for twigs.cli

usage: python scripts/checkpoints.py fetch RUNS            # then pass RUNS as --runs / in the eval specs
"""
import argparse
import json
import os

import torch
from safetensors.torch import load_file, save_file

REPO = "Aryama/diffusion-twigs-image-video"
# hub file -> (path under RUNS, weight section in the .pt dict, description)
FILES = {
    "image/H6_sana_lora.safetensors": ("train/main_H6/ckpt_6000.pt", "model",
                                       "H6 conditional image model: Sana-0.6B LoRA r8 + seg/depth/box encoders, class-list prompts"),
    "image/TB_sana_lora_twigs.safetensors": ("train/R5_TB/ckpt_6000.pt", "model",
                                             "T-B trunk for the twig loop: Sana-0.6B LoRA r8 + seg/depth twig heads (stop-grad)"),
    "image/presence_twig.safetensors": ("train/R5_presence_TB_long/presence_15000.pt", "head",
                                        "class-presence twig (133 COCO-panoptic classes) on frozen T-B features, 15k steps"),
    "video/W1_wan_vace_lora.safetensors": ("wan/W1/ckpt_3000.pt", "model",
                                           "W1 next-frame editor: Wan 2.1 VACE-1.3B LoRA r32, 3k steps"),
    "video/VT_silhouette_twig.safetensors": ("wan/VT_twig/twig_1000.pt", "head",
                                             "V-T silhouette twig: reads x0-hat at step 1 + pose skeleton + edit text (FiLM)"),
}
_SCRATCH = "/scratch/aryama.murthy/twigs/runs/"


def _relpaths(o):
    """Absolute cluster paths in configs -> 'RUNS/...' so the metadata carries no machine-specific prefix."""
    if isinstance(o, str):
        return o.replace(_SCRATCH, "RUNS/")
    if isinstance(o, dict):
        return {k: _relpaths(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_relpaths(v) for v in o]
    return o


def export(runs, out):
    for hub, (rel, sec, desc) in FILES.items():
        sd = torch.load(os.path.join(runs, rel), map_location="cpu", weights_only=True)
        w = {k: v.contiguous() for k, v in sd[sec].items()}
        extra = {k: v for k, v in sd.items() if k not in (sec, "opt", "streams", "perm", "pos")}
        meta = {"format": "twigs-v1", "section": sec, "runs_path": rel, "description": desc,
                "extra": json.dumps(_relpaths(extra))}
        dst = os.path.join(out, hub)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        save_file(w, dst, metadata=meta)
        print(f"{hub}: {len(w)} tensors, {os.path.getsize(dst) / 2**20:.1f} MB")


def rebuild(path):
    """safetensors -> the dict the loaders read ({'model'|'head': tensors, 'cfg': ..., 'step': ...})."""
    from safetensors import safe_open
    with safe_open(path, "pt") as f:
        meta = f.metadata()
    assert meta.get("format") == "twigs-v1", f"{path}: not a twigs checkpoint"
    return {meta["section"]: load_file(path), **json.loads(meta["extra"])}, meta["runs_path"]


def fetch(runs, repo):
    from huggingface_hub import hf_hub_download
    for hub in FILES:
        sd, rel = rebuild(hf_hub_download(repo, hub))
        dst = os.path.join(runs, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        torch.save(sd, dst)
        print(f"{hub} -> {dst}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export"); e.add_argument("runs"); e.add_argument("out")
    f = sub.add_parser("fetch"); f.add_argument("runs"); f.add_argument("--repo", default=REPO)
    a = ap.parse_args()
    export(a.runs, a.out) if a.cmd == "export" else fetch(a.runs, a.repo)


if __name__ == "__main__":
    main()
