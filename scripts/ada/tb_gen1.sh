#!/usr/bin/env bash
# Single-GPU, resumable generation for the PixelDiT SPROUT eval. $1 = main (remaining test ids) | caption (caption-conditioned arms).
set -euo pipefail
mode="${1:-main}"
names=$(nvidia-smi --query-gpu=name --format=csv,noheader); echo "GPUs: $names"
printf "%s\n" "$names" | grep -qvE "2080 Ti|RTX 3080" && { echo "Unsupported GPU" >&2; exit 1; }
root="${TWIGS_ADA_ROOT:-/scratch/$USER/frozen-presence}"
assets="${TWIGS_RESIDUAL_ASSETS:-$HOME/pixeldit-residual-assets}"
export PIXELDIT_WEIGHTS="$assets/pixeldit_t2i_v1.pth"
bash scripts/ada/frozen_presence.sh --setup-only
export HF_HOME="$root/hf" PIXELDIT_SOURCE="$root/PixelDiT" OMP_NUM_THREADS=2 NCCL_P2P_DISABLE=1 PYTHONUNBUFFERED=1 PYTHONPATH="$PWD"
python="$root/venv/bin/python"
coco="$root/compare-coco"; kid="$root/compare-kid"
out="$HOME/twigs-tb-eval"; [[ $mode == caption ]] && out="$HOME/twigs-tb-caption"; [[ $mode == multi ]] && out="$HOME/twigs-tb-multi"; [[ $mode == guidance ]] && out="$HOME/twigs-tb-guidance"
out="${TB_OUT:-$out}"
mkdir -p "$coco" "$kid" "$out"
echo '::orx:: {"phase":"data"}'
if [[ ! -f "$coco/.ready" ]]; then
    tar -xf "$assets/full-coco.tar" -C "$coco"
    unzip -qo "$assets/ann.zip" 'annotations/captions_*' 'annotations/instances_*' -d "$coco"
    unzip -qo "$assets/pan.zip" -d "$coco"
    "$python" -m scripts.ada.compare_eval prepare --coco "$coco" --out "$out"
    touch "$coco/.ready"
fi
[[ -n "${HF_TOKEN:-}" ]] || { echo "HF_TOKEN is not set" >&2; exit 1; }
"$python" -m scripts.ada.tb_eval gen1 --coco "$coco" --out "$out" --mode "$mode" --n-ids "${2:-200}"
echo "generation done: $(find "$out/gen" -name '*.png' | wc -l) images in $out"
