#!/usr/bin/env bash
# Twig self-prompting on PixelDiT at 1024 px + Sana-suite scoring. One node, 4 identical 2080 Ti / RTX 3080.
set -euo pipefail
names=$(nvidia-smi --query-gpu=name --format=csv,noheader)
printf 'GPUs: %s\n' "$(printf '%s' "$names" | tr '\n' ';')"
printf '%s\n' "$names" | grep -qvE '2080 Ti|RTX 3080' && { echo "Unsupported GPU" >&2; exit 1; }
[[ "$(printf '%s\n' "$names" | sort -u | wc -l)" -eq 1 && "$(printf '%s\n' "$names" | wc -l)" -ge 4 ]] || { echo "Need 4 identical GPUs" >&2; exit 1; }
root="${TWIGS_ADA_ROOT:-/scratch/$USER/frozen-presence}"
assets="${TWIGS_RESIDUAL_ASSETS:-$HOME/pixeldit-residual-assets}"
export PIXELDIT_WEIGHTS="$assets/pixeldit_t2i_v1.pth"
bash scripts/ada/frozen_presence.sh --setup-only
export HF_HOME="$root/hf" PIXELDIT_SOURCE="$root/PixelDiT" OMP_NUM_THREADS=2 NCCL_P2P_DISABLE=1 PYTHONUNBUFFERED=1 PYTHONPATH="$PWD"
python="$root/venv/bin/python"
coco="$root/compare-coco"; kid="$root/compare-kid"
out="$HOME/twigs-presence1k"          # persistent: a relaunch skips the trained twig
mkdir -p "$coco" "$kid" "$out"
echo '::orx:: {"phase":"data"}'
if [[ ! -f "$coco/.ready" ]]; then
    tar -xf "$assets/full-coco.tar" -C "$coco"
    unzip -qo "$assets/ann.zip" 'annotations/captions_*' 'annotations/instances_*' -d "$coco"
    unzip -qo "$assets/pan.zip" -d "$coco"
    "$python" -m scripts.ada.compare_eval prepare --coco "$coco" --out "$out"
    touch "$coco/.ready"
fi
echo '::orx:: {"phase":"train_presence","of":3000,"unit":"steps"}'
"$python" -m torch.distributed.run --standalone --nproc-per-node=4 -m scripts.ada.presence1k train --coco "$coco" --out "$out" --steps 3000
echo '::orx:: {"phase":"generate","of":100,"unit":"pairs"}'
"$python" -m torch.distributed.run --standalone --nproc-per-node=4 -m scripts.ada.presence1k generate --coco "$coco" --out "$out"
"$python" -m scripts.ada.presence1k refs --coco "$coco" --out "$out"
"$python" -m scripts.ada.presence1k score --coco "$coco" --out "$out" --kid "$kid"
cp "$out/summary.json" "$PWD/summary.json"; cat "$out/summary.json"
