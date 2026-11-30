#!/usr/bin/env bash
# PixelDiT twig+residual model on Sana's unconditional suite. Needs one node with 4 identical 2080 Ti / RTX 3080.
set -euo pipefail
if command -v nvidia-smi >/dev/null; then
    names=$(nvidia-smi --query-gpu=name --format=csv,noheader)
    printf 'GPUs: %s\n' "$(printf '%s' "$names" | tr '\n' ';')"
    if printf '%s\n' "$names" | grep -qvE '2080 Ti|RTX 3080'; then echo "Unsupported GPU; refusing to start" >&2; exit 1; fi
    if [[ "$(printf '%s\n' "$names" | sort -u | wc -l)" -gt 1 ]]; then echo "Mixed GPU models; refusing to start" >&2; exit 1; fi
    [[ "$(printf '%s\n' "$names" | wc -l)" -ge 4 ]] || { echo "Need 4 GPUs" >&2; exit 1; }
fi
root="${TWIGS_ADA_ROOT:-/scratch/$USER/frozen-presence}"
assets="${TWIGS_RESIDUAL_ASSETS:-$HOME/pixeldit-residual-assets}"
ckpt="$assets/residual_final.pt"
for f in pixeldit_t2i_v1.pth ann.zip pan.zip full-coco.tar residual_final.pt; do
    [[ -s "$assets/$f" ]] || { echo "Missing asset $assets/$f" >&2; exit 1; }
done
export PIXELDIT_WEIGHTS="$assets/pixeldit_t2i_v1.pth"
bash scripts/ada/frozen_presence.sh --setup-only
export HF_HOME="$root/hf" OMP_NUM_THREADS=2 NCCL_P2P_DISABLE=1 PYTHONUNBUFFERED=1 PYTHONPATH="$PWD"
python="$root/venv/bin/python"
coco="$root/compare-coco"
out="$PWD/compare_outputs"
kid="$root/compare-kid"
mkdir -p "$coco" "$out" "$kid"
echo '::orx:: {"phase":"data"}'
if [[ ! -f "$coco/.ready" ]]; then
    tar -xf "$assets/full-coco.tar" -C "$coco"
    unzip -qo "$assets/ann.zip" 'annotations/captions_*' 'annotations/instances_*' -d "$coco"
    unzip -qo "$assets/pan.zip" -d "$coco"
    "$python" -m scripts.ada.compare_eval prepare --coco "$coco" --out "$out"
    touch "$coco/.ready"
fi
"$python" -m torch.distributed.run --standalone --nproc-per-node=4 -m scripts.ada.compare_eval \
    generate --coco "$coco" --out "$out" --ckpt "$ckpt"
"$python" -m scripts.ada.compare_eval score --coco "$coco" --out "$out" --kid "$kid"
cat "$out/summary.json"
