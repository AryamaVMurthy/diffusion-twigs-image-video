#!/usr/bin/env bash
set -euo pipefail
names=$(nvidia-smi --query-gpu=name --format=csv,noheader); printf 'GPUs: %s\n' "$(printf '%s' "$names" | tr '\n' ';')"
printf '%s\n' "$names" | grep -qvE '2080 Ti|RTX 3080' && { echo "Unsupported GPU" >&2; exit 1; }
root="${TWIGS_ADA_ROOT:-/scratch/$USER/frozen-presence}"
assets="${TWIGS_RESIDUAL_ASSETS:-$HOME/pixeldit-residual-assets}"
export PIXELDIT_WEIGHTS="$assets/pixeldit_t2i_v1.pth"
bash scripts/ada/frozen_presence.sh --setup-only
export HF_HOME="$root/hf" PIXELDIT_SOURCE="$root/PixelDiT" PYTHONPATH="$PWD" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
py="$root/venv/bin/python"; coco="$root/compare-coco"; kid="$root/compare-kid"; out="$HOME/twigs-pilots-ab"
echo '::orx:: {"phase":"data"}'
if [[ ! -f "$coco/.ready" ]]; then
    mkdir -p "$coco"; tar -xf "$assets/full-coco.tar" -C "$coco"
    unzip -qo "$assets/ann.zip" 'annotations/captions_*' 'annotations/instances_*' -d "$coco"; unzip -qo "$assets/pan.zip" -d "$coco"
    "$py" -m scripts.ada.compare_eval prepare --coco "$coco" --out "$out"; touch "$coco/.ready"
fi
if [[ "$(ls "$kid" 2>/dev/null | wc -l)" -lt 1000 ]]; then
    mkdir -p "$kid"; "$py" -c "import json,sys; from twigs.data.preprocess import save_kid_crops; save_kid_crops(sys.argv[1], json.load(open(sys.argv[1]+'/meta_kid.json')), sys.argv[2], workers=4)" "$coco" "$kid"
fi
if [[ "$(ls "$out/gen" 2>/dev/null | wc -l)" -ge 300 ]]; then echo "generation already done; scoring only"; else "$py" -m scripts.ada.pilots_ab generate "$coco" "$out"; fi
"$py" -m scripts.ada.pilots_ab score "$coco" "$out" "$kid"
cp "$out/summary.json" summary.json; cat summary.json | head -50
