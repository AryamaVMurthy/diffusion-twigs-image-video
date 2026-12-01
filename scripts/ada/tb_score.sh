#!/usr/bin/env bash
# Trained PixelDiT T-B (Modal LoRA + 3 twigs) head-to-head vs Sana T-B + Sana-suite scoring. One node, 4 identical 2080 Ti / RTX 3080.
set -euo pipefail
names=$(nvidia-smi --query-gpu=name --format=csv,noheader)
printf 'GPUs: %s\n' "$(printf '%s' "$names" | tr '\n' ';')"
printf '%s\n' "$names" | grep -qvE '2080 Ti|RTX 3080' && { echo "Unsupported GPU" >&2; exit 1; }
[[ "$(printf '%s\n' "$names" | sort -u | wc -l)" -eq 1 && "$(printf '%s\n' "$names" | wc -l)" -ge 3 ]] || { echo "Need 3+ identical GPUs" >&2; exit 1; }
root="${TWIGS_ADA_ROOT:-/scratch/$USER/frozen-presence}"
assets="${TWIGS_RESIDUAL_ASSETS:-$HOME/pixeldit-residual-assets}"
export PIXELDIT_WEIGHTS="$assets/pixeldit_t2i_v1.pth"
bash scripts/ada/frozen_presence.sh --setup-only
export HF_HOME="$root/hf" PIXELDIT_SOURCE="$root/PixelDiT" OMP_NUM_THREADS=2 NCCL_P2P_DISABLE=1 PYTHONUNBUFFERED=1 PYTHONPATH="$PWD"
python="$root/venv/bin/python"
coco="$root/compare-coco"; kid="$root/compare-kid"
mode="${1:-main}"; out="${2:-$HOME/twigs-tb-eval}"; nids="${3:-200}"
mkdir -p "$coco" "$kid" "$out"
echo '::orx:: {"phase":"data"}'
if [[ ! -f "$coco/.ready" ]]; then
    tar -xf "$assets/full-coco.tar" -C "$coco"
    unzip -qo "$assets/ann.zip" 'annotations/captions_*' 'annotations/instances_*' -d "$coco"
    unzip -qo "$assets/pan.zip" -d "$coco"
    "$python" -m scripts.ada.compare_eval prepare --coco "$coco" --out "$out"
    touch "$coco/.ready"
fi
echo '::orx:: {"phase":"score"}'
"$python" -m scripts.ada.tb_eval refs --coco "$coco" --out "$out" --n-ids "$nids" --mode "$mode"
"$python" -m scripts.ada.tb_eval score --coco "$coco" --out "$out" --kid "$kid" --n-ids "$nids" --mode "$mode"
cp "$out/summary.json" "$PWD/summary.json"; cat "$out/summary.json"
python3 - "$out/scores.csv" <<'PY' || true
import sys, pandas as pd
df = pd.read_csv(sys.argv[1]); cols = [c for c in df.columns if c in ("clip", "clip_score", "clipscore", "vlm_legible", "iqa_quality", "unrecognisable_frac")]
print(df.groupby("variant")[cols].mean().round(4).to_string())
PY
