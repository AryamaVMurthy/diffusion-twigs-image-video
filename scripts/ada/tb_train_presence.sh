#!/usr/bin/env bash
# Longer presence twig on the frozen PixelDiT T-B trunk, then SPROUT (sampled, top-3) on the 200 test ids and scoring.
# One node, 4 identical 2080 Ti / RTX 3080. Trunk weights are never updated.
set -euo pipefail
names=$(nvidia-smi --query-gpu=name --format=csv,noheader)
printf 'GPUs: %s\n' "$(printf '%s' "$names" | tr '\n' ';')"
printf '%s\n' "$names" | grep -qvE '2080 Ti|RTX 3080' && { echo "Unsupported GPU" >&2; exit 1; }
[[ "$(printf '%s\n' "$names" | wc -l)" -ge 4 ]] || { echo "Need 4 GPUs" >&2; exit 1; }
root="${TWIGS_ADA_ROOT:-/scratch/$USER/frozen-presence}"
assets="${TWIGS_RESIDUAL_ASSETS:-$HOME/pixeldit-residual-assets}"
export PIXELDIT_WEIGHTS="$assets/pixeldit_t2i_v1.pth"
bash scripts/ada/frozen_presence.sh --setup-only
export HF_HOME="$root/hf" PIXELDIT_SOURCE="$root/PixelDiT" OMP_NUM_THREADS=2 NCCL_P2P_DISABLE=1 PYTHONUNBUFFERED=1 PYTHONPATH="$PWD"
python="$root/venv/bin/python"
coco="$root/compare-coco"; kid="$root/compare-kid"
out="$HOME/twigs-tb-long"; steps="${TB_TWIG_STEPS:-15000}"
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
twig="$out/pixeldit_long_presence.pt"
if [[ ! -f "$twig" ]]; then
    echo "::orx:: {\"phase\":\"train\",\"of\":$steps}"
    "$python" -m torch.distributed.run --standalone --nproc-per-node=4 -m scripts.ada.tb_eval train --coco "$coco" --out "$out" --steps "$steps"
fi
cp "$twig" "$PWD/pixeldit_long_presence.pt"
echo '::orx:: {"phase":"generate"}'
export TB_PRESENCE="$twig" TB_MAIN_ARMS="sample,topk"
"$python" -m torch.distributed.run --standalone --nproc-per-node=4 -m scripts.ada.tb_eval generate --coco "$coco" --out "$out"
mkdir -p "$out/gen/main"; ln -sfn "$HOME/twigs-tb-eval/gen/main/pixeldit_no_loop-cfg3" "$out/gen/main/pixeldit_no_loop-cfg3"
"$python" - "$out" "$HOME/twigs-tb-eval" <<'PY'
import json, sys
out, ref = sys.argv[1], sys.argv[2]
add = [r for r in json.load(open(f"{ref}/manifest.json"))["rows"] if r["variant"] == "pixeldit_no_loop"]
m = json.load(open(f"{out}/pixeldit_manifest.json"))
rows = [r for r in m["rows"] if r["variant"] != "pixeldit_no_loop"] + add
for i, r in enumerate(rows): r["row"] = i
json.dump({"rows": rows}, open(f"{out}/pixeldit_manifest.json", "w")); json.dump({"rows": rows}, open(f"{out}/manifest.json", "w"))
PY
echo '::orx:: {"phase":"score"}'
"$python" -m scripts.ada.tb_eval refs --coco "$coco" --out "$out" --n-ids 200
"$python" -m scripts.ada.tb_eval score --coco "$coco" --out "$out" --kid "$kid" --n-ids 200
cp "$out/summary.json" "$PWD/summary.json"; cat "$out/summary.json"
