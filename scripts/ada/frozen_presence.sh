#!/usr/bin/env bash
#SBATCH --partition=u22
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --constraint=2080ti
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=40G
#SBATCH --time=2-00:00:00
set -euo pipefail
cd "$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
export PATH="$HOME/.local/bin:$PATH"
export UV_CONCURRENT_DOWNLOADS=4 UV_CONCURRENT_BUILDS=2
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2
export NCCL_P2P_DISABLE=1

setup_only=false
if [[ "${1:-}" == "--setup-only" ]]; then setup_only=true; fi
if ! "$setup_only"; then
    : "${SLURM_JOB_ID:?Run inside the Ada Slurm allocation}"
    test "$(nvidia-smi --query-gpu=name --format=csv,noheader | grep -c '2080 Ti')" -ge 4
fi

root="${TWIGS_ADA_ROOT:-/scratch/$USER/frozen-presence}"
mkdir -p "$root"
export HF_HOME="${HF_HOME:-$root/hf}"
export UV_CACHE_DIR="$root/uv-cache"
export PIXELDIT_SOURCE="$root/PixelDiT"
staged_weights="/share1/$USER/models/pixeldit-frozen/pixeldit_t2i_v1.pth"
if [[ -f "$staged_weights" && -z "${PIXELDIT_WEIGHTS:-}" ]]; then
    export PIXELDIT_WEIGHTS="$staged_weights"
fi
coco="${TWIGS_COCO:-$root/coco}"
staged_annotations="/share1/$USER/frozen-presence-coco-zips"
out="${TWIGS_OUTPUT:-$PWD/frozen_presence_outputs}"
mkdir -p "$out/refs"
revision=f7d7c35f71893d81c6e71d2576ea80601a1e8529
report() { printf '::orx:: %s\n' "$1"; }
report '{"phase":"setup"}'
if [[ ! -d "$PIXELDIT_SOURCE/.git" ]]; then
    git clone https://github.com/NVlabs/PixelDiT "$PIXELDIT_SOURCE"
fi
git -C "$PIXELDIT_SOURCE" checkout --detach "$revision"
[[ -x "$root/venv/bin/python" ]] || uv venv --python 3.12 "$root/venv"
python="$root/venv/bin/python"
uv pip install --python "$python" --index-url https://download.pytorch.org/whl/cu126 torch==2.14.1 torchvision==0.29.1
uv pip install --python "$python" -r requirements.txt "$PIXELDIT_SOURCE"
"$python" -m scripts.ada.frozen_presence --help >/dev/null
if "$setup_only"; then exit 0; fi

report '{"phase":"data"}'
python_entry=( -m scripts.ada.frozen_presence )
if [[ ! -f "$coco/.frozen_presence_ready" ]]; then
    if [[ ! -f "$coco/splits.json" || -z "${TWIGS_COCO:-}" ]]; then
        if [[ -f "$staged_annotations/ann.zip" && -f "$staged_annotations/pan.zip" ]]; then
            mkdir -p "$coco"
            unzip -q -o "$staged_annotations/ann.zip" 'annotations/captions_*' 'annotations/instances_*' -d "$coco"
            unzip -q -o "$staged_annotations/pan.zip" -d "$coco"
        fi
        "$python" "${python_entry[@]}" prepare --coco "$coco" --out "$out"
    fi
    touch "$coco/.frozen_presence_ready"
fi
for backbone in sana pixeldit; do
    report "{\"phase\":\"train_$backbone\",\"of\":15000,\"unit\":\"steps\"}"
    "$python" -m torch.distributed.run --standalone --nproc-per-node=4 "${python_entry[@]}" train \
        --backbone "$backbone" --coco "$coco" --out "$out"
    report "{\"phase\":\"generate_$backbone\",\"of\":100,\"unit\":\"pairs\"}"
    "$python" -m torch.distributed.run --standalone --nproc-per-node=4 "${python_entry[@]}" generate \
        --backbone "$backbone" --coco "$coco" --out "$out"
done
report '{"phase":"score"}'
"$python" "${python_entry[@]}" score --coco "$coco" --out "$out"
