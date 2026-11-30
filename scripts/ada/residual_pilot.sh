#!/usr/bin/env bash
set -euo pipefail
# Fail within seconds, before the long setup, if any visible GPU is not a 2080 Ti or RTX 3080 (never a 1080).
if command -v nvidia-smi >/dev/null; then
    names=$(nvidia-smi --query-gpu=name --format=csv,noheader)
    printf 'GPUs: %s\n' "$(printf '%s' "$names" | tr '\n' ';')"
    if printf '%s\n' "$names" | grep -qvE '2080 Ti|RTX 3080'; then
        echo "Unsupported GPU on this node; refusing to start" >&2
        exit 1
    fi
    if [[ "$(printf '%s\n' "$names" | sort -u | wc -l)" -gt 1 ]]; then
        echo "Mixed GPU models on this node (an RTX 3080 faulted next to 2080 Tis before); refusing to start" >&2
        exit 1
    fi
fi
root="${TWIGS_ADA_ROOT:-/scratch/$USER/frozen-presence}"
out="$PWD/residual_outputs"
coco="$root/residual-coco"
train_count=1024
val_count=32
val_split=pilot
steps=100
deadline=0
seed=0 twig_lr=3e-4 adapter_lr=3e-4 nproc=1
if [[ -f scripts/ada/residual_full.conf ]]; then
    source scripts/ada/residual_full.conf
    if [[ "$seed" == auto ]]; then
        seed=$(python3 -c "import os; print(int((os.environ.get('ORX_RUN_ID') or '0')[:8], 16) % 1000000)")
    fi
    printf 'Seed %s, twig_lr %s, adapter_lr %s, %s GPU(s)\n' "$seed" "$twig_lr" "$adapter_lr" "$nproc"
    coco="$root/residual-coco-full"
    pilot_dir="$PWD/../../$pilot_run"
    rate=$(python3 scripts/ada/residual_pilot_gate.py "$pilot_dir")
    # Keep 20 minutes inside the allocation for checkpointing and validation.
    allocation_cap=$(( $(date +%s) + 18 * 3600 ))
    scheduler_end=${SLURM_JOB_END_TIME:-$allocation_cap}
    deadline=$(( (scheduler_end < allocation_cap ? scheduler_end : allocation_cap) - 20 * 60 ))
fi
data_args=(--train-count "$train_count" --val-count "$val_count" --val-split "$val_split")
ready="$coco/.${train_count}-${val_split}-${val_count}-ready"
mkdir -p "$out" "$coco"
export TWIGS_OUTPUT="$out"
assets="${TWIGS_RESIDUAL_ASSETS:-$HOME/pixeldit-residual-assets}"
for name in pixeldit_t2i_v1.pth ann.zip pan.zip; do
    if [[ ! -s "$assets/$name" ]]; then
        printf 'Required Ada asset is unavailable: %s\n' "$assets/$name" >&2
        exit 1
    fi
done
export PIXELDIT_WEIGHTS="$assets/pixeldit_t2i_v1.pth"
bash scripts/ada/frozen_presence.sh --setup-only
export HF_HOME="$root/hf" OMP_NUM_THREADS=2 NCCL_P2P_DISABLE=1 PYTHONUNBUFFERED=1
python="$root/venv/bin/python"
printf '::orx:: {"phase":"data","of":%s,"unit":"images"}\n' "$((train_count + val_count))"
if [[ ! -f "$ready" ]]; then
    if [[ "$train_count" == 15000 && "$val_split" == test && "$val_count" == 200 && -s "$assets/full-coco.tar" ]]; then
        tar -xf "$assets/full-coco.tar" -C "$coco"
        "$python" -c 'from pathlib import Path; import sys; from scripts.ada.frozen_presence import checked_splits; checked_splits(Path(sys.argv[1]))' "$coco"
        printf '::orx:: {"step":%s}\n' "$((train_count + val_count))"
    else
        unzip -qo "$assets/ann.zip" 'annotations/captions_*' 'annotations/instances_*' -d "$coco"
        unzip -qo "$assets/pan.zip" -d "$coco"
        "$python" -m scripts.ada.residual_pilot prepare --coco "$coco" --out "$out" "${data_args[@]}"
    fi
    touch "$ready"
else
    printf '::orx:: {"step":%s}\n' "$((train_count + val_count))"
fi
# Persistent (shared) checkpoint so an in-script retry or a relaunch resumes instead of starting over.
ckpt_key="lr${twig_lr}-${adapter_lr}-s${seed}-n${nproc}"
export TWIGS_CKPT_DIR="${TWIGS_CKPT_ROOT:-$HOME/twigs-full-ckpt}/$ckpt_key"
mkdir -p "$TWIGS_CKPT_DIR"
calc_steps() {
    "$python" -c 'import sys,time; rate, deadline = map(float, sys.argv[1:]); print(int(0.9 * max(deadline - time.time(), 0) / rate))' "$rate" "$deadline"
}
attempt=1
while true; do
    if [[ -n "${pilot_run:-}" ]]; then
        steps=$(calc_steps)
        if (( steps < 1 )); then
            echo "No training time remains" >&2
            exit 1
        fi
        printf 'Pilot calibration: %s seconds/update; attempt %s targets %s updates (checkpoint dir %s)\n' "$rate" "$attempt" "$steps" "$TWIGS_CKPT_DIR"
    fi
    if "$python" -m torch.distributed.run --standalone --nproc-per-node="$nproc" -m scripts.ada.residual_pilot \
        run --coco "$coco" --out "$out" --steps "$steps" --deadline "$deadline" "${data_args[@]}" \
        --seed "$seed" --twig-lr "$twig_lr" --adapter-lr "$adapter_lr"; then
        break
    fi
    if (( attempt >= 3 )); then
        echo "Training failed after $attempt attempts" >&2
        exit 1
    fi
    attempt=$((attempt + 1))
    echo "Training crashed; retrying from the last checkpoint in 30 s"
    sleep 30
done
