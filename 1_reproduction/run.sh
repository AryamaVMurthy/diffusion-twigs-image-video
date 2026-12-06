#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
report() { printf '::orx:: %s\n' "$1"; }

report '{"phase":"setup"}'
reference="$HOME/diffusion_proj/diffusion-twigs-reproduction"
checkpoint="$HOME/jodo-qm9-reference/alpha-mu-checkpoint_50.pth"
data="$reference/data/QM9"
py="$reference/.venv/bin/python"
out="$HOME/qm9-twigs-runs/${ORX_RUN_ID:?}"
mkdir -p "$out"
test -x "$py"
if [[ ! -s "$checkpoint" ]]; then
  echo "Waiting for the published JODO checkpoint to finish staging on ADA"
  for ((waited=0; waited<720; waited++)); do
    [[ -s "$checkpoint" ]] && break
    sleep 10
  done
fi
test -s "$checkpoint"
scratch="/scratch/$USER/qm9-twigs-$ORX_RUN_ID"
mkdir -p "$scratch"
cp "$checkpoint" "$scratch/"
checkpoint="$scratch/${checkpoint##*/}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"$py" - <<'PYTHON'
import torch

devices = [torch.cuda.get_device_properties(i) for i in range(torch.cuda.device_count())]
print("Allocated CUDA devices:", [(d.name, d.total_memory) for d in devices], flush=True)
if len(devices) != 4 or any(
    d.major < 7 or d.total_memory < 10.5 * 1024**3 for d in devices
):
    raise SystemExit("Training requires four CUDA GPUs with compute capability >= 7 and >= 10.5 GiB usable VRAM")
PYTHON

report '{"phase":"train","step":0,"of":54000,"unit":"training seconds"}'
"$py" -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=4 \
  Diffusion_twigs/reproduce.py qm9-train \
  --workdir "$out" --data-root "$data" --jodo-checkpoint "$checkpoint" \
  --profile paper --variant official-fixed --properties alpha mu --seed 42 --device cuda \
  --steps 3000000 --max-hours 15 --batch-size 128 --accumulation-steps 2 \
  --lr 0.0002 --warmup 5000 --grad-clip 10 --adaptive-clip --save-every 1000 --log-every 100
report '{"step":54000}'

report '{"phase":"eval"}'
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES%%,*} "$py" Diffusion_twigs/reproduce.py qm9-sample \
  --workdir "$out" --data-root "$data" --device cuda --samples 256 --batch-size 16 \
  --sampling-steps 1000 --evaluate-properties --fcd
"$py" - "$out/sample_metrics.json" <<'PY'
import json
import sys
with open(sys.argv[1]) as stream:
    report = json.load(stream)
print('::orx:: ' + json.dumps({'step': 1, 'of': 1, 'm': {
    'mae_alpha': report['property_mae']['alpha'],
    'mae_mu': report['property_mae']['mu'],
    'validity_2d': report['validity_2d'],
}}))
PY
echo "Checkpoints and evaluation saved in $out"
